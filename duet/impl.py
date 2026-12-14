# Copyright 2021 The Duet Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Internal implementation details for duet."""

import contextvars
import enum
import functools
import heapq
import itertools
import signal
import threading
import time
from concurrent.futures import Future
from typing import Any, Awaitable, Callable, cast, Coroutine, Generic, List, Optional, Set, TypeVar

import duet.futuretools as futuretools

T = TypeVar("T")


class TaskState(enum.Enum):
    WAITING = 0
    SUCCEEDED = 1
    FAILED = 2


class TaskStateError(Exception):
    def __init__(self, state: TaskState, expected_state: TaskState) -> None:
        self.state = state
        self.expected_state = expected_state
        super().__init__(f"state: {state}, expected: {expected_state}")


# Sentinel local variable name that we insert into coroutines.
# This allows us to detect whether a task is running when we get Ctrl-C.
LOCALS_TASK_SCHEDULER = "__duet_task_scheduler__"


class Task(Generic[T]):
    def __init__(
        self, awaitable: Awaitable[T], scheduler: "Scheduler", main_task: Optional["Task"]
    ) -> None:
        self.scheduler = scheduler
        self.main_task = main_task
        self._state = TaskState.WAITING
        self._future: Optional[Future] = None
        self._ready_future: futuretools.AwaitableFuture[None] = futuretools.AwaitableFuture()
        self._ready_future.set_result(None)  # Ready to advance.
        self._interruptible = True
        self._context = contextvars.copy_context()
        self._context.run(_current_task.set, self)
        self._interrupt: Optional[BaseException] = None
        self._deferred_interrupts: List[BaseException] = []
        self._result: Optional[T] = None
        self._error: Optional[Exception] = None
        self._deadlines: List[DeadlineEntry] = []
        self._generator = awaitable.__await__()  # Returns coroutine generator.
        if isinstance(awaitable, Coroutine):
            awaitable.cr_frame.f_locals.setdefault(LOCALS_TASK_SCHEDULER, scheduler)

    def _check_state(self, expected_state: TaskState) -> None:
        if self._state != expected_state:
            raise TaskStateError(self._state, expected_state)

    @property
    def future(self) -> Optional[Future]:
        self._check_state(TaskState.WAITING)
        return self._future

    def take_result(self) -> T:
        self._check_state(TaskState.SUCCEEDED)
        result = self._result
        self._result = None
        self._future = None
        return cast(T, result)

    @property
    def done(self) -> bool:
        return self._state == TaskState.SUCCEEDED or self._state == TaskState.FAILED

    def add_ready_callback(self, callback: Callable[["Task"], Any]) -> None:
        self._check_state(TaskState.WAITING)
        self._ready_future.add_done_callback(lambda _: callback(self))

    def advance(self):
        return self._context.run(self._advance)

    def _advance(self):
        if self.done:
            return
        if self._state == TaskState.WAITING:
            self._ready_future.result()
        try:
            interrupt = self.take_interrupt()
            if interrupt is not None:
                f = self._generator.throw(interrupt)
            else:
                f = next(self._generator)
        except StopIteration as e:
            self._result = e.value
            self._state = TaskState.SUCCEEDED
            return
        except BaseException as error:
            self._error = error
            self._state = TaskState.FAILED
            if self.main_task:
                if isinstance(error, KeyboardInterrupt) and not self.main_task.can_interrupt:
                    # The main task can't take it now, e.g. it is not interruptible while
                    # it finishes its tasks after another error. Keep Ctrl-C pending.
                    self.scheduler.repost_interrupt()
                else:
                    self.main_task.interrupt(error)
                return
            else:
                raise
        else:
            if not isinstance(f, Future):
                f = futuretools.failed_future(TypeError(f"expected Future, got {type(f)}: {f}"))
            ready_future = futuretools.AwaitableFuture()
            f.add_done_callback(lambda _: ready_future.try_set_result(None))
            self._future = f
            self._ready_future = ready_future
            self._state = TaskState.WAITING
            if self._interrupt is not None or (self._interruptible and self._deferred_interrupts):
                # An interrupt arrived while the task was running (e.g. it
                # cancelled its own scope) or a deferred interrupt can now be
                # delivered, so wake this step now.
                self._wake()

    def push_deadline(self, deadline: float, timeout_error: TimeoutError) -> None:
        if self._deadlines:
            # Once an enclosing deadline has fired, its TimeoutError may have been caught
            # (e.g. by a retry loop), so copy it to end this new scope at once too. Don't
            # copy while an elapsed enclosing deadline has yet to fire or an interrupt is
            # pending: either one ends this scope at its next await anyway, and this scope
            # then keeps its own deadline in case that error is caught.
            now = self.scheduler.time()
            elapsed = [entry for entry in self._deadlines if entry.deadline <= now]
            if (
                elapsed
                and not any(entry.valid for entry in elapsed)
                and self._interrupt is None
                and not self._deferred_interrupts
            ):
                entry = min(elapsed)
                if entry.deadline < deadline:
                    deadline = entry.deadline
                    timeout_error = entry.timeout_error
        entry = DeadlineEntry(self, deadline, timeout_error)
        self.scheduler.add_deadline(entry)
        self._deadlines.append(entry)

    def pop_deadline(self) -> None:
        entry = self._deadlines.pop(-1)
        self.scheduler.remove_deadline(entry)

    @property
    def interruptible(self) -> bool:
        return self._interruptible

    @interruptible.setter
    def interruptible(self, value: bool) -> None:
        self._interruptible = value
        if value and not self.done and self._interrupt is None and self._deferred_interrupts:
            self._wake()

    @property
    def can_interrupt(self) -> bool:
        """Returns True if this task can accept an immediate interrupt now."""
        return (
            not self.done
            and self._interruptible
            and self._interrupt is None
            and not self._deferred_interrupts
        )

    def interrupt(self, error: BaseException, *, force: bool = False) -> None:
        """Interrupts this task with error without dropping it.

        If force is False (the default) and this task is currently
        uninterruptible or already has an interrupt pending, error is queued
        behind earlier interrupts and delivered once the task can accept it
        (unless discarded first).

        If force is True, error supersedes any pending or queued interrupts
        (re-posting a superseded KeyboardInterrupt to the scheduler so Ctrl-C
        is not lost) and is deferred only if this task is temporarily
        uninterruptible.
        """
        if self.done:
            return
        if force:
            self._deferred_interrupts.clear()
            if not self._interruptible:
                self._deferred_interrupts.append(error)
                return
            if isinstance(self._interrupt, KeyboardInterrupt):
                self.scheduler.repost_interrupt()
            self._interrupt = error
            self._wake()
            return
        if self.can_interrupt:
            self._interrupt = error
            self._wake()
        elif self._interrupt is not error and not any(
            e is error for e in self._deferred_interrupts
        ):
            self._deferred_interrupts.append(error)

    def take_interrupt(self) -> Optional[BaseException]:
        """Clears and returns the next deliverable interrupt on this task."""
        if self._interrupt is not None:
            interrupt = self._interrupt
            self._interrupt = None
            return interrupt
        if self._interruptible and self._deferred_interrupts:
            return self._deferred_interrupts.pop(0)
        return None

    def discard_interrupts(self, *errors: BaseException) -> None:
        """Clears any pending or deferred interrupts matching the given instances."""
        if self._interrupt is not None and any(self._interrupt is e for e in errors):
            self._interrupt = None
        if self._deferred_interrupts:
            self._deferred_interrupts = [
                d for d in self._deferred_interrupts if not any(d is e for e in errors)
            ]

    def _wake(self) -> None:
        """Makes the task ready to advance, cancelling the future it is waiting for."""
        self._ready_future.try_set_result(None)
        if self._future:
            self._future.cancel()

    def close(self):
        try:
            self._generator.close()
        finally:
            while self._deadlines:
                self.pop_deadline()
            self._interrupt = None
            self._deferred_interrupts.clear()
            self.scheduler = None
            self.main_task = None


_current_task: contextvars.ContextVar[Task] = contextvars.ContextVar("current_task")


def current_task() -> Task:
    """Gets the currently-running duet task.

    This must be called from within a running async function, or else it will
    raise a RuntimeError.
    """
    try:
        return _current_task.get()
    except LookupError:
        raise RuntimeError("Can only be called from an async function.")


def current_scheduler() -> "Scheduler":
    """Gets the currently-running duet scheduler.

    This must be called from within a running async function, or else it will
    raise a RuntimeError.
    """
    return current_task().scheduler


def any_ready(tasks: Set[Task]) -> futuretools.AwaitableFuture[None]:
    """Returns a Future that will fire when any of the given tasks is ready."""
    if not tasks or any(task.done for task in tasks):
        return futuretools.completed_future(None)
    f: futuretools.AwaitableFuture[None] = futuretools.AwaitableFuture()
    for task in tasks:
        task.add_ready_callback(lambda _: f.try_set_result(None))
    return f


class ReadySet:
    """Container for an ordered set of tasks that are ready to advance."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._buffer = futuretools.BufferGroup()
        self._tasks: List[Task] = []
        self._task_set: Set[Task] = set()

    def register(self, task: Task) -> None:
        """Registers task to be added to this set when it is ready."""
        self._buffer.add(task.future)
        task.add_ready_callback(self._add)

    def _add(self, task: Task) -> None:
        """Adds the given task to the ready set, if it is not already there."""
        with self._cond:
            if task not in self._task_set:
                self._task_set.add(task)
                self._tasks.append(task)
                self._cond.notify()

    def get_all(self, timeout: Optional[float] = None) -> List[Task]:
        """Gets all ready tasks and clears the ready set.

        If no tasks are ready yet, we flush buffered futures to notify them
        that they should proceed, and then block until one or more tasks become
        ready.

        Raises:
            ValueError if timeout is < 0 or > threading.TIMEOUT_MAX
        """
        if timeout is not None and (timeout < 0 or timeout > threading.TIMEOUT_MAX):
            raise ValueError(f"invalid timeout: {timeout}")
        with self._cond:
            if self._tasks:
                return self._pop_tasks()
        # Flush buffered futures to ensure we make progress. Note that we must
        # release the condition lock before flushing to avoid a deadlock if
        # buffered futures complete and trigger a call to self._add.
        self._buffer.flush()
        with self._cond:
            if not self._tasks:
                if not self._cond.wait(timeout):
                    raise TimeoutError()
            return self._pop_tasks()

    def _pop_tasks(self) -> List[Task]:
        tasks = self._tasks
        self._tasks = []
        self._task_set.clear()
        return tasks

    def interrupt(self) -> None:
        with self._cond:
            self._cond.notify()


@functools.total_ordering
class DeadlineEntry:
    """An entry for one Deadline in the Scheduler's priority queue.

    This follows the implementation notes in the stdlib heapq docs:
    https://docs.python.org/3/library/heapq.html#priority-queue-implementation-notes

    If a task exits its scope before its deadline elapses, we invalidate the
    entry (clearing its task reference) rather than removing it directly from
    the priority queue, which would require an O(n) scan. The scheduler skips
    invalid entries when they reach the head of the queue.

    Attributes:
        deadline: Absolute time when the deadline will elapse.
        timeout_error: Error used to interrupt the task if the deadline elapses.
        count: Monotonically-increasing counter to preserve creation order when
            comparing entries with the same deadline.
    """

    _counter = itertools.count()

    def __init__(self, task: Task, deadline: float, timeout_error: TimeoutError) -> None:
        self._task: Optional[Task] = task
        self.deadline = deadline
        self.timeout_error = timeout_error
        self.count = next(self._counter)
        self._cmp_val = (deadline, self.count)

    @property
    def valid(self) -> bool:
        return self._task is not None

    def invalidate(self) -> Optional[Task]:
        task = self._task
        self._task = None
        return task

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, DeadlineEntry):
            return NotImplemented
        return self._cmp_val == other._cmp_val

    def __lt__(self, other: Any) -> bool:
        if not isinstance(other, DeadlineEntry):
            return NotImplemented
        return self._cmp_val < other._cmp_val

    def __repr__(self) -> str:
        return f"DeadlineEntry({self._task}, {self.deadline}, {self.count})"


class Scheduler:
    def __init__(self) -> None:
        self.active_tasks: Set[Task] = set()
        self._ready_tasks = ReadySet()
        self._prev_signal: Optional[Callable] = None
        self._interrupted = False
        self._deadlines: List[DeadlineEntry] = []
        self._valid_deadlines = 0

    def spawn(self, awaitable: Awaitable[Any], main_task: Optional[Task] = None) -> Task:
        """Spawns a new Task to run an awaitable in this Scheduler.

        Note that the task will not be advanced until the next scheduler tick.
        Also, note that this function is safe to call from sync code (such as
        duet.run) or async code (such as within a scope).

        Args:
            func: The async function to run.
            *args: Args for func.
            **kwds: Keyword args for func.

        Returns:
            A Task to run the given awaitable.
        """
        task = Task(awaitable, scheduler=self, main_task=main_task)
        self.active_tasks.add(task)
        self._ready_tasks.register(task)
        return task

    def time(self) -> float:
        return time.time()

    def add_deadline(self, entry: DeadlineEntry) -> None:
        heapq.heappush(self._deadlines, entry)
        self._valid_deadlines += 1

    def remove_deadline(self, entry: DeadlineEntry) -> None:
        if entry.invalidate() is not None:
            self._valid_deadlines -= 1
            # Invalidated entries are normally popped when they reach the head
            # of the heap, but can accumulate behind an earlier active deadline.
            # Clear the heap once empty, or rebuild it when over half invalid to
            # keep space O(valid) with amortized O(1) removal.
            if self._valid_deadlines == 0:
                self._deadlines.clear()
            elif len(self._deadlines) > 64 and len(self._deadlines) > 2 * self._valid_deadlines:
                self._deadlines = [e for e in self._deadlines if e.valid]
                heapq.heapify(self._deadlines)

    def get_next_deadline(self) -> Optional[float]:
        while self._deadlines:
            if not self._deadlines[0].valid:
                heapq.heappop(self._deadlines)
                continue
            return self._deadlines[0].deadline
        return None

    def handle_expired_deadlines(self, now: float) -> None:
        while self._deadlines and self._deadlines[0].deadline <= now:
            entry = heapq.heappop(self._deadlines)
            task = entry.invalidate()
            if task is not None:
                self._valid_deadlines -= 1
                task.interrupt(entry.timeout_error)

    def _get_ready_tasks(self) -> List[Task]:
        while True:
            if self._interrupted:
                # Deliver the KeyboardInterrupt to a root task (main_task is None)
                # first so background tasks unwind via ScopeExit and cannot absorb
                # Ctrl-C. Fall back to other active tasks if no root task can accept
                # it (e.g. while waiting uninterruptibly for hung cleanup). If no
                # task accepts it, leave the signal pending for a later tick.
                target = next(
                    (t for t in self.active_tasks if t.main_task is None and t.can_interrupt), None
                )
                if target is None:
                    target = next((t for t in self.active_tasks if t.can_interrupt), None)
                if target is not None:
                    target.interrupt(KeyboardInterrupt())
                    self._interrupted = False

            deadline = self.get_next_deadline()
            if deadline is None:
                ready_tasks = self._ready_tasks.get_all(None)
                if ready_tasks:
                    return ready_tasks
                continue

            now = self.time()
            if deadline <= now:
                self.handle_expired_deadlines(now)
                continue

            timeout = min(deadline - now, threading.TIMEOUT_MAX)
            try:
                ready_tasks = self._ready_tasks.get_all(timeout)
            except TimeoutError:
                continue
            if ready_tasks:
                return ready_tasks

    def tick(self) -> None:
        """Runs the scheduler ahead by one tick.

        This waits for at least one active task to complete, then advances all
        ready tasks and sets up a new future to be notified later by tasks that
        are still active (or yet to be spawned). Raises a RuntimeError if there
        are no currently active tasks.
        """
        if not self.active_tasks:
            raise RuntimeError("tick called with no active tasks")

        ready_tasks = self._get_ready_tasks()
        tasks = iter(ready_tasks)
        for task in tasks:
            try:
                task.advance()
            except BaseException:
                # A task without a main task, e.g. the root task of duet.run,
                # raised. Re-register the remaining tasks, which we already took
                # from the ready set, so that later ticks (e.g. cleanup) advance them.
                for remaining in tasks:
                    self._ready_tasks.register(remaining)
                raise
            finally:
                if task.done:
                    task.close()
                    self.active_tasks.discard(task)
                else:
                    self._ready_tasks.register(task)

    def take_interrupt(self) -> bool:
        """Clears a SIGINT that has not been delivered to any task yet.

        Returns:
            Whether there was such a SIGINT.
        """
        interrupted = self._interrupted
        self._interrupted = False
        return interrupted

    def repost_interrupt(self) -> None:
        """Keeps a KeyboardInterrupt pending, to deliver to a task on the next tick."""
        self._interrupted = True

    def _interrupt(self, signum: int, frame: Optional[Any]) -> None:
        """Interrupt signal handler used while this scheduler is running.

        This is inspired by trio's interrupt handling, described here:
        https://vorpus.org/blog/control-c-handling-in-python-and-trio/

        If the interrupted frame is inside a running task, which we detect by
        looking for a special local variable inserted into the task coroutine,
        we simply raise a KeyboardInterrupt as usual. Otherwise we set a flag
        which will get checked on the next tick() and cause a task to be
        interrupted.

        One important difference from trio is that duet is reentrant, so when
        detecting whether we are in a task we have to check whether the task's
        scheduler is self. If the interrupted frame is running in a task of a
        different scheduler, that should not raise KeyboardInterrupt directly.
        """
        if self._in_task(frame):
            raise KeyboardInterrupt
        else:
            self._interrupted = True
            self._ready_tasks.interrupt()

    def _in_task(self, frame) -> bool:
        while frame is not None:
            if frame.f_locals.get(LOCALS_TASK_SCHEDULER, None) is self:
                return True
            frame = frame.f_back
        return False

    def init_signals(self):
        if (
            threading.current_thread() == threading.main_thread()
            and signal.getsignal(signal.SIGINT) == signal.default_int_handler
        ):
            self._prev_signal = signal.signal(signal.SIGINT, self._interrupt)

    def cleanup_signals(self):
        if self._prev_signal:
            signal.signal(signal.SIGINT, self._prev_signal)
