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

import signal
import threading
import time
from typing import Iterator, List

import pytest

import duet
import duet.impl as impl


class CompleteOnFlush(duet.BufferedFuture):
    def __init__(self) -> None:
        super().__init__()
        self.flushed = False

    def flush(self) -> None:
        self.flushed = True
        self.set_result(None)


def make_task(future: duet.AwaitableFuture) -> impl.Task:
    """Make a task from the given future.

    We advance the task once, which just starts the generator and yields the
    future itself.
    """
    task = impl.Task(future, impl.Scheduler(), None)
    task.advance()
    return task


class TestReadySet:
    def test_get_all_returns_all_ready_tasks(self) -> None:
        task1 = make_task(duet.completed_future(None))
        task2 = make_task(duet.completed_future(None))
        task3 = make_task(duet.AwaitableFuture())
        task4 = make_task(duet.completed_future(None))
        rs = impl.ReadySet()
        rs.register(task1)
        rs.register(task2)
        rs.register(task3)
        rs.register(task4)
        tasks = rs.get_all()
        assert tasks == [task1, task2, task4]

    def test_task_added_at_most_once(self) -> None:
        task = make_task(duet.completed_future(None))
        rs = impl.ReadySet()
        rs.register(task)
        rs.register(task)
        tasks = rs.get_all()
        assert tasks == [task]

    def test_futures_flushed_if_no_task_ready(self) -> None:
        future = CompleteOnFlush()
        task = make_task(future)
        rs = impl.ReadySet()
        rs.register(task)
        tasks = rs.get_all()
        assert tasks == [task]
        assert future.flushed

    def test_futures_not_flushed_if_tasks_ready(self) -> None:
        future = CompleteOnFlush()
        task1 = make_task(future)
        task2 = make_task(duet.completed_future(None))
        rs = impl.ReadySet()
        rs.register(task1)
        rs.register(task2)
        tasks = rs.get_all()
        assert tasks == [task2]
        assert not future.flushed


class FakeClockScheduler(impl.Scheduler):
    """Scheduler with a manually controllable clock for deterministic testing."""

    def __init__(self, now: float = 0.0) -> None:
        super().__init__()
        self.now = now

    def time(self) -> float:
        return self.now


class TestSchedulerDeadlines:
    def test_child_task_does_not_inherit_deadline(self) -> None:
        scheduler = FakeClockScheduler(now=100.0)
        release: duet.AwaitableFuture[None] = duet.AwaitableFuture()
        deadlines_while_running: List[int] = []

        async def child() -> None:
            await release

        async def main() -> None:
            async with duet.new_scope(timeout=10.0) as scope:
                scope.spawn(child)
                scope.spawn(child)
                await duet.completed_future(None)
                deadlines_while_running.append(scheduler._valid_deadlines)
                release.set_result(None)

        scheduler.spawn(main())
        while scheduler.active_tasks:
            scheduler.tick()

        assert deadlines_while_running == [1]
        assert scheduler.get_next_deadline() is None
        assert not scheduler._deadlines
        assert scheduler._valid_deadlines == 0

    def test_multiple_distinct_expired_deadlines_fire_in_single_tick(self) -> None:
        scheduler = FakeClockScheduler(now=100.0)
        timed_out = []

        async def waiter(name: str, deadline: float) -> None:
            try:
                async with duet.deadline_scope(deadline):
                    await duet.AwaitableFuture()
            except TimeoutError:
                timed_out.append(name)

        scheduler.spawn(waiter("a", 101.0))
        scheduler.spawn(waiter("b", 102.0))
        scheduler.spawn(waiter("c", 110.0))

        # Advance initial step so all tasks register their deadlines and wait.
        scheduler.tick()
        assert timed_out == []

        # Jump past the first two distinct deadlines (101.0 and 102.0).
        scheduler.now = 105.0
        scheduler.tick()
        assert timed_out == ["a", "b"]

        # Jump past the third deadline.
        scheduler.now = 115.0
        scheduler.tick()
        assert timed_out == ["a", "b", "c"]
        assert not scheduler.active_tasks

    def test_uninterruptible_expired_deadlines_do_not_block_later_deadline(self) -> None:
        scheduler = FakeClockScheduler(now=100.0)
        timed_out = []
        futures = []

        async def waiter(name: str, deadline: float) -> None:
            f: duet.AwaitableFuture[None] = duet.AwaitableFuture()
            futures.append(f)
            try:
                async with duet.deadline_scope(deadline):
                    await f
            except TimeoutError:
                timed_out.append(name)

        t1 = scheduler.spawn(waiter("uninterruptible_1", 101.0))
        t2 = scheduler.spawn(waiter("uninterruptible_2", 102.0))
        t3 = scheduler.spawn(waiter("interruptible", 105.0))

        scheduler.tick()
        t1.interruptible = False
        t2.interruptible = False

        # Jump past all three deadlines: t1 and t2 are no-ops, t3 must still wake.
        scheduler.now = 106.0
        scheduler.tick()
        assert timed_out == ["interruptible"]
        assert t3.done

        # Clean up remaining uninterruptible tasks.
        for f in futures:
            f.try_set_result(None)
        while scheduler.active_tasks:
            scheduler.tick()
        assert not scheduler._deadlines
        assert scheduler._valid_deadlines == 0

    def test_uninterruptible_expired_deadline_continues_waiting_for_future_deadline(self) -> None:
        scheduler = impl.Scheduler()
        timed_out = []
        futures = []

        async def waiter(name: str, timeout: float) -> None:
            f: duet.AwaitableFuture[None] = duet.AwaitableFuture()
            futures.append(f)
            try:
                async with duet.timeout_scope(timeout):
                    await f
            except TimeoutError:
                timed_out.append(name)

        t1 = scheduler.spawn(waiter("uninterruptible_1", 0.02))
        t2 = scheduler.spawn(waiter("uninterruptible_2", 0.04))
        t3 = scheduler.spawn(waiter("interruptible", 0.08))

        scheduler.tick()
        t1.interruptible = False
        t2.interruptible = False

        # One tick should drain t1 and t2 as they expire, then keep waiting until t3 expires.
        start = time.time()
        scheduler.tick()
        elapsed = time.time() - start
        assert timed_out == ["interruptible"]
        assert t3.done
        assert elapsed < 1.0

        # Clean up remaining tasks.
        for f in futures:
            f.try_set_result(None)
        while scheduler.active_tasks:
            scheduler.tick()
        assert not scheduler._deadlines
        assert scheduler._valid_deadlines == 0

    def test_invalidated_deadlines_are_compacted(self) -> None:
        scheduler = FakeClockScheduler(now=100.0)
        keep_open: duet.AwaitableFuture[None] = duet.AwaitableFuture()

        async def long_waiter() -> None:
            async with duet.deadline_scope(200.0):
                await keep_open

        async def churn() -> None:
            for i in range(500):
                # Deadlines later than 200.0 sit below long_waiter in the min-heap.
                async with duet.deadline_scope(300.0 + i):
                    await duet.completed_future(None)
            # Heap should have been compacted rather than holding all 500 invalid entries.
            assert len(scheduler._deadlines) <= 64
            assert scheduler._valid_deadlines == 1
            keep_open.set_result(None)

        scheduler.spawn(long_waiter())
        scheduler.spawn(churn())
        while scheduler.active_tasks:
            scheduler.tick()
        assert not scheduler._deadlines
        assert scheduler._valid_deadlines == 0

    def test_interrupt_signal_while_waiting_on_deadline_does_not_timeout(self) -> None:
        scheduler = impl.Scheduler()

        async def waiter() -> None:
            async with duet.timeout_scope(10.0):
                await duet.AwaitableFuture()

        task = scheduler.spawn(waiter())
        scheduler.tick()  # Start task and register 10s deadline.

        def send_interrupt() -> None:
            time.sleep(0.05)
            scheduler._interrupted = True
            scheduler._ready_tasks.interrupt()

        thread = threading.Thread(target=send_interrupt)
        thread.start()
        try:
            with pytest.raises(KeyboardInterrupt):
                scheduler.tick()
        finally:
            thread.join()

        assert task.done
        assert not scheduler._deadlines


class MainTaskFirstSet(set[impl.Task]):
    """Set that yields `first` before the other tasks when iterated."""

    def __init__(self, tasks: set[impl.Task], first: impl.Task) -> None:
        super().__init__(tasks)
        self._first = first

    def __iter__(self) -> Iterator[impl.Task]:
        return iter(sorted(super().__iter__(), key=lambda task: task is not self._first))


class MainTaskLastSet(set[impl.Task]):
    """Set that yields `last` after the other tasks when iterated."""

    def __init__(self, tasks: set[impl.Task], last: impl.Task) -> None:
        super().__init__(tasks)
        self._last = last

    def __iter__(self) -> Iterator[impl.Task]:
        return iter(sorted(super().__iter__(), key=lambda task: task is self._last))


class TestScheduler:
    def test_sigint_interrupts_interruptible_task(self) -> None:
        """SIGINT is not dropped if the first active task is not interruptible."""
        child_interrupted = False

        async def main() -> None:
            nonlocal child_interrupted
            main_task = impl.current_task()
            scheduler = main_task.scheduler
            scheduler.active_tasks = MainTaskFirstSet(scheduler.active_tasks, main_task)
            child_started: duet.AwaitableFuture[None] = duet.AwaitableFuture()

            async def child() -> None:
                nonlocal child_interrupted
                child_started.set_result(None)
                try:
                    # Finite, so that the test fails rather than hangs if the
                    # SIGINT is dropped.
                    await duet.sleep(2)
                except KeyboardInterrupt:
                    child_interrupted = True
                    raise

            with pytest.raises(KeyboardInterrupt):
                async with duet.new_scope() as scope:
                    scope.spawn(child)
                    await child_started
                    # Simulate main_task waiting for its tasks after an error,
                    # when it is not interruptible.
                    main_task.interruptible = False
                    scheduler._interrupt(signal.SIGINT, None)
                    await duet.completed_future(None)
                    main_task.interruptible = True
                    await duet.completed_future(None)

        duet.run(main)
        assert child_interrupted

    def test_keyboard_interrupt_kept_pending_if_main_task_cannot_take_it(self) -> None:
        """A task's KeyboardInterrupt is not dropped if its main task can't take it."""

        async def main() -> None:
            main_task = impl.current_task()
            scheduler = main_task.scheduler
            child_started: duet.AwaitableFuture[None] = duet.AwaitableFuture()

            async def child() -> None:
                child_started.set_result(None)
                await duet.sleep(2)

            with pytest.raises(KeyboardInterrupt):
                async with duet.new_scope() as scope:
                    scope.spawn(child)
                    await child_started
                    # Only the child can take the SIGINT, and its KeyboardInterrupt
                    # reaches main_task while main_task is not interruptible.
                    main_task.interruptible = False
                    scheduler._interrupt(signal.SIGINT, None)
                    await duet.completed_future(None)
                    await duet.completed_future(None)
                    main_task.interruptible = True
                    # Finite, so that the test fails rather than hangs if the
                    # KeyboardInterrupt is dropped.
                    await duet.sleep(2)

        duet.run(main)

    def test_sigint_pending_when_run_finishes_is_raised(self) -> None:
        """duet.run raises KeyboardInterrupt if no task could take a SIGINT in time."""
        schedulers: List[impl.Scheduler] = []

        async def main() -> str:
            main_task = impl.current_task()
            schedulers.append(main_task.scheduler)
            main_task.interruptible = False
            main_task.scheduler._interrupt(signal.SIGINT, None)
            await duet.completed_future(None)
            main_task.interruptible = True
            return "finished"

        with pytest.raises(KeyboardInterrupt):
            duet.run(main)
        # The SIGINT was raised, so it must not stay pending as well.
        assert not schedulers[0].take_interrupt()

    def test_sigint_stays_pending_while_no_task_is_interruptible(self) -> None:
        """SIGINT is delivered on a later tick if no task can be interrupted now."""
        events: List[str] = []

        async def main() -> None:
            main_task = impl.current_task()
            main_task.interruptible = False
            main_task.scheduler._interrupt(signal.SIGINT, None)
            await duet.completed_future(None)  # No task can be interrupted in this tick.
            events.append("deferred")
            main_task.interruptible = True
            await duet.completed_future(None)  # The pending SIGINT is delivered now.
            events.append("not interrupted")

        with pytest.raises(KeyboardInterrupt):
            duet.run(main)
        assert events == ["deferred"]

    def test_sigint_prefers_root_task_over_background_tasks(self) -> None:
        """Queued SIGINT interrupts the root task even when subtasks come first."""
        child_errors: List[type] = []

        async def main() -> None:
            main_task = impl.current_task()
            scheduler = main_task.scheduler
            scheduler.active_tasks = MainTaskLastSet(scheduler.active_tasks, main_task)
            child_started: duet.AwaitableFuture[None] = duet.AwaitableFuture()

            async def child() -> None:
                child_started.set_result(None)
                try:
                    await duet.AwaitableFuture()
                except BaseException as e:
                    child_errors.append(type(e))
                    raise

            async with duet.new_scope() as scope:
                scope.spawn(child)
                await child_started
                scheduler._interrupt(signal.SIGINT, None)
                await duet.AwaitableFuture()

        with pytest.raises(KeyboardInterrupt):
            duet.run(main)
        assert child_errors == [duet.ScopeExit]

    def test_sigint_not_absorbed_by_background_task_catching_base_exception(self) -> None:
        """A background task catching BaseException cannot swallow a queued SIGINT."""
        caught: List[type] = []

        async def main() -> None:
            main_task = impl.current_task()
            scheduler = main_task.scheduler
            scheduler.active_tasks = MainTaskLastSet(scheduler.active_tasks, main_task)
            child_started: duet.AwaitableFuture[None] = duet.AwaitableFuture()

            async def child() -> None:
                child_started.set_result(None)
                try:
                    await duet.AwaitableFuture()
                except BaseException as e:  # pylint: disable=broad-except
                    # E.g. an executor wrapper storing exceptions on a future.
                    caught.append(type(e))

            async with duet.new_scope() as scope:
                scope.spawn(child)
                await child_started
                scheduler._interrupt(signal.SIGINT, None)
                await duet.AwaitableFuture()

        with pytest.raises(KeyboardInterrupt):
            duet.run(main)
        assert caught == [duet.ScopeExit]

    def test_sigint_falls_back_to_background_task_during_hung_cleanup(self) -> None:
        """If the root task is uninterruptible in cleanup, SIGINT breaks out of a hung child."""
        child_in_cleanup: duet.AwaitableFuture[None] = duet.AwaitableFuture()
        cleanup_errors: List[type] = []

        class Boom(Exception):
            pass

        async def main() -> None:
            scheduler = impl.current_scheduler()

            async def hung_child() -> None:
                try:
                    await duet.AwaitableFuture()
                finally:
                    child_in_cleanup.set_result(None)
                    try:
                        await duet.AwaitableFuture()
                    except BaseException as e:
                        cleanup_errors.append(type(e))
                        raise

            async def send_sigint() -> None:
                await child_in_cleanup
                scheduler._interrupt(signal.SIGINT, None)

            async with duet.new_scope() as outer:
                outer.spawn(send_sigint)
                with pytest.raises(Boom):
                    async with duet.new_scope() as inner:
                        inner.spawn(hung_child)
                        await duet.completed_future(None)
                        raise Boom()
                # Re-posted SIGINT is delivered once inner cleanup finishes.
                await duet.AwaitableFuture()

        with pytest.raises(KeyboardInterrupt):
            duet.run(main)
        assert cleanup_errors == [KeyboardInterrupt]


class TestDeferredScopeExit:
    def test_scope_exit_supersedes_same_tick_sleep_timeout_without_double_interrupt(self) -> None:
        """Parent ScopeExit supersedes a subtask's expiring sleep on the same tick."""
        scheduler = FakeClockScheduler(now=100.0)
        iterations = 0
        cleanup_done = False
        release_cleanup: duet.AwaitableFuture[None] = duet.AwaitableFuture()

        async def sleeper() -> None:
            nonlocal iterations, cleanup_done
            try:
                while True:
                    iterations += 1
                    await duet.sleep(1.0)
            finally:
                await release_cleanup
                cleanup_done = True

        async def main() -> None:
            async with duet.new_scope(timeout=1.0) as scope:
                scope.spawn(sleeper)
                await duet.AwaitableFuture()

        root = scheduler.spawn(main())
        # Start main and sleeper so both register deadlines at t=101.0.
        scheduler.tick()
        scheduler.tick()
        assert iterations == 1
        assert scheduler._valid_deadlines == 2

        # Expire both deadlines in one tick: main gets TimeoutError, sleeper
        # initially gets sleep's TimeoutError, then main's ScopeExit supersedes it.
        scheduler.now = 101.0
        scheduler.tick()
        assert iterations == 1
        assert not cleanup_done

        # Release sleeper's finally cleanup; it must finish without a second ScopeExit.
        release_cleanup.set_result(None)
        with pytest.raises(TimeoutError):
            while scheduler.active_tasks:
                scheduler.tick()
        assert root.done
        assert iterations == 1
        assert cleanup_done

    def test_task_error_not_lost_on_same_tick_as_main_sleep_timeout(self) -> None:
        """A background task error queued behind duet.sleep's TimeoutError is not lost."""
        scheduler = FakeClockScheduler(now=100.0)
        iterations = 0
        trigger_fail: duet.AwaitableFuture[None] = duet.AwaitableFuture()

        class Boom(Exception):
            pass

        async def fail() -> None:
            await trigger_fail
            raise Boom()

        async def main() -> None:
            nonlocal iterations
            async with duet.new_scope() as scope:
                scope.spawn(fail)
                while True:
                    iterations += 1
                    await duet.sleep(1.0)

        scheduler.spawn(main())
        scheduler.tick()
        scheduler.tick()
        assert iterations == 1

        # Trigger fail and expire main's sleep in the same tick.
        trigger_fail.set_result(None)
        scheduler.now = 101.0
        with pytest.raises(Boom):
            while scheduler.active_tasks:
                scheduler.tick()
        assert iterations == 1

    def test_setting_interruptible_true_wakes_suspended_task_with_deferred_exit(self) -> None:
        """Re-enabling interruptible on a waiting task immediately wakes it."""
        scheduler = FakeClockScheduler(now=100.0)
        caught: List[type] = []

        async def worker() -> None:
            try:
                await duet.AwaitableFuture()
            except BaseException as e:
                caught.append(type(e))
                raise

        task = scheduler.spawn(worker())
        scheduler.tick()
        task.interruptible = False
        task.interrupt(duet.ScopeExit(), force=True)
        assert task._interrupt is None
        task.interruptible = True
        with pytest.raises(duet.ScopeExit):
            scheduler.tick()
        assert caught == [duet.ScopeExit]

    def test_outer_timeout_during_inner_cleanup_interrupts_subsequent_await(self) -> None:
        """An outer deadline expiring during inner cleanup is deferred, not dropped."""
        scheduler = FakeClockScheduler(now=100.0)
        inner_cleaning_up: duet.AwaitableFuture[None] = duet.AwaitableFuture()
        release_inner: duet.AwaitableFuture[None] = duet.AwaitableFuture()

        async def inner_child() -> None:
            try:
                await duet.AwaitableFuture()
            finally:
                inner_cleaning_up.set_result(None)
                await release_inner

        async def main() -> None:
            async with duet.new_scope(timeout=1.0):
                try:
                    async with duet.new_scope() as inner:
                        inner.spawn(inner_child)
                        await duet.completed_future(None)
                        raise ValueError("inner")
                except ValueError:
                    pass
                await duet.AwaitableFuture()

        root = scheduler.spawn(main())
        # Advance until inner_child is in finally and root is uninterruptible.
        while not inner_cleaning_up.done():
            scheduler.tick()
        assert not root.interruptible

        # Expire outer's deadline while root is uninterruptible, then finish inner.
        scheduler.now = 101.0
        release_inner.set_result(None)
        with pytest.raises(TimeoutError):
            while scheduler.active_tasks:
                scheduler.tick()
