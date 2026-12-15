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

from __future__ import annotations

import abc
import collections
import contextlib
import functools
import inspect
from concurrent.futures import CancelledError
from typing import (
    Any,
    AsyncIterator,
    Awaitable,
    Callable,
    Concatenate,
    Deque,
    Dict,
    List,
    Optional,
    overload,
    ParamSpec,
    Protocol,
    Set,
    Tuple,
    TYPE_CHECKING,
    TypeVar,
)

import duet.impl as impl
from duet.aitertools import (  # pylint: disable=redefined-builtin
    aenumerate,
    aiter,
    AnyIterable,
    AsyncCollector,
)
from duet.futuretools import AwaitableFuture

T = TypeVar("T")
U = TypeVar("U")

P = ParamSpec("P")
P1 = ParamSpec("P1")

Slf = TypeVar("Slf")
R = TypeVar("R", covariant=True)
R1 = TypeVar("R1", covariant=True)


class ScopeExit(BaseException):
    """Raised in tasks when their scope is exiting due to an error."""


def run(func: Callable[P, Awaitable[T]], *args: P.args, **kwargs: P.kwargs) -> T:
    """Run an async function to completion.

    Args:
        func: The async function to run.
        *args: Positional arguments to pass to func.
        **kwargs: Keyword arguments to pass to func.

    Returns:
        The final result of the async function.
    """
    scheduler = impl.Scheduler()
    scheduler.init_signals()
    try:
        main_task = scheduler.spawn(func(*args, **kwargs))
        try:
            while scheduler.active_tasks:
                scheduler.tick()
            if scheduler.take_interrupt():
                # Ctrl-C arrived, but no task could take it before the run finished.
                raise KeyboardInterrupt
        except BaseException:
            for task in scheduler.active_tasks:
                task.interrupt(ScopeExit(), force=True)
            while scheduler.active_tasks:
                try:
                    scheduler.tick()
                except BaseException:
                    pass
            raise
        return main_task.take_result()
    finally:
        scheduler.cleanup_signals()


if TYPE_CHECKING:

    class _SyncCallable(Protocol[P, R]):
        def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R: ...

    class SyncDeco(Protocol[P, R]):
        """Descriptor protocol returned by `duet.sync` for functions and methods."""

        def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R: ...

        @overload
        def __get__(self, obj: None, owner: type[Any] | None = None, /) -> SyncDeco[P, R]: ...

        # Annotate `self` with `_SyncCallable` (where `P` is contravariant) rather than
        # `SyncDeco` (where `P` is invariant via `__get__`), so methods with a normal
        # positional-or-keyword `self` parameter match `Concatenate[Slf, P1]`.
        @overload
        def __get__(
            self: _SyncCallable[Concatenate[Slf, P1], R1],
            obj: Slf,
            owner: type[Any] | None = None,
            /,
        ) -> Callable[P1, R1]: ...


def sync(f: Callable[P, Awaitable[R]]) -> SyncDeco[P, R]:
    """Decorator that adds a sync version of async function or method."""
    if isinstance(f, classmethod):
        raise TypeError(f"duet.sync cannot be applied to classmethod {f.__func__}")
    sig = inspect.signature(f)
    first_arg = next(iter(sig.parameters), None)

    if first_arg == "self":
        # For class or instance methods, look up the method to call on the given
        # class or instance. This ensures that we call the right method even it
        # has been overridden in a subclass. To illustrate, consider:
        #
        #    class Parent:
        #       async def foo(self): ...
        #       foo_sync = duet.sync(foo)
        #
        #    class Child(Parent):
        #       async def foo(self): ...
        #
        # A manual implementation of foo_sync would call duet.run(self.foo) so
        # that Child().foo_sync() would call Child.foo instead of Parent.foo.
        # We want the foo_sync wrapper to work the same way. But the wrapper
        # was called with Parent.foo only, so we must look up the appropriate
        # function by name at runtime, using getattr.

        @functools.wraps(f)
        def wrapped(self, *args, **kw):
            method = getattr(self, f.__name__)
            if inspect.ismethod(method) and id(method.__func__) == wrapped_id:
                return run(f, self, *args, **kw)
            return run(method, *args, **kw)

        wrapped_id = id(wrapped)
        if getattr(wrapped, "__isabstractmethod__", False):
            wrapped.__isabstractmethod__ = False  # type: ignore[attr-defined]
    else:

        @functools.wraps(f)
        def wrapped(*args, **kw):
            return run(f, *args, **kw)

    return wrapped  # type: ignore[return-value]


def awaitable(value):
    """Wraps a value to ensure that it is awaitable."""
    if inspect.isawaitable(value):
        return value
    if AwaitableFuture.isfuture(value):
        return AwaitableFuture.wrap(value)
    return _awaitable_value(value)


async def _awaitable_value(value):
    return value


def awaitable_func(function):
    """Wraps a function to ensure that it returns an awaitable."""

    if inspect.iscoroutinefunction(function):
        return function

    if inspect.isgeneratorfunction(function):
        raise TypeError(
            "cannot use generator function with duet; please convert to "
            f"async function instead: {function.__name__}"
        )

    @functools.wraps(function)
    async def wrapped(*args, **kw):
        return await awaitable(function(*args, **kw))

    return wrapped


async def pmap_async(
    func: Callable[[T], Awaitable[U]], iterable: AnyIterable[T], limit: Optional[int] = None
) -> List[U]:
    """Apply an async function to every item in iterable.

    Args:
        func: Async function called for each element in iterable.
        iterable: Iterated over to produce values that are fed to func.
        limit: The maximum number of function calls to make concurrently.

    Returns:
        List of results of all function calls.
    """
    async with new_scope() as scope:
        return [x async for x in pmap_aiter(scope, func, iterable, limit)]


pmap = sync(pmap_async)


async def pstarmap_async(
    func: Callable[..., Awaitable[U]], iterable: AnyIterable[Any], limit: Optional[int] = None
) -> List[U]:
    """Apply an async function to every tuple of args in iterable.

    Args:
        func: Async function called with each tuple of args in iterable.
        iterable: Iterated over to produce arg tuples that are fed to func.
        limit: The maximum number of function calls to make concurrently.

    Returns:
        List of results of all function calls.
    """
    return await pmap_async(lambda args: func(*args), iterable, limit)


pstarmap = sync(pstarmap_async)


async def pmap_aiter(
    scope: "Scope",
    func: Callable[[T], Awaitable[U]],
    iterable: AnyIterable[T],
    limit: Optional[int] = None,
) -> AsyncIterator[U]:
    """Apply an async function to every item in iterable.

    Args:
        scope: Scope in which the returned async iterator must be used.
        func: Async function called for each element in iterable.
        iterable: Iterated over to produce values that are fed to func.
        limit: The maximum number of function calls to make concurrently.

    Returns:
        Asynchronous iterator that yields results in order as they become
        available.
    """
    collector: AsyncCollector[Tuple[int, U]] = AsyncCollector()

    async def task(i, arg, slot):
        try:
            value = await func(arg)
            collector.add((i, value))
        finally:
            slot.release()

    async def generate():
        try:
            limiter = Limiter(limit)
            async with new_scope() as gen_scope:
                async for i, arg in aenumerate(iterable):
                    slot = await limiter.acquire()
                    gen_scope.spawn(task, i, arg, slot)
        except BaseException as e:
            collector.error(e)
            if isinstance(e, GeneratorExit):
                # Raise to avoid "coroutine ignored GeneratorExit" errors.
                raise
        else:
            collector.done()

    scope.spawn(generate)

    buffer: Dict[int, U] = {}
    next_idx = 0
    async for i, value in collector:
        buffer[i] = value
        while next_idx in buffer:
            yield buffer.pop(next_idx)
            next_idx += 1
    while buffer:
        yield buffer.pop(next_idx)
        next_idx += 1


def pstarmap_aiter(
    scope: "Scope",
    func: Callable[..., Awaitable[U]],
    iterable: AnyIterable[Any],
    limit: Optional[int] = None,
) -> AsyncIterator[U]:
    """Apply an async function to every tuple of args in iterable.

    Args:
        scope: Scope in which the returned async iterator must be used.
        func: Async function called with each tuple of args in iterable.
        iterable: Iterated over to produce arg tuples that are fed to func.
        limit: The maximum number of function calls to make concurrently.

    Returns:
        Asynchronous iterator that yields results in order as they become
        available.
    """
    return pmap_aiter(scope, lambda args: func(*args), iterable, limit)


async def sleep(time: float) -> None:
    """Sleeps for the given length of time in seconds."""
    async with new_scope(timeout=time) as scope:
        try:
            await AwaitableFuture()
        except TimeoutError as e:
            if e is not scope._timeout_error:
                raise


@contextlib.asynccontextmanager
async def deadline_scope(deadline: float) -> AsyncIterator[None]:
    """Enter a scope that will exit when the deadline elapses.

    Args:
        deadline: Absolute time in epoch seconds when the scope should exit.
    """
    async with new_scope(deadline=deadline):
        yield


@contextlib.asynccontextmanager
async def timeout_scope(timeout: float) -> AsyncIterator[None]:
    """Enter a scope that will exit when the timeout elapses.

    Args:
        timeout: Time in seconds from now when the scope should exit.
    """
    async with new_scope(timeout=timeout):
        yield


@contextlib.asynccontextmanager
async def new_scope(
    *, deadline: Optional[float] = None, timeout: Optional[float] = None
) -> AsyncIterator["Scope"]:
    """Creates a scope in which asynchronous tasks can be launched.

    This is inspired by the concept of "nurseries" in trio:

        https://trio.readthedocs.io/en/latest/reference-core.html#nurseries-and-spawning

    The lifetime of a scope is defined by an `async with` block. Tasks started
    with `scope.spawn(...)` run in the background, and the `async with`
    statement never exits until every spawned task has finished. Whenever a
    scope exits with an exception—for any reason below—all remaining spawned
    tasks are interrupted with `duet.ScopeExit` and awaited before the exception
    propagates out of `async with`.

    Exceptions, cancellation, and timeouts:
        - Main block error: Stops remaining spawned tasks and re-raises the
          exception from `async with`.
        - Background task error: If a spawned task fails with an `Exception`,
          the main block is interrupted with `ScopeExit` (so `except Exception:`
          and retry loops inside the block do not catch it). Once all tasks have
          finished, the original `Exception` is raised from the `async with`
          that spawned the task (passing through any inner scopes as
          `ScopeExit`). Even if the main block has no further `await`s or
          catches `ScopeExit`, the original error is still raised on exit.
          Non-`Exception` `BaseException`s (such as `KeyboardInterrupt`)
          propagate directly.
        - Cancellation (`scope.cancel()`): Can be called from anywhere (the main
          block, a background task, a callback, or another thread). Raises
          `duet.CancelledError` asynchronously in the main block (not
          synchronously at the `cancel()` call); spawned tasks receive
          `ScopeExit` when the scope exits. Calling `cancel()` once a scope has
          exited, started error teardown, or finished its block with no active
          background tasks left is a no-op. Catching `CancelledError` (or
          `Exception`) inside the block consumes the cancellation and leaves
          background tasks running.
        - Timeout: When the deadline expires, raises `TimeoutError` at an
          `await` in the main block (if the block finishes without awaiting
          after the deadline passes, it exits normally). Spawned tasks receive
          `ScopeExit`, not `TimeoutError`. Catching `TimeoutError` (or
          `Exception`) inside the block consumes the timeout and leaves
          background tasks running.
        - `KeyboardInterrupt`: On the main thread, Ctrl-C while executing task
          code raises `KeyboardInterrupt` immediately as usual; while waiting at
          an `await`, it raises `KeyboardInterrupt` in the main task (falling
          back to another active task if the main task is busy cleaning up). If
          it arrives when no task can be interrupted, it is preserved and
          delivered afterward (or raised when `duet.run()` returns).
        - Concurrent errors: A scope raises a single exception (not an
          `ExceptionGroup`), generally the first observed. An exception raised
          by the main block (or in `finally:`) takes precedence over a
          background error or a simultaneous cancel/timeout of the same scope;
          an outer scope's cancel/timeout or a `KeyboardInterrupt` is preserved.

    Interrupt model:
        - Duet interrupts (`CancelledError`, `TimeoutError`, and `ScopeExit`) do
          not preempt synchronous code. They are raised at the current or next
          `await` (calling `.cancel()` on the awaited future), or as the scope
          block exits if it hits no further `await`. (`KeyboardInterrupt` from
          Ctrl-C can still interrupt synchronous task code directly.)
        - Interrupts are one-shot, not sticky: once delivered, subsequent
          `await`s in `finally:` or `except:` blocks run normally without
          needing a shield.
        - `duet.CancelledError` (alias of `concurrent.futures.CancelledError`)
          and `TimeoutError` subclass `Exception`, so `except Exception:`
          catches them. `duet.ScopeExit` and `KeyboardInterrupt` subclass
          `BaseException`, so `except Exception:` does not.

    Best practices:
        - Catch `CancelledError`, `TimeoutError`, and background task errors
          outside the `async with` scope block, once all spawned tasks have
          stopped and the original exception is raised.
        - Never swallow `ScopeExit` (avoid bare `except:` or
          `except BaseException:`, or always re-raise); swallowing it in a
          background task can hang the scope.
        - Avoid swallowing `CancelledError` or `TimeoutError` in broad
          `except Exception:` handlers (especially retry loops): catch specific
          exception types, or explicitly re-raise
          `(duet.CancelledError, TimeoutError)`. Note that catching
          `TimeoutError` around an inner timeout scope can also catch an earlier
          outer deadline's `TimeoutError`.
        - Put cleanup in `finally:` or `async with` and bound async cleanup that
          might hang (e.g. with a short `timeout_scope`). Avoid raising new
          exceptions from `finally:`, as they replace the original error.
        - Forward cancellation across RPC, stream, or thread boundaries on any
          abnormal exit (`finally:` or `except BaseException:`), not only on
          `CancelledError`, because spawned tasks exit with `ScopeExit` and
          scopes may also exit with `TimeoutError` or `KeyboardInterrupt`.
        - Isolate optional or best-effort background tasks by catching specific
          expected exceptions inside the task function.
        - To abort the main block immediately, `raise duet.CancelledError()`
          rather than calling `scope.cancel()`. To stop helper background tasks
          early once you have a result—without risking swallowing an external
          `scope.cancel()`—raise a private sentinel exception and catch it
          outside the scope.
        - Explicitly close async generators that hold a `new_scope()` across
          `yield` (e.g. with `contextlib.aclosing`) when stopping early.

    Args:
        deadline: Absolute time in epoch seconds when the scope should exit.
        timeout: Time in seconds from now when the scope should exit. If both
            deadline and timeout are given, the earlier one applies. An inner
            scope cannot extend an enclosing scope's deadline.
    """
    main_task = impl.current_task()
    scheduler = main_task.scheduler
    tasks: Set[impl.Task] = set()

    async def finish_tasks():
        while True:
            tasks.intersection_update(scheduler.active_tasks)
            if not tasks:
                break
            await impl.any_ready(tasks)

    if timeout is not None:
        if deadline is None:
            deadline = scheduler.time() + timeout
        else:
            deadline = min(deadline, scheduler.time() + timeout)
    scope = Scope(main_task, scheduler, tasks)
    if deadline is not None:
        main_task.push_deadline(deadline, scope._timeout_error)
    try:
        yield scope
        scope._exiting = True
        interrupt = main_task.take_interrupt()
        if interrupt is not None:
            raise interrupt
        if scope._error is not None:
            # A spawned task failed, but the block exited normally (e.g. ScopeExit
            # was swallowed, or another interrupt won the slot and was caught).
            # Raise _error_exit to cancel remaining tasks and raise the original
            # error below.
            raise scope._error_exit
        if tasks:
            await finish_tasks()
    except BaseException as exc:
        scope._exited = True
        # Discard pending or deferred interrupts owned by this scope, then take
        # any remaining pending interrupt so it doesn't abort uninterruptible
        # cleanup or leak out of this scope; preserve KeyboardInterrupt and
        # outer interrupts.
        main_task.discard_interrupts(
            scope._cancelled_error, scope._timeout_error, scope._error_exit
        )
        pending = main_task.take_interrupt()
        try:
            # Interrupt remaining tasks.
            if tasks:
                for task in tasks:
                    if not task.done:
                        task.interrupt(ScopeExit(), force=True)
                # Finish remaining tasks while ignoring further interrupts.
                was_interruptible = main_task.interruptible
                main_task.interruptible = False
                try:
                    await finish_tasks()
                finally:
                    main_task.interruptible = was_interruptible
            if exc is scope._error_exit and scope._error is not None:
                # Preserve any explicit __cause__ while suppressing the internal ScopeExit.
                raise scope._error from scope._error.__cause__
            raise
        finally:
            if pending is not None:
                if isinstance(pending, KeyboardInterrupt):
                    scheduler.repost_interrupt()
                else:
                    main_task.interrupt(pending)
    finally:
        scope._exited = True
        scope._error = None
        scope._error_exit.__traceback__ = None
        # Clear any scope-owned interrupts that remained queued or raced in
        # right before setting _exited = True (e.g. cancel from another thread).
        main_task.discard_interrupts(
            scope._cancelled_error, scope._timeout_error, scope._error_exit
        )
        if deadline is not None:
            main_task.pop_deadline()


class Scope:
    """Bounds the lifetime of async tasks spawned in the background."""

    def __init__(
        self, main_task: impl.Task, scheduler: impl.Scheduler, tasks: Set[impl.Task]
    ) -> None:
        self._main_task = main_task
        self._scheduler = scheduler
        self._tasks = tasks
        self._exiting = False
        self._exited = False
        self._timeout_error = TimeoutError()
        self._cancelled_error = CancelledError()
        self._error: Optional[Exception] = None
        self._error_exit = ScopeExit()

    def cancel(self) -> None:
        if self._exited or (self._exiting and all(t.done for t in list(self._tasks))):
            return
        self._main_task.interrupt(self._cancelled_error)

    def spawn(self, func: Callable[P, Awaitable[Any]], *args: P.args, **kwargs: P.kwargs) -> None:
        """Starts a background task that will run the given function."""
        task = self._scheduler.spawn(self._run(func, *args, **kwargs), main_task=self._main_task)
        self._tasks.add(task)

    async def _run(
        self, func: Callable[P, Awaitable[Any]], *args: P.args, **kwargs: P.kwargs
    ) -> None:
        task = impl.current_task()
        try:
            await func(*args, **kwargs)
        except Exception as e:
            if self._error is None:
                self._error = e
                if not self._exited:
                    self._main_task.interrupt(self._error_exit)
        except ScopeExit:
            if not self._exited:
                raise
        finally:
            self._tasks.discard(task)


class Limiter:
    """Limits concurrent access to critical resources or code blocks.

    A Limiter is created with a fixed capacity (or None to indicate no limit),
    and can then be used with async with blocks to limit access, e.g.:

        limiter = Limiter(10)
        ...
        async with limiter:
            # At most 10 async calls can be in this section at once.
            ...

    In certain situations, it may not be possible to use async with blocks to
    demarcate the critical section. In that case, one can instead call acquire
    to get a "slot" that must be released later when done using the resource:

        limiter = Limiter(10)
        ...
        slot = await limiter.acquire()
        ...
        slot.release()
    """

    def __init__(self, capacity: Optional[int]) -> None:
        self._capacity = capacity
        self._count = 0
        self._waiters: Deque[AwaitableFuture[None]] = collections.deque()
        self._available_waiters: List[AwaitableFuture[None]] = []

    def is_available(self) -> bool:
        """Returns True if the limiter is available, False otherwise."""
        return self._capacity is None or self._count < self._capacity

    async def __aenter__(self) -> None:
        if not self.is_available():
            f: AwaitableFuture[None] = AwaitableFuture()
            self._waiters.append(f)
            try:
                await f
            except BaseException:
                # We may be interrupted by any error, not just CancelledError,
                # e.g. an Interrupt from our scope, a timeout, KeyboardInterrupt
                # or GeneratorExit (which does not cancel f). Cancel f so it
                # cannot be set later; this fails only if it was already set.
                if not f.cancel():
                    # Another _release call set our future, i.e. handed us its
                    # slot, but we were then interrupted. Call _release to pass
                    # the slot on to another waiter, after incrementing the
                    # count since _release will decrement it.
                    self._count += 1
                    self._release()
                raise
        self._count += 1

    async def acquire(self) -> "Slot":
        await self.__aenter__()
        return Slot(self._release)

    async def __aexit__(self, exc_type, exc, tb) -> None:
        self._release()

    def _release(self) -> None:
        self._count -= 1
        # Release the first waiter that has not yet been cancelled.
        while self._waiters:
            f = self._waiters.popleft()
            if f.try_set_result(None):
                break
        if self._available_waiters:
            for f in self._available_waiters:
                f.try_set_result(None)
            self._available_waiters.clear()

    async def available(self) -> None:
        """Wait until this limiter is available (i.e. not full to capacity).

        Note that this always yields control to the scheduler, even if the
        limiter is currently available, to ensure that throttled iterators do
        not race ahead of downstream work.
        """
        f: AwaitableFuture[None] = AwaitableFuture()
        if self.is_available():
            f.set_result(None)
        else:
            self._available_waiters.append(f)
        await f

    async def throttle(self, iterable: AnyIterable[T]) -> AsyncIterator[T]:
        async for value in aiter(iterable):
            await self.available()
            yield value

    @property
    def capacity(self) -> Optional[int]:
        return self._capacity

    @capacity.setter
    def capacity(self, capacity: int) -> None:
        self._capacity = capacity


class Slot:
    def __init__(self, release_func: Callable[[], None]) -> None:
        self.release_func = release_func
        self.called = False

    def release(self):
        if self.called:
            raise Exception("Already released.")
        self.called = True
        self.release_func()


class LimitedScope(abc.ABC):
    """Combined Scope (for running async iters) and Limiter (for throttling).

    Provides convenience methods for running coroutines in parallel within this
    scope while throttling to prevent iterators from running too far ahead.
    """

    @property
    @abc.abstractmethod
    def scope(self) -> Scope:
        pass

    @property
    @abc.abstractmethod
    def limiter(self) -> Limiter:
        pass

    def spawn(self, func: Callable[P, Awaitable[Any]], *args: P.args, **kwargs: P.kwargs) -> None:
        """Starts a background task that will run the given function."""
        self.scope.spawn(func, *args, **kwargs)

    async def pmap_async(
        self, func: Callable[[T], Awaitable[U]], iterable: AnyIterable[T]
    ) -> List[U]:
        return [x async for x in self.pmap_aiter(func, iterable)]

    def pmap_aiter(
        self, func: Callable[[T], Awaitable[U]], iterable: AnyIterable[T]
    ) -> AsyncIterator[U]:
        return pmap_aiter(self.scope, func, self.limiter.throttle(iterable))

    async def pstarmap_async(
        self, func: Callable[..., Awaitable[U]], iterable: AnyIterable[Any]
    ) -> List[U]:
        return [x async for x in self.pstarmap_aiter(func, iterable)]

    def pstarmap_aiter(
        self, func: Callable[..., Awaitable[U]], iterable: AnyIterable[Any]
    ) -> AsyncIterator[U]:
        return pstarmap_aiter(self.scope, func, self.limiter.throttle(iterable))
