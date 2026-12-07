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

import abc
import concurrent.futures
import contextlib
import contextvars
import gc
import inspect
import sys
import threading
import time
import weakref
from collections.abc import Iterator
from typing import Any, AsyncGenerator, Awaitable, Callable, List, Tuple

import pytest

import duet
import duet.impl as impl


async def mul(a, b):
    await duet.completed_future(None)
    return a * b


async def add(a, b):
    await duet.completed_future(None)
    return a + b


class Fail(Exception):
    pass


async def fail_after_await():
    await duet.completed_future(None)
    raise Fail()


async def fail_before_await():
    raise Fail()


fail_funcs = [fail_after_await, fail_before_await]


def run_with_hang_guard(
    func: Callable[[], Awaitable[Any]], timeout: float = 5
) -> List[BaseException]:
    """Runs func with duet.run in a thread and returns the errors it raised.

    Fails if duet.run does not return within timeout. A duet timeout can't be
    used as the guard: a task with a lost interrupt also ignores later
    interrupts, including timeouts.
    """
    errors: List[BaseException] = []

    def run() -> None:
        try:
            duet.run(func)
        except BaseException as e:
            errors.append(e)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout)
    assert not thread.is_alive(), "duet.run hung"
    return errors


class TestAwaitableFunc:
    def test_wrap_async_func(self):
        async def async_func(a, b):
            await duet.completed_future(None)
            return a + b

        assert duet.awaitable_func(async_func) is async_func
        assert duet.run(async_func, 1, 2) == 3

    def test_wrap_sync_func(self):
        def sync_func(a, b):
            return a + b

        wrapped = duet.awaitable_func(sync_func)
        assert inspect.iscoroutinefunction(wrapped)
        assert duet.awaitable_func(wrapped) is wrapped  # Don't double-wrap
        assert duet.run(wrapped, 1, 2) == 3


class TestRun:
    def test_future(self):
        def func(value):
            return duet.completed_future(value * 2)

        assert duet.run(func, 1) == 2

    def test_function(self):
        async def func(value):
            value = await duet.completed_future(value * 2)
            return value * 3

        assert duet.run(func, 1) == 2 * 3

    def test_function_returning_none(self):
        side_effects = []

        async def func(value):
            value = await duet.completed_future(value * 2)
            value = await duet.completed_future(value * 3)
            side_effects.append(value)

        assert duet.run(func, 1) is None
        assert side_effects == [2 * 3]  # make sure func ran to completion

    def test_nested_functions(self):
        async def func(value):
            value = await sub_func(value * 2)
            return value * 3

        async def sub_func(value):
            value = await duet.completed_future(value * 5)
            return value * 7

        assert duet.run(func, 1) == 2 * 3 * 5 * 7

    def test_nested_functions_returning_none(self):
        side_effects = []

        async def func(value):
            value2 = await sub_func(value * 2)
            return value * 3, value2

        async def sub_func(value):
            value = await duet.completed_future(value * 5)
            value = await duet.completed_future(value * 7)
            side_effects.append(value)

        assert duet.run(func, 1) == (3, None)
        assert side_effects == [2 * 5 * 7]

    def test_failed_future(self):
        async def func(value):
            try:
                await duet.failed_future(Exception())
                return value * 2
            except Exception:
                return value * 3

        assert duet.run(func, 1) == 3

    def test_failed_nested_generator(self):
        side_effects = []

        async def func(value):
            try:
                await sub_func(value * 2)
                return value * 3
            except Exception:
                return value * 5

        async def sub_func(value):
            await duet.failed_future(Exception())
            side_effects.append(value * 7)

        assert duet.run(func, 1) == 5
        assert side_effects == []

    @pytest.mark.parametrize("fail_func", fail_funcs)
    def test_failure_propagates(self, fail_func):
        with pytest.raises(Fail):
            duet.run(fail_func)

    def test_await_non_future(self):
        async def func():
            with pytest.raises(TypeError):
                await None
            return "ok"

        assert duet.run(func) == "ok"

    def test_failure_does_not_hang_if_other_tasks_ready_in_same_tick(self) -> None:
        """duet.run cleans up tasks that were ready when the root task failed."""
        log: List[type] = []
        main_go: duet.AwaitableFuture[None] = duet.AwaitableFuture()

        async def other() -> None:
            main_go.set_result(None)
            try:
                # Be ready again in the next tick, after the main task.
                await duet.completed_future(None)
                await duet.AwaitableFuture()  # Never completes.
            except BaseException as e:
                log.append(type(e))
                raise

        async def main() -> None:
            # Spawn a task without a main task, like the root task. It is not
            # waited for by any scope, so the root task can fail while it is
            # still running.
            impl.current_scheduler().spawn(other())
            await main_go
            raise Fail()

        errors: List[BaseException] = []

        def run() -> None:
            try:
                duet.run(main)
            except BaseException as e:
                errors.append(e)

        # Without the fix, duet.run hangs, so run it in a thread with a timeout.
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        thread.join(timeout=5)
        assert not thread.is_alive(), "duet.run hung"
        assert [type(e) for e in errors] == [Fail]
        assert log == [duet.ScopeExit]


class TestPmap:
    def test_ordering(self):
        """pmap results are in order, even if funcs finish out of order."""
        finished = []

        async def func(value):
            iterations = 10 - value
            for i in range(iterations):
                await duet.completed_future(i)
            finished.append(value)
            return value * 2

        results = duet.pmap(func, range(10), limit=10)
        assert results == [i * 2 for i in range(10)]
        assert finished == list(reversed(range(10)))

    @pytest.mark.parametrize("limit", [3, 10, None])
    def test_failure(self, limit):
        async def foo(i):
            if i == 7:
                raise ValueError("I do not like 7 :-(")
            return 7 * i

        with pytest.raises(ValueError):
            duet.pmap(foo, range(100), limit=limit)


class TestPstarmap:
    def test_ordering(self):
        """pstarmap results are in order, even if funcs finish out of order."""
        finished = []

        async def func(a, b):
            value = 5 * a + b
            iterations = 10 - value
            for i in range(iterations):
                await duet.completed_future(i)
            finished.append(value)
            return value * 2

        args_iter = ((a, b) for a in range(2) for b in range(5))
        results = duet.pstarmap(func, args_iter, limit=10)
        assert results == [i * 2 for i in range(10)]
        assert finished == list(reversed(range(10)))


class TestPmapAsync:
    @duet.sync
    async def test_ordering(self):
        """pmap_async results in order, even if funcs finish out of order."""
        finished = []

        async def func(value):
            iterations = 10 - value
            for i in range(iterations):
                await duet.completed_future(i)
            finished.append(value)
            return value * 2

        results = await duet.pmap_async(func, range(10), limit=10)
        assert results == [i * 2 for i in range(10)]
        assert finished == list(reversed(range(10)))

    @duet.sync
    async def test_laziness(self):
        live = set()

        async def func(i):
            num_live = len(live)
            live.add(i)
            await duet.completed_future(i)
            live.remove(i)
            return num_live

        num_lives = await duet.pmap_async(func, range(100), limit=10)
        assert all(num_live <= 10 for num_live in num_lives)


class TestPstarmapAsync:
    @duet.sync
    async def test_ordering(self):
        """pstarmap_async results in order, even if funcs finish out of order."""
        finished = []

        async def func(a, b):
            value = 5 * a + b
            iterations = 10 - value
            for i in range(iterations):
                await duet.completed_future(i)
            finished.append(value)
            return value * 2

        args_iter = ((a, b) for a in range(2) for b in range(5))
        results = await duet.pstarmap_async(func, args_iter, limit=10)
        assert results == [i * 2 for i in range(10)]
        assert finished == list(reversed(range(10)))


class TestLimiter:
    @duet.sync
    async def test_ordering(self):
        """Check that waiting coroutines acquire limiter in order."""
        limiter = duet.Limiter(1)
        acquired = []

        async def func(i):
            async with limiter:
                acquired.append(i)
                await duet.completed_future(None)

        async with duet.new_scope() as scope:
            for i in range(10):
                scope.spawn(func, i)

        assert acquired == sorted(acquired)

    @duet.sync
    async def test_resize_capacity(self) -> None:
        """Check that resizing correctly lets running tasks complete."""
        limiter = duet.Limiter(3)

        async with duet.new_scope() as scope:
            acqs: List[duet.AwaitableFuture[None]] = []
            completed: List[int] = []
            unlocks: List[duet.AwaitableFuture[None]] = []
            dones: List[duet.AwaitableFuture[None]] = []

            def spawn(i: int) -> None:
                """Spawn a new "controllable" async task.

                We can await limiter slot acquisition, and await when the task
                completes.
                """
                acq: duet.AwaitableFuture[None] = duet.AwaitableFuture()
                done: duet.AwaitableFuture[None] = duet.AwaitableFuture()
                unlock: duet.AwaitableFuture[None] = duet.AwaitableFuture()

                acqs.append(acq)
                dones.append(done)
                unlocks.append(unlock)

                async def func():
                    async with limiter:
                        acq.set_result(None)
                        await unlock
                    done.set_result(None)
                    completed.append(i)

                scope.spawn(func)

            # Spawn three tasks.
            for i in range(3):
                spawn(i)

            # Wait for the last task to acquire the limiter.
            await acqs[-1]

            # Resize the limiter down to 2.
            limiter.capacity = 2
            assert not limiter.is_available()

            # unlock one, and ensure the limiter is still unavailable.
            unlocks.pop(0).set_result(None)
            assert not limiter.is_available()
            await dones.pop(0)

            # unlock one more, which should free a slot.
            unlocks.pop(0).set_result(None)
            await dones.pop(0)
            assert limiter.is_available()

            # acquire again, this time hitting the limit of 2 again.
            spawn(3)
            await acqs[-1]
            assert not limiter.is_available()

            # complete all tasks.
            for f in unlocks:
                f.set_result(None)

        # Ensure that all spawned tasks completed in the right order.
        assert completed == list(range(4))

    @duet.sync
    async def test_cancel(self) -> None:
        limiter = duet.Limiter(1)

        async def func(
            ready: duet.AwaitableFuture[duet.Scope], done: duet.AwaitableFuture[Tuple[bool, bool]]
        ) -> None:
            """Acquired and release the lock, and record what happened."""
            async with duet.new_scope(timeout=1) as scope:
                ready.set_result(scope)
                acquired = False
                cancelled = False
                try:
                    async with limiter:
                        acquired = True
                except duet.CancelledError:
                    cancelled = True
                done.set_result((acquired, cancelled))

        async with contextlib.AsyncExitStack() as exit_stack:
            scope = await exit_stack.enter_async_context(duet.new_scope())

            # first acquire the lock
            await exit_stack.enter_async_context(limiter)

            # now spawn two coroutines that will attempt to acquire the lock
            ready1: duet.AwaitableFuture[duet.Scope] = duet.AwaitableFuture()
            done1: duet.AwaitableFuture[Tuple[bool, bool]] = duet.AwaitableFuture()
            scope.spawn(func, ready1, done1)
            scope1 = await ready1

            ready2: duet.AwaitableFuture[duet.Scope] = duet.AwaitableFuture()
            done2: duet.AwaitableFuture[Tuple[bool, bool]] = duet.AwaitableFuture()
            scope.spawn(func, ready2, done2)
            _scope2 = await ready2

            # cancel the first waiting coroutine
            scope1.cancel()

        # ensure that first coroutine was cancelled and second coroutine got the lock.
        async with duet.new_scope(timeout=0.1):
            acquired1, cancelled1 = await done1
            acquired2, cancelled2 = await done2
            assert cancelled1 and not acquired1
            assert acquired2 and not cancelled2

    @duet.sync
    async def test_cancel_after_enqueuing(self) -> None:
        limiter = duet.Limiter(1)

        scope_future: duet.AwaitableFuture[duet.Scope] = duet.AwaitableFuture()

        async def job1() -> None:
            async with limiter:
                assert limiter._count == 1
                scope = await scope_future
            scope.cancel()

        async def job2() -> None:
            async with duet.new_scope() as scope:
                scope_future.set_result(scope)
                with pytest.raises(duet.CancelledError):
                    async with limiter:
                        raise RuntimeError("should not get here")

        async def job3() -> None:
            async with limiter:
                pass

        async with duet.new_scope(timeout=1) as scope:
            scope.spawn(job1)
            scope.spawn(job2)
            scope.spawn(job3)

    @duet.sync
    async def test_interrupt_after_wakeup_passes_slot_to_next_waiter(self) -> None:
        """A waiter interrupted after being woken up must pass its slot on.

        Here the waiter is interrupted by a failing sibling task in its scope, so
        it gets an Interrupt rather than a CancelledError.
        """
        limiter = duet.Limiter(1)
        holder_entered: duet.AwaitableFuture[None] = duet.AwaitableFuture()
        release_holder: duet.AwaitableFuture[None] = duet.AwaitableFuture()
        acquired = []

        async def holder() -> None:
            async with limiter:
                holder_entered.set_result(None)
                await release_holder

        async def interrupted_waiter() -> None:
            async with limiter:
                raise RuntimeError("should not get here")

        async def failing_sibling() -> None:
            await release_holder
            raise Fail()

        async def next_waiter() -> None:
            async with limiter:
                acquired.append(True)

        async def scope_with_interrupted_waiter() -> None:
            with pytest.raises(Fail):
                async with duet.new_scope() as scope:
                    scope.spawn(interrupted_waiter)
                    await duet.completed_future(None)
                    scope.spawn(failing_sibling)

        # Without the fix, next_waiter is never woken up, so use a timeout
        # to fail rather than hang.
        async with duet.new_scope(timeout=1) as scope:
            scope.spawn(holder)
            await holder_entered
            scope.spawn(scope_with_interrupted_waiter)
            # Let interrupted_waiter queue on the limiter before spawning next_waiter.
            await duet.completed_future(None)
            await duet.completed_future(None)
            scope.spawn(next_waiter)
            await duet.completed_future(None)  # Let next_waiter queue.
            # Both waiters are queued, interrupted_waiter first.
            assert len(limiter._waiters) == 2
            # Release holder and fail failing_sibling in the same tick, so that
            # interrupted_waiter is woken up before it is interrupted.
            release_holder.set_result(None)

        assert acquired == [True]
        assert limiter._count == 0
        assert limiter.is_available()

    def test_waiter_closed_while_waiting_does_not_wake_next_waiter(self) -> None:
        """A waiter closed while queued (e.g. garbage collected) must not wake another waiter."""
        limiter = duet.Limiter(1)

        async def main() -> None:
            await limiter.__aenter__()  # Take the only slot.
            first = limiter.__aenter__()
            first.send(None)  # Queued.
            second = limiter.__aenter__()
            second.send(None)  # Queued after first.
            first_future, _ = limiter._waiters
            second.close()  # GeneratorExit while waiting, as when garbage collected.
            assert not first_future.done()  # The slot is still held, so first must keep waiting.
            assert limiter._count == 1
            first.close()
            await limiter.__aexit__(None, None, None)
            assert limiter._count == 0

        duet.run(main)


@duet.sync
async def test_sleep():
    start = time.time()
    await duet.sleep(0.5)
    assert abs((time.time() - start) - 0.5) < 0.3


@duet.sync
async def test_sleep_with_timeout():
    start = time.time()
    with pytest.raises(TimeoutError):
        async with duet.timeout_scope(0.5):
            await duet.sleep(10)
    assert abs((time.time() - start) - 0.5) < 0.3


@pytest.mark.xfail(sys.platform == "darwin", reason="MacOS is slow in github CI")
@duet.sync
async def test_repeated_sleep():
    start = time.time()
    for _ in range(5):
        await duet.sleep(0.1)
    assert abs((time.time() - start) - 0.5) < 0.3


@duet.sync
async def test_repeated_sleep_with_timeout():
    start = time.time()
    with pytest.raises(TimeoutError):
        async with duet.timeout_scope(0.5):
            for _ in range(5):
                await duet.sleep(0.2)
    assert abs((time.time() - start) - 0.5) < 0.3


class TestScope:
    @duet.sync
    async def test_run_all(self):
        results = {}

        async def func(a, b):
            results[a, b] = await mul(a, b)

        async with duet.new_scope() as scope:
            for a in range(10):
                for b in range(10):
                    scope.spawn(func, a, b)
        assert results == {(a, b): a * b for a in range(10) for b in range(10)}

    @pytest.mark.parametrize("fail_func", fail_funcs)
    @duet.sync
    async def test_failure_in_spawned_task(self, fail_func):
        after_fail = False
        with pytest.raises(Fail):
            async with duet.new_scope() as scope:
                for a in range(10):
                    scope.spawn(mul, a, a)
                scope.spawn(fail_func)
                after_fail = True  # This should still run.
        assert after_fail

    @duet.sync
    async def test_sync_failure_in_main_task(self):
        # pylint: disable=unreachable
        after_await = False
        with pytest.raises(Fail):
            async with duet.new_scope() as scope:
                scope.spawn(mul, 2, 3)
                raise Fail()
                after_await = True  # This should not run.
        assert not after_await
        # pyline: enable=unreachable

    @duet.sync
    async def test_async_failure_in_main_task(self):
        after_await = False
        with pytest.raises(Fail):
            async with duet.new_scope() as scope:
                scope.spawn(mul, 2, 3)
                await duet.failed_future(Fail())
                after_await = True  # This should not run.
        assert not after_await

    def test_scope_exit_in_nested_scope(self) -> None:
        """A task interrupted by its parent scope raises ScopeExit, even in nested scope."""

        caught: List[BaseException] = []
        sleeping: duet.AwaitableFuture[None] = duet.AwaitableFuture()

        async def func(i: int) -> None:
            if i == 0:
                try:
                    sleeping.set_result(None)
                    await duet.sleep(10)
                except BaseException as e:
                    caught.append(e)
                    raise
            else:
                await sleeping  # Fail only once func(0) is inside duet.sleep.
                raise Fail()

        with pytest.raises(Fail):
            duet.run(duet.pmap_async, func, [0, 1])
        assert len(caught) == 1
        assert isinstance(caught[0], duet.ScopeExit)

    @pytest.mark.parametrize("wait", ["future", "nested_scope"])
    def test_task_error_bypasses_except_exception_in_block(self, wait: str) -> None:
        """A failed task unwinds the block with ScopeExit and raises its error at scope exit."""
        caught: List[BaseException] = []
        after_except = False
        raised = Fail("from child")

        async def fail() -> None:
            await duet.completed_future(None)
            raise raised

        async def main() -> None:
            nonlocal after_except
            async with duet.new_scope() as scope:
                scope.spawn(fail)
                try:
                    if wait == "future":
                        await duet.AwaitableFuture()  # Never completes.
                    else:
                        await duet.sleep(10)
                except Exception as e:
                    caught.append(e)
                after_except = True

        with pytest.raises(Fail) as exc_info:
            duet.run(main)
        assert exc_info.value is raised
        assert exc_info.value.__suppress_context__
        assert caught == []
        assert not after_except

    def test_task_error_unwinds_retry_loop_in_block(self) -> None:
        """A try/except Exception retry loop in the block cannot swallow a task error and hang."""

        async def fail() -> None:
            await duet.completed_future(None)
            raise Fail()

        async def main() -> None:
            async with duet.new_scope() as scope:
                scope.spawn(fail)
                while True:
                    try:
                        await duet.AwaitableFuture()  # Never completes.
                    except Exception:
                        continue

        errors = run_with_hang_guard(main)
        assert [type(e) for e in errors] == [Fail]

    def test_task_error_interrupts_siblings_immediately_despite_except_exception(self) -> None:
        """Sibling tasks are interrupted immediately even when the block catches Exception."""
        caught: List[BaseException] = []

        async def fail() -> None:
            await duet.completed_future(None)
            raise Fail()

        async def sleep() -> None:
            try:
                await duet.sleep(10)
            except BaseException as e:
                caught.append(e)
                raise

        async def main() -> None:
            async with duet.new_scope() as scope:
                scope.spawn(fail)
                scope.spawn(sleep)
                try:
                    await duet.AwaitableFuture()  # Never completes.
                except Exception:
                    pass
                await duet.sleep(10)

        start = time.time()
        with pytest.raises(Fail):
            duet.run(main)
        assert [type(e) for e in caught] == [duet.ScopeExit]
        assert time.time() - start < 0.5

    def test_nested_scope_does_not_unwrap_outer_task_error(self) -> None:
        """An outer scope's task error unwinds through an inner scope without early unwrapping."""
        inner_caught = False
        outer_block_caught = False
        inner_bg_errors: List[BaseException] = []

        async def outer_fail() -> None:
            await duet.completed_future(None)
            await duet.completed_future(None)
            raise Fail()

        async def inner_bg() -> None:
            try:
                await duet.AwaitableFuture()
            except BaseException as e:
                inner_bg_errors.append(e)
                raise

        async def main() -> None:
            nonlocal inner_caught, outer_block_caught
            async with duet.new_scope() as outer:
                outer.spawn(outer_fail)
                try:
                    async with duet.new_scope() as inner:
                        inner.spawn(inner_bg)
                        try:
                            await duet.AwaitableFuture()
                        except Exception:
                            inner_caught = True
                except Exception:
                    outer_block_caught = True

        with pytest.raises(Fail):
            duet.run(main)
        assert not inner_caught
        assert not outer_block_caught
        assert [type(e) for e in inner_bg_errors] == [duet.ScopeExit]

    def test_outer_block_can_catch_inner_scope_task_error(self) -> None:
        """An inner scope unwraps its own failed task's error at the inner scope boundary."""

        async def fail() -> None:
            await duet.completed_future(None)
            raise Fail()

        async def main() -> str:
            async with duet.new_scope():
                with pytest.raises(Fail):
                    async with duet.new_scope() as inner:
                        inner.spawn(fail)
                        await duet.AwaitableFuture()
                return "recovered"

        assert duet.run(main) == "recovered"

    def test_task_error_raised_if_scope_exit_swallowed_in_block(self) -> None:
        """Even if the block catches ScopeExit and exits normally, the task error is raised."""
        sibling_errors: List[BaseException] = []

        async def fail() -> None:
            await duet.completed_future(None)
            raise Fail()

        async def sibling() -> None:
            try:
                await duet.sleep(10)
            except BaseException as e:
                sibling_errors.append(e)
                raise

        async def main() -> None:
            async with duet.new_scope() as scope:
                scope.spawn(fail)
                scope.spawn(sibling)
                try:
                    await duet.AwaitableFuture()
                except duet.ScopeExit:
                    pass

        with pytest.raises(Fail):
            duet.run(main)
        assert [type(e) for e in sibling_errors] == [duet.ScopeExit]

    def test_task_error_preserves_explicit_cause(self) -> None:
        """Unwrapping a background task's error preserves its explicit __cause__."""

        async def fail() -> None:
            await duet.completed_future(None)
            raise ValueError("wrapped") from KeyError("root")

        async def main() -> None:
            async with duet.new_scope() as scope:
                scope.spawn(fail)
                await duet.AwaitableFuture()

        with pytest.raises(ValueError, match="wrapped") as exc_info:
            duet.run(main)
        assert isinstance(exc_info.value.__cause__, KeyError)
        assert exc_info.value.__suppress_context__

    def test_caught_keyboard_interrupt_from_task_not_reraised(self) -> None:
        """Only Exceptions use ScopeExit unwrapping; a handled BaseException is not re-raised."""

        async def interrupt() -> None:
            await duet.completed_future(None)
            raise KeyboardInterrupt()

        async def main() -> str:
            async with duet.new_scope() as scope:
                scope.spawn(interrupt)
                try:
                    await duet.AwaitableFuture()  # Never completes.
                except KeyboardInterrupt:
                    pass
            return "done"

        assert duet.run(main) == "done"

    def test_scope_clears_error_reference_on_exit(self) -> None:
        """Scope clears references to the failed task's error when exiting."""
        scopes: List[duet.Scope] = []

        async def fail() -> None:
            await duet.completed_future(None)
            raise Fail()

        async def main() -> None:
            async with duet.new_scope() as scope:
                scopes.append(scope)
                scope.spawn(fail)
                await duet.AwaitableFuture()

        with pytest.raises(Fail):
            duet.run(main)
        assert scopes[0]._error is None
        assert scopes[0]._error_exit.__traceback__ is None

    def test_task_error_during_inner_cleanup_raised_on_outer_exit(self) -> None:
        """An outer task error while an inner scope cleans up is still raised."""
        inner_cleaning_up: duet.AwaitableFuture[None] = duet.AwaitableFuture()
        outer_failed: duet.AwaitableFuture[None] = duet.AwaitableFuture()

        async def fail_outer() -> None:
            await inner_cleaning_up
            try:
                raise Fail()
            finally:
                outer_failed.set_result(None)

        async def inner_child() -> None:
            try:
                await duet.AwaitableFuture()
            finally:
                inner_cleaning_up.set_result(None)
                await outer_failed

        async def main() -> None:
            async with duet.new_scope() as outer:
                outer.spawn(fail_outer)
                try:
                    async with duet.new_scope() as inner:
                        inner.spawn(inner_child)
                        await duet.completed_future(None)
                        raise ValueError("inner")
                except ValueError:
                    pass

        with pytest.raises(Fail):
            duet.run(main)

    @duet.sync
    async def test_timeout(self):
        future = duet.AwaitableFuture()
        start = time.time()
        with pytest.raises(TimeoutError):
            async with duet.timeout_scope(0.5):
                await future
        assert abs((time.time() - start) - 0.5) < 0.2
        assert future.cancelled()

    @duet.sync
    async def test_deadline(self):
        future = duet.AwaitableFuture()
        start = time.time()
        with pytest.raises(TimeoutError):
            async with duet.deadline_scope(time.time() + 0.5):
                await future
        assert abs((time.time() - start) - 0.5) < 0.2
        assert future.cancelled()

    @duet.sync
    async def test_timeout_completes_within_timeout(self):
        with concurrent.futures.ThreadPoolExecutor() as executor:
            start = time.time()
            async with duet.timeout_scope(10):
                future = executor.submit(time.sleep, 0.5)
                await duet.awaitable(future)
            assert abs((time.time() - start) - 0.5) < 0.2

    @duet.sync
    async def test_scope_timeout_cancels_all_subtasks(self):
        futures = []
        task_errors = []

        async def task():
            try:
                f = duet.AwaitableFuture()
                futures.append(f)
                await f
            except BaseException as e:
                task_errors.append(type(e))
                raise

        start = time.time()
        with pytest.raises(TimeoutError):
            async with duet.new_scope(timeout=0.5) as scope:
                scope.spawn(task)
                scope.spawn(task)
                await duet.AwaitableFuture()
        assert abs((time.time() - start) - 0.5) < 0.2
        assert task_errors == [duet.ScopeExit, duet.ScopeExit]
        assert all(f.cancelled() for f in futures)

    def test_scope_timeout_unwinds_subtask_catching_timeout_and_exception(self) -> None:
        """Subtasks catching TimeoutError or Exception cannot swallow a scope timeout."""
        caught: List[type] = []

        async def retry_on_exception() -> None:
            try:
                while True:
                    try:
                        await duet.AwaitableFuture()
                    except Exception:  # pylint: disable=broad-except
                        continue
            except BaseException as e:
                caught.append(type(e))
                raise

        async def retry_on_timeout() -> None:
            try:
                while True:
                    try:
                        await duet.AwaitableFuture()
                    except TimeoutError:
                        continue
            except BaseException as e:
                caught.append(type(e))
                raise

        async def main() -> None:
            async with duet.new_scope(timeout=0.05) as scope:
                scope.spawn(retry_on_exception)
                scope.spawn(retry_on_timeout)
                await duet.AwaitableFuture()

        assert [type(e) for e in run_with_hang_guard(main)] == [TimeoutError]
        assert caught == [duet.ScopeExit, duet.ScopeExit]

    def test_scope_timeout_does_not_interrupt_subtask_cleanup_after_other_error(self) -> None:
        """A scope's deadline does not fire in a subtask's finally after another error."""
        cleanup_completed = False

        async def bg() -> None:
            nonlocal cleanup_completed
            try:
                await duet.AwaitableFuture()
            finally:
                await duet.sleep(0.1)
                cleanup_completed = True

        async def main() -> None:
            async with duet.new_scope(timeout=0.05) as scope:
                scope.spawn(bg)
                await duet.completed_future(None)
                raise Fail()

        assert [type(e) for e in run_with_hang_guard(main)] == [Fail]
        assert cleanup_completed

    def test_caught_timeout_in_block_does_not_cancel_subtasks(self) -> None:
        """Catching TimeoutError in the block leaves subtasks running, like CancelledError."""
        subtask_done = False

        async def bg() -> None:
            nonlocal subtask_done
            await duet.sleep(0.1)
            subtask_done = True

        async def main() -> None:
            async with duet.new_scope(timeout=0.05) as scope:
                scope.spawn(bg)
                try:
                    await duet.AwaitableFuture()
                except TimeoutError:
                    pass

        assert not run_with_hang_guard(main)
        assert subtask_done

    def test_scope_timeout_interrupts_subtask_sleep(self) -> None:
        """A scope timeout interrupts a subtask sleeping with a longer timeout."""
        caught: List[type] = []

        async def bg() -> None:
            try:
                await duet.sleep(10)
            except BaseException as e:
                caught.append(type(e))
                raise

        async def main() -> None:
            async with duet.new_scope(timeout=0.05) as scope:
                scope.spawn(bg)
                await duet.AwaitableFuture()

        assert [type(e) for e in run_with_hang_guard(main)] == [TimeoutError]
        assert caught == [duet.ScopeExit]

    @duet.sync
    async def test_cancel(self):
        task_future = duet.AwaitableFuture()
        scope_future = duet.AwaitableFuture()

        async def main_task():
            with pytest.raises(duet.CancelledError):
                async with duet.new_scope() as scope:
                    scope_future.set_result(scope)
                    await task_future

        async def cancel_task():
            scope = await scope_future
            scope.cancel()

        async with duet.new_scope() as scope:
            scope.spawn(main_task)
            scope.spawn(cancel_task)

        assert task_future.cancelled()

    @duet.sync
    async def test_completed_deadline_scopes_with_subtasks_do_not_block_later_deadlines(
        self,
    ) -> None:
        """Completed child tasks must not leave stale deadlines that stall later sleeps."""

        async def fast_subtask() -> None:
            await duet.completed_future(None)

        # Create several sequential deadline scopes with distinct timestamps that
        # all finish well before their deadlines expire.
        for _ in range(10):
            async with duet.new_scope(timeout=0.05) as scope:
                scope.spawn(fast_subtask)
                scope.spawn(fast_subtask)
            await duet.sleep(0.005)

        # Sleep past all previous deadlines. Use a background thread watchdog so a
        # regression fails fast instead of hanging the test suite.
        watchdog_fired = False
        stop_watchdog = threading.Event()
        done: duet.AwaitableFuture[None] = duet.AwaitableFuture()

        async def sleeper() -> None:
            await duet.sleep(0.15)
            done.try_set_result(None)

        def watchdog() -> None:
            nonlocal watchdog_fired
            if not stop_watchdog.wait(2.0) and done.try_set_result(None):
                watchdog_fired = True

        thread = threading.Thread(target=watchdog)
        thread.start()
        try:
            try:
                async with duet.new_scope() as scope:
                    scope.spawn(sleeper)
                    await done
                    scope.cancel()
            except duet.CancelledError:
                pass
        finally:
            stop_watchdog.set()
            thread.join()
        assert not watchdog_fired

    @duet.sync
    async def test_uninterruptible_scope_cleanup_does_not_block_later_deadlines(self) -> None:
        """An expired deadline on an uninterruptible task must not stall other deadlines."""
        release: duet.AwaitableFuture[None] = duet.AwaitableFuture()
        watchdog_fired = False
        stop_watchdog = threading.Event()

        async def bg() -> None:
            try:
                await duet.AwaitableFuture()
            finally:
                await release

        async def sibling() -> None:
            await duet.sleep(0.15)
            release.try_set_result(None)

        def watchdog() -> None:
            nonlocal watchdog_fired
            if not stop_watchdog.wait(2.0) and release.try_set_result(None):
                watchdog_fired = True

        thread = threading.Thread(target=watchdog)
        thread.start()
        try:
            async with duet.new_scope() as outer:
                outer.spawn(sibling)
                with pytest.raises(Fail):
                    # Outer 0.08s deadline expires while main_task is uninterruptible
                    # waiting for bg() to finish.
                    async with duet.timeout_scope(0.08):
                        async with duet.new_scope(timeout=0.05) as inner:
                            inner.spawn(bg)
                            await duet.completed_future(None)
                            raise Fail()
        finally:
            stop_watchdog.set()
            thread.join()
        assert not watchdog_fired

    @duet.sync
    async def test_timeout_not_starved_by_ready_tasks(self) -> None:
        start = time.time()
        with pytest.raises(TimeoutError):
            async with duet.timeout_scope(0.05):
                while True:
                    await duet.completed_future(None)
        assert time.time() - start < 1.0

    @duet.sync
    async def test_completed_subtask_not_retained_by_deadline_queue(self) -> None:
        payload_refs = []

        async def child() -> None:
            payload = _Payload()
            payload_refs.append(weakref.ref(payload))
            await duet.completed_future(payload)

        async with duet.new_scope(timeout=60) as scope:
            scope.spawn(child)
            # Keep a shorter deadline on the heap so the invalidated entry cannot
            # simply be popped from the top of the heap before this check.
            await duet.sleep(0.05)
            gc.collect()
            assert len(payload_refs) == 1
            assert payload_refs[0]() is None

    def test_cancel_from_own_block(self) -> None:
        """A scope cancelled from its own block raises CancelledError at the next await."""
        future: duet.AwaitableFuture[None] = duet.AwaitableFuture()

        async def main() -> None:
            async with duet.new_scope() as scope:
                scope.cancel()
                await future

        try:
            errors = run_with_hang_guard(main)
        finally:
            future.try_set_result(None)  # Don't leave the thread blocked if it hung.
        assert [type(e) for e in errors] == [duet.CancelledError]
        assert future.cancelled()

    def test_cancel_from_own_block_in_sleep(self) -> None:
        """A scope cancelled from its own block raises CancelledError in a later sleep."""

        async def main() -> None:
            async with duet.new_scope() as scope:
                scope.cancel()
                await duet.sleep(10)

        errors = run_with_hang_guard(main)
        assert [type(e) for e in errors] == [duet.CancelledError]

    def test_cancel_from_own_block_interrupts_tasks(self) -> None:
        """Cancelling a scope from its own block interrupts its background tasks."""
        task_errors: List[BaseException] = []

        async def task() -> None:
            try:
                await duet.AwaitableFuture()  # Never completes.
            except BaseException as e:
                task_errors.append(e)
                raise

        async def main() -> None:
            async with duet.new_scope() as scope:
                scope.spawn(task)
                await duet.completed_future(None)  # Let the task start waiting.
                scope.cancel()

        errors = run_with_hang_guard(main)
        assert [type(e) for e in errors] == [duet.CancelledError]
        assert [type(e) for e in task_errors] == [duet.ScopeExit]

    def test_cancel_from_own_block_without_await_or_tasks(self) -> None:
        """Cancelling a scope with no await or spawned tasks raises at scope exit."""
        after_scope = False

        async def main() -> None:
            nonlocal after_scope
            with pytest.raises(duet.CancelledError):
                async with duet.new_scope() as scope:
                    scope.cancel()
            # CancelledError must not leak to subsequent awaits outside the scope.
            await duet.completed_future(None)
            after_scope = True

        duet.run(main)
        assert after_scope

        # Also verify CancelledError is raised (not dropped) when nothing follows the scope.
        async def main_no_following_await() -> None:
            async with duet.new_scope() as scope:
                scope.cancel()

        with pytest.raises(duet.CancelledError):
            duet.run(main_no_following_await)

    def test_cancel_from_own_block_then_raise_with_tasks(self) -> None:
        """A pending scope.cancel() must not interrupt error cleanup or mask the error."""
        events: List[str] = []

        async def task() -> None:
            try:
                await duet.AwaitableFuture()  # Never completes.
            except duet.ScopeExit:
                events.append("task_interrupted")
                await duet.completed_future(None)
                events.append("task_cleanup_done")
                raise

        async def main() -> None:
            with pytest.raises(Fail):
                async with duet.new_scope() as scope:
                    scope.spawn(task)
                    await duet.completed_future(None)  # Let task start waiting.
                    scope.cancel()
                    raise Fail()
            events.append("after_scope")
            assert impl.current_task().interruptible
            # Sleep verifies task is still interruptible and no CancelledError leaked.
            await duet.sleep(0.01)
            events.append("after_sleep")

        duet.run(main)
        assert events == ["task_interrupted", "task_cleanup_done", "after_scope", "after_sleep"]

    def test_cancel_from_own_block_then_raise_without_tasks(self) -> None:
        """A pending scope.cancel() is discarded on error exit even with no spawned tasks."""
        completed = False

        async def main() -> None:
            nonlocal completed
            with pytest.raises(Fail):
                async with duet.new_scope() as scope:
                    scope.cancel()
                    raise Fail()
            await duet.completed_future(None)
            completed = True

        duet.run(main)
        assert completed

    @pytest.mark.parametrize("spawn_in_inner", [False, True])
    def test_outer_cancel_preserved_when_inner_scope_raises(self, spawn_in_inner: bool) -> None:
        """An outer scope's pending cancel is preserved when an inner scope exits with an error."""
        events: List[str] = []

        async def child() -> None:
            try:
                await duet.AwaitableFuture()
            except duet.ScopeExit:
                await duet.completed_future(None)
                events.append("child_done")
                raise

        async def main() -> None:
            async with duet.new_scope() as outer:
                with pytest.raises(Fail):
                    async with duet.new_scope() as inner:
                        if spawn_in_inner:
                            inner.spawn(child)
                            await duet.completed_future(None)
                        outer.cancel()
                        raise Fail()
                events.append("after_inner")
                assert impl.current_task().interruptible
                await duet.AwaitableFuture()  # Should be interrupted by outer.cancel().

        errors = run_with_hang_guard(main)
        assert [type(e) for e in errors] == [duet.CancelledError]
        expected = ["child_done", "after_inner"] if spawn_in_inner else ["after_inner"]
        assert events == expected

    def test_pending_keyboard_interrupt_reposted_when_scope_raises(self) -> None:
        """A pending KeyboardInterrupt is not lost when a scope exits via another error."""
        events: List[str] = []

        async def child() -> None:
            try:
                await duet.AwaitableFuture()
            except duet.ScopeExit:
                await duet.completed_future(None)
                events.append("child_done")
                raise

        async def main() -> None:
            with pytest.raises(Fail):
                async with duet.new_scope() as scope:
                    scope.spawn(child)
                    await duet.completed_future(None)
                    impl.current_task().interrupt(KeyboardInterrupt())
                    raise Fail()
            events.append("after_scope")
            await duet.completed_future(None)
            events.append("unreachable")

        with pytest.raises(KeyboardInterrupt):
            duet.run(main)
        assert events == ["child_done", "after_scope"]

    @pytest.mark.parametrize("with_task", [False, True])
    def test_cancel_after_scope_exited_does_not_interrupt_outer_scope(
        self, with_task: bool
    ) -> None:
        """Calling cancel() on an already-exited scope is a no-op."""
        completed = False

        async def child() -> None:
            await duet.completed_future(None)

        async def main() -> None:
            nonlocal completed
            inner_ready: duet.AwaitableFuture[duet.Scope] = duet.AwaitableFuture()
            inner_exited: duet.AwaitableFuture[None] = duet.AwaitableFuture()

            async def late_canceller() -> None:
                inner = await inner_ready
                await inner_exited
                inner.cancel()

            async with duet.new_scope() as outer:
                outer.spawn(late_canceller)
                async with duet.new_scope() as inner:
                    inner_ready.set_result(inner)
                    if with_task:
                        inner.spawn(child)
                # Direct post-exit cancel on the same task must be a no-op.
                inner.cancel()
                # Cross-task post-exit cancel must also be a no-op.
                inner_exited.set_result(None)
                await duet.sleep(0.02)
                completed = True

        duet.run(main)
        assert completed

    def test_cancel_during_error_cleanup_does_not_leak(self) -> None:
        """Calling scope.cancel() while the scope is cleaning up an error does not leak."""
        completed = False

        async def main() -> None:
            nonlocal completed
            async with duet.new_scope():
                with pytest.raises(Fail):
                    async with duet.new_scope() as inner:

                        async def child() -> None:
                            try:
                                await duet.AwaitableFuture()
                            finally:
                                inner.cancel()

                        inner.spawn(child)
                        await duet.completed_future(None)
                        raise Fail()
                await duet.sleep(0.02)
                completed = True

        duet.run(main)
        assert completed

    def test_cancel_while_exiting_with_no_remaining_tasks_does_not_raise(self) -> None:
        """Cancelling a scope in __aexit__ after its last task finished is a no-op."""
        completed = False

        async def main() -> None:
            nonlocal completed
            inner_ready: duet.AwaitableFuture[duet.Scope] = duet.AwaitableFuture()
            go_canceller: duet.AwaitableFuture[None] = duet.AwaitableFuture()

            async def child() -> None:
                return

            async def canceller() -> None:
                inner = await inner_ready
                await go_canceller
                # ReadySet order was [child, canceller, main_task], so child has
                # already completed while main_task is still in inner.__aexit__.
                assert inner._exiting and not inner._exited and not inner._tasks
                inner.cancel()

            async with duet.new_scope() as outer:
                outer.spawn(canceller)
                await duet.completed_future(None)
                async with duet.new_scope() as inner:
                    inner_ready.set_result(inner)
                    await duet.completed_future(None)
                    inner.spawn(child)
                    go_canceller.set_result(None)
                # inner exited cleanly without CancelledError; outer must stay unaffected.
                await duet.sleep(0.02)
                completed = True

        duet.run(main)
        assert completed

    def test_scope_exit_not_lost_when_subtask_cleaning_up_inner_scope(self) -> None:
        """ScopeExit sent while a subtask is uninterruptible is delivered afterward."""
        inner_cleaning_up: duet.AwaitableFuture[None] = duet.AwaitableFuture()
        release_grandchild: duet.AwaitableFuture[None] = duet.AwaitableFuture()
        child_tasks: List[impl.Task] = []
        child_errors: List[type] = []

        async def grandchild() -> None:
            try:
                await duet.AwaitableFuture()
            finally:
                inner_cleaning_up.set_result(None)
                await release_grandchild

        async def child() -> None:
            child_tasks.append(impl.current_task())
            try:
                async with duet.new_scope() as inner:
                    inner.spawn(grandchild)
                    await duet.completed_future(None)
                    raise ValueError("inner")
            except ValueError:
                pass
            try:
                await duet.AwaitableFuture()
            except BaseException as e:
                child_errors.append(type(e))
                raise

        async def releaser() -> None:
            await inner_cleaning_up
            await duet.completed_future(None)
            release_grandchild.set_result(None)

        async def main() -> None:
            async with duet.new_scope() as top:
                top.spawn(releaser)
                with pytest.raises(Fail):
                    async with duet.new_scope() as outer:
                        outer.spawn(child)
                        await inner_cleaning_up
                        assert not child_tasks[0].interruptible
                        raise Fail()

        assert not run_with_hang_guard(main)
        assert child_errors == [duet.ScopeExit]

    def test_scope_exit_supersedes_pending_inner_task_error_exit(self) -> None:
        """An outer ScopeExit supersedes a subtask's pending inner _error_exit."""
        grandchild_go: duet.AwaitableFuture[None] = duet.AwaitableFuture()
        child_tasks: List[impl.Task] = []
        child_errors: List[type] = []

        async def grandchild() -> None:
            await grandchild_go
            raise ValueError("inner")

        async def child() -> None:
            child_tasks.append(impl.current_task())
            try:
                try:
                    async with duet.new_scope() as inner:
                        inner.spawn(grandchild)
                        await duet.AwaitableFuture()
                except ValueError:
                    await duet.AwaitableFuture()
            except BaseException as e:
                child_errors.append(type(e))
                raise

        async def main() -> None:
            async with duet.new_scope() as outer:
                outer.spawn(child)
                await duet.completed_future(None)
                await duet.completed_future(None)
                # Wake grandchild first, then main_task in the same tick; child
                # gets inner._error_exit queued by grandchild before main_task fails.
                grandchild_go.set_result(None)
                await duet.completed_future(None)
                assert isinstance(child_tasks[0]._interrupt, duet.ScopeExit)
                raise Fail()

        assert [type(e) for e in run_with_hang_guard(main)] == [Fail]
        assert child_errors == [duet.ScopeExit]

    def test_scope_exit_superseding_keyboard_interrupt_preserves_sigint(self) -> None:
        """Superseding a subtask's pending KeyboardInterrupt re-posts SIGINT."""
        child_started: duet.AwaitableFuture[None] = duet.AwaitableFuture()
        child_tasks: List[impl.Task] = []
        child_errors: List[type] = []

        async def child() -> None:
            child_tasks.append(impl.current_task())
            child_started.set_result(None)
            try:
                await duet.AwaitableFuture()
            except BaseException as e:
                child_errors.append(type(e))
                raise

        async def main() -> None:
            with pytest.raises(Fail):
                async with duet.new_scope() as scope:
                    scope.spawn(child)
                    await child_started
                    child_tasks[0].interrupt(KeyboardInterrupt())
                    assert isinstance(child_tasks[0]._interrupt, KeyboardInterrupt)
                    raise Fail()
            await duet.AwaitableFuture()

        assert [type(e) for e in run_with_hang_guard(main)] == [KeyboardInterrupt]
        assert child_errors == [duet.ScopeExit]

    def test_task_error_during_inner_cleanup_interrupts_subsequent_await(self) -> None:
        """An outer task error while an inner scope cleans up interrupts later awaits."""
        inner_cleaning_up: duet.AwaitableFuture[None] = duet.AwaitableFuture()
        outer_failed: duet.AwaitableFuture[None] = duet.AwaitableFuture()

        async def fail_outer() -> None:
            await inner_cleaning_up
            try:
                raise Fail()
            finally:
                outer_failed.set_result(None)

        async def inner_child() -> None:
            try:
                await duet.AwaitableFuture()
            finally:
                inner_cleaning_up.set_result(None)
                await outer_failed

        async def main() -> None:
            async with duet.new_scope() as outer:
                outer.spawn(fail_outer)
                try:
                    async with duet.new_scope() as inner:
                        inner.spawn(inner_child)
                        await duet.completed_future(None)
                        raise ValueError("inner")
                except ValueError:
                    pass
                await duet.AwaitableFuture()

        assert [type(e) for e in run_with_hang_guard(main)] == [Fail]

    @pytest.mark.parametrize("catch_cancel", [False, True])
    def test_task_error_queued_behind_outer_cancel_preserves_order(
        self, catch_cancel: bool
    ) -> None:
        """A task error queued behind an outer cancel preserves order and is not lost."""
        go: duet.AwaitableFuture[None] = duet.AwaitableFuture()
        outer_scopes: List[duet.Scope] = []
        completed_after_cancel = False

        async def canceller() -> None:
            await go
            outer_scopes[0].cancel()

        async def fail_inner() -> None:
            await go
            raise Fail()

        async def main() -> None:
            nonlocal completed_after_cancel
            try:
                async with duet.new_scope() as outer:
                    outer_scopes.append(outer)
                    outer.spawn(canceller)
                    async with duet.new_scope() as inner:
                        inner.spawn(fail_inner)
                        await duet.completed_future(None)
                        # ReadySet runs canceller, then fail_inner, then main_task.
                        go.set_result(None)
                        try:
                            await duet.AwaitableFuture()
                        except duet.CancelledError:
                            if not catch_cancel:
                                raise
                            await duet.AwaitableFuture()
            except duet.CancelledError:
                assert not catch_cancel
                # Ensure inner._error_exit was discarded and does not leak.
                await duet.completed_future(None)
                completed_after_cancel = True

        errors = run_with_hang_guard(main)
        if catch_cancel:
            assert [type(e) for e in errors] == [Fail]
        else:
            assert not errors
            assert completed_after_cancel

    def test_task_error_during_own_scope_teardown_does_not_leak(self) -> None:
        """A subtask failing during its own scope's error teardown does not leak ScopeExit."""
        completed = False

        async def child() -> None:
            try:
                await duet.AwaitableFuture()
            finally:
                raise RuntimeError("cleanup error")

        async def main() -> None:
            nonlocal completed
            with pytest.raises(Fail):
                async with duet.new_scope() as scope:
                    scope.spawn(child)
                    await duet.completed_future(None)
                    raise Fail()
            await duet.completed_future(None)
            completed = True

        assert not run_with_hang_guard(main)
        assert completed

    def test_duet_run_cleanup_interrupts_uninterruptible_task(self) -> None:
        """duet.run cleanup delivers ScopeExit to a temporarily uninterruptible task."""
        cleaning_up: duet.AwaitableFuture[None] = duet.AwaitableFuture()
        release: duet.AwaitableFuture[None] = duet.AwaitableFuture()
        orphan_errors: List[type] = []

        async def inner_child() -> None:
            try:
                await duet.AwaitableFuture()
            finally:
                cleaning_up.set_result(None)
                await release

        async def orphan() -> None:
            try:
                async with duet.new_scope() as inner:
                    inner.spawn(inner_child)
                    await duet.completed_future(None)
                    raise ValueError("inner")
            except ValueError:
                pass
            try:
                await duet.AwaitableFuture()
            except BaseException as e:
                orphan_errors.append(type(e))
                raise

        async def releaser() -> None:
            await cleaning_up
            await duet.completed_future(None)
            release.set_result(None)

        async def main() -> None:
            scheduler = impl.current_scheduler()
            scheduler.spawn(orphan())
            scheduler.spawn(releaser())
            await cleaning_up
            raise Fail()

        assert [type(e) for e in run_with_hang_guard(main)] == [Fail]
        assert orphan_errors == [duet.ScopeExit]

    def test_outer_cancel_during_inner_cleanup_interrupts_subsequent_await(self) -> None:
        """An outer scope.cancel() during inner cleanup is deferred, not dropped."""
        inner_cleaning_up: duet.AwaitableFuture[None] = duet.AwaitableFuture()
        outer_cancelled: duet.AwaitableFuture[None] = duet.AwaitableFuture()

        async def canceller(outer: duet.Scope) -> None:
            await inner_cleaning_up
            outer.cancel()
            outer_cancelled.set_result(None)

        async def inner_child() -> None:
            try:
                await duet.AwaitableFuture()
            finally:
                inner_cleaning_up.set_result(None)
                await outer_cancelled

        async def main() -> None:
            async with duet.new_scope() as outer:
                outer.spawn(canceller, outer)
                try:
                    async with duet.new_scope() as inner:
                        inner.spawn(inner_child)
                        await duet.completed_future(None)
                        raise ValueError("inner")
                except ValueError:
                    pass
                await duet.AwaitableFuture()

        assert [type(e) for e in run_with_hang_guard(main)] == [duet.CancelledError]

    def test_cancel_while_exiting_with_active_task_still_cancels(self) -> None:
        """Cancelling a scope in __aexit__ while background tasks are still running cancels it."""
        task_errors: List[BaseException] = []

        async def main() -> None:
            child_started: duet.AwaitableFuture[None] = duet.AwaitableFuture()
            inner_ready: duet.AwaitableFuture[duet.Scope] = duet.AwaitableFuture()

            async def child() -> None:
                child_started.set_result(None)
                try:
                    await duet.AwaitableFuture()  # Never completes.
                except BaseException as e:
                    task_errors.append(e)
                    raise

            async def canceller() -> None:
                inner = await inner_ready
                await child_started
                # Let main_task exit inner's block and enter inner.__aexit__ (finish_tasks).
                await duet.completed_future(None)
                assert inner._exiting and not inner._exited and inner._tasks
                inner.cancel()

            async with duet.new_scope() as outer:
                outer.spawn(canceller)
                with pytest.raises(duet.CancelledError):
                    async with duet.new_scope() as inner:
                        inner_ready.set_result(inner)
                        inner.spawn(child)

        duet.run(main)
        assert [type(e) for e in task_errors] == [duet.ScopeExit]

    # Without asyncgen cleanup, closing the generator synchronously fails with an
    # unraisable "RuntimeError: async generator ignored GeneratorExit", which
    # pytest only reports as a warning by default.
    @pytest.mark.filterwarnings("error::pytest.PytestUnraisableExceptionWarning")
    def test_async_generator_with_scope_closed_when_caller_fails(self) -> None:
        """A generator with a scope can be closed after the caller fails mid-iteration."""

        async def generate() -> AsyncGenerator[int, None]:
            async def work(x: int) -> int:
                await duet.completed_future(None)
                return x * 2

            async with duet.new_scope() as scope:
                async for value in duet.pmap_aiter(scope, work, [1, 2, 3, 4]):
                    yield value

        async def main() -> None:
            async for _ in generate():
                raise Fail()

        with pytest.raises(Fail):
            duet.run(main)

    @pytest.mark.filterwarnings("error::pytest.PytestUnraisableExceptionWarning")
    @pytest.mark.parametrize("close", ["del", "aclose"])
    def test_async_generator_with_scope_closed_early(self, close: str) -> None:
        """Tasks of a scope in a closed generator must not interrupt the caller."""
        log: List[str] = []
        child_started: duet.AwaitableFuture[None] = duet.AwaitableFuture()

        async def child() -> None:
            child_started.set_result(None)
            try:
                await duet.AwaitableFuture()  # Never completes.
            except BaseException:
                log.append("child interrupted")
                raise

        async def generate() -> AsyncGenerator[int, None]:
            async with duet.new_scope() as scope:
                scope.spawn(child)
                await child_started
                yield 1
                yield 2

        async def main() -> None:
            gen = generate()
            async for _ in gen:
                break
            if close == "del":
                del gen
            else:
                await gen.aclose()
            assert impl.current_task().interruptible
            await duet.sleep(0.05)
            log.append("main done")

        duet.run(main)
        assert log == ["child interrupted", "main done"]

    @pytest.mark.filterwarnings("error::pytest.PytestUnraisableExceptionWarning")
    def test_async_generator_aclose_waits_for_spawned_tasks(self) -> None:
        """Explicit await gen.aclose() waits for spawned tasks to finish cleanup."""
        log: List[str] = []
        child_started: duet.AwaitableFuture[None] = duet.AwaitableFuture()

        async def child() -> None:
            child_started.set_result(None)
            try:
                await duet.AwaitableFuture()
            finally:
                await duet.sleep(0.02)
                log.append("child cleaned up")

        async def generate() -> AsyncGenerator[int, None]:
            try:
                async with duet.new_scope() as scope:
                    scope.spawn(child)
                    await child_started
                    yield 1
            finally:
                log.append("gen finally")

        async def main() -> None:
            gen = generate()
            async for _ in gen:
                break
            await gen.aclose()
            log.append("after aclose")

        duet.run(main)
        assert log == ["child cleaned up", "gen finally", "after aclose"]

    @pytest.mark.filterwarnings("error::pytest.PytestUnraisableExceptionWarning")
    def test_async_generator_gc_finalizer_waits_for_scope_before_outer_finally(self) -> None:
        """GC finalizer awaits spawned task cleanup before running outer finally blocks."""
        log: List[str] = []
        child_started: duet.AwaitableFuture[None] = duet.AwaitableFuture()

        async def child() -> None:
            child_started.set_result(None)
            try:
                await duet.AwaitableFuture()
            finally:
                await duet.sleep(0.02)
                log.append("child cleaned up")

        async def generate() -> AsyncGenerator[int, None]:
            try:
                async with duet.new_scope() as scope:
                    scope.spawn(child)
                    await child_started
                    yield 1
            finally:
                log.append("gen finally")

        async def main() -> None:
            gen = generate()
            async for _ in gen:
                break
            del gen

        duet.run(main)
        assert log == ["child cleaned up", "gen finally"]

    @pytest.mark.filterwarnings("error::pytest.PytestUnraisableExceptionWarning")
    def test_async_generator_saved_past_main_return_closed_by_duet_run(self) -> None:
        """Unclosed asyncgens still referenced after main() returns are closed by duet.run."""
        saved: List[Any] = []
        log: List[str] = []
        child_started: duet.AwaitableFuture[None] = duet.AwaitableFuture()

        async def child() -> None:
            child_started.set_result(None)
            try:
                await duet.AwaitableFuture()
            finally:
                log.append("child cleaned up")

        async def generate() -> AsyncGenerator[int, None]:
            async with duet.new_scope() as scope:
                scope.spawn(child)
                await child_started
                yield 1

        async def main() -> None:
            gen = generate()
            saved.append(gen)
            async for _ in gen:
                break

        assert not run_with_hang_guard(main)
        assert log == ["child cleaned up"]
        assert saved[0].ag_frame is None

    @pytest.mark.filterwarnings("error::pytest.PytestUnraisableExceptionWarning")
    @pytest.mark.parametrize("close", ["del", "aclose"])
    def test_async_generator_with_timeout_closed_non_lifo(self, close: str) -> None:
        """Closing a generator with a timeout scope must not pop an enclosing caller deadline."""

        async def generate() -> AsyncGenerator[int, None]:
            async with duet.new_scope(timeout=10.0):
                yield 1

        async def main() -> None:
            gen = generate()
            async for _ in gen:
                break
            with pytest.raises(TimeoutError):
                async with duet.timeout_scope(0.05):
                    if close == "del":
                        del gen
                    else:
                        await gen.aclose()
                    await duet.AwaitableFuture()

        assert not run_with_hang_guard(main)

    @pytest.mark.filterwarnings("error::pytest.PytestUnraisableExceptionWarning")
    def test_async_generator_with_timeout_closed_after_caller_fails(self) -> None:
        """Closing a timeout-scoped generator after main_task closes must not raise IndexError."""
        schedulers: List[impl.Scheduler] = []

        async def generate() -> AsyncGenerator[int, None]:
            async with duet.new_scope(timeout=10.0):
                yield 1

        async def main() -> None:
            schedulers.append(impl.current_scheduler())
            async for _ in generate():
                raise Fail()

        with pytest.raises(Fail):
            duet.run(main)
        assert schedulers[0]._valid_deadlines == 0

    @pytest.mark.filterwarnings("error::pytest.PytestUnraisableExceptionWarning")
    def test_nested_duet_run_preserves_outer_asyncgens(self) -> None:
        """A nested duet.run() closes only its own asyncgens and restores outer hooks."""
        outer_values: List[int] = []
        inner_closed = False

        async def inner_gen() -> AsyncGenerator[int, None]:
            nonlocal inner_closed
            try:
                async with duet.new_scope():
                    yield 10
                    yield 20
            finally:
                inner_closed = True

        async def outer_gen() -> AsyncGenerator[int, None]:
            async with duet.new_scope():
                yield 1
                yield 2

        async def inner_main() -> None:
            async for _ in inner_gen():
                break

        async def outer_main() -> None:
            async for value in outer_gen():
                outer_values.append(value)
                if value == 1:
                    duet.run(inner_main)

        prev_hooks = sys.get_asyncgen_hooks()
        duet.run(outer_main)
        assert outer_values == [1, 2]
        assert inner_closed
        assert sys.get_asyncgen_hooks() == prev_hooks

    @pytest.mark.filterwarnings("error::pytest.PytestUnraisableExceptionWarning")
    def test_async_generator_closed_from_different_task_waits_for_spawned_tasks(self) -> None:
        """Explicit aclose() from a different task awaits spawned tasks without touching caller."""
        log: List[str] = []
        child_started: duet.AwaitableFuture[None] = duet.AwaitableFuture()

        async def child() -> None:
            child_started.set_result(None)
            try:
                await duet.AwaitableFuture()
            finally:
                await duet.sleep(0.02)
                log.append("child cleaned up")

        async def generate() -> AsyncGenerator[int, None]:
            async with duet.new_scope() as scope:
                scope.spawn(child)
                await child_started
                yield 1

        async def closer(gen: AsyncGenerator[int, None]) -> None:
            await gen.aclose()
            log.append("closer done")

        async def main() -> None:
            gen = generate()
            async for _ in gen:
                break
            async with duet.new_scope() as scope:
                scope.spawn(closer, gen)
                assert impl.current_task().interruptible

        duet.run(main)
        assert log == ["child cleaned up", "closer done"]

    def test_pmap_aiter_keyboard_interrupt_in_generate_not_swallowed(self) -> None:
        """KeyboardInterrupt hitting pmap_aiter's generate task is not swallowed."""
        generate_tasks: List[impl.Task] = []
        iter_waiting: duet.AwaitableFuture[None] = duet.AwaitableFuture()

        async def items() -> AsyncGenerator[int, None]:
            generate_tasks.append(impl.current_task())
            yield 0
            iter_waiting.set_result(None)
            await duet.AwaitableFuture()
            yield 1

        async def work(x: int) -> int:
            return x

        async def main() -> None:
            async with duet.new_scope() as scope:
                aiter_obj = duet.pmap_aiter(scope, work, items())
                async for _ in aiter_obj:
                    break
                del aiter_obj  # Collector is abandoned; nobody reads it.
                await iter_waiting
                generate_tasks[0].interrupt(KeyboardInterrupt())
                await duet.AwaitableFuture()

        assert [type(e) for e in run_with_hang_guard(main)] == [KeyboardInterrupt]


@pytest.mark.skipif(
    sys.version_info >= (3, 8), reason="inapplicable for python 3.8+ (can be removed)"
)
@duet.sync
async def test_multiple_calls_to_future_set_result():
    """This checks a scenario that caused deadlocks in earlier versions."""

    async def set_results(*fs):
        for f in fs:
            await duet.completed_future(None)
            f.set_result(None)

    async with duet.new_scope() as scope:
        f0 = duet.AwaitableFuture()
        f1 = duet.AwaitableFuture()

        scope.spawn(set_results, f0)
        await f0

        # Calling f0.set_result again should not mark this main task as ready.
        # If it does, then the duet scheduler will try to advance the task and
        # will block on getting the result of f1. This prevents the background
        # `set_results` task from advancing and actually calling f1.set_result,
        # so we would deadlock.

        scope.spawn(set_results, f0, f1)
        await f1


class TestSync:
    def test_sync_on_overridden_method(self):
        class Foo:
            async def foo_async(self, a: int) -> int:
                return a * 2

            foo = duet.sync(foo_async)

        class Bar(Foo):
            async def foo_async(self, a: int) -> int:
                return a * 3

        assert Foo().foo(5) == 10
        assert Bar().foo(5) == 15

    def test_sync_on_abstract_method(self):
        class Foo(abc.ABC):
            @abc.abstractmethod
            async def foo_async(self, a: int) -> int:
                pass

            foo = duet.sync(foo_async)

        class Bar(Foo):
            async def foo_async(self, a: int) -> int:
                return a * 3

        with pytest.raises(TypeError, match="Can't instantiate abstract class Foo.*foo_async"):
            _ = Foo()
        assert Bar().foo(5) == 15

    def test_sync_on_classmethod(self):
        with pytest.raises(TypeError, match="duet.sync cannot be applied to classmethod"):

            class _Foo:
                @classmethod
                async def foo_async(cls, a: int) -> int:
                    return a * 2

                foo = duet.sync(foo_async)


_A: contextvars.ContextVar[str] = contextvars.ContextVar("A")
_B: contextvars.ContextVar[str] = contextvars.ContextVar("B")
_C: contextvars.ContextVar[str] = contextvars.ContextVar("C")


class TestContextVars:
    def test_context_vars_inherited_by_main_coroutine(self):
        async def func():
            await duet.completed_future(None)
            return _A.get()

        _A.set("1")
        assert duet.run(func) == "1"
        _A.set("2")
        assert duet.run(func) == "2"

    def test_context_vars_inherited_by_spawned_coroutine(self):
        async def subfunc(results, i):
            _C.set(f"local{i}")
            await duet.sleep(0.3 - 0.1 * i)
            results[i] = {"A": _A.get(), "B": _B.get(), "C": _C.get()}

        async def func():
            results = {}
            async with duet.new_scope() as scope:
                for i in range(3):
                    _B.set(f"inner{i}")
                    scope.spawn(subfunc, results, i)
            return results

        _A.set("outer")
        results = duet.run(func)
        assert results == {
            0: {"A": "outer", "B": "inner0", "C": "local0"},
            1: {"A": "outer", "B": "inner1", "C": "local1"},
            2: {"A": "outer", "B": "inner2", "C": "local2"},
        }


class _Payload:
    """Stand-in for a large result."""


async def _make_payload(value: int) -> tuple[_Payload, int]:
    await duet.completed_future(None)
    return _Payload(), value


async def _payload_from_last_awaited_future() -> _Payload:
    """Returns a payload that is also held by the future awaited last."""
    return await duet.completed_future(_Payload())


@pytest.fixture(name="gc_disabled")
def gc_disabled_fixture() -> Iterator[None]:
    """Disables the cyclic garbage collector, so only reference counting frees objects."""
    gc.collect()
    gc.disable()
    try:
        yield
    finally:
        gc.enable()


@pytest.mark.usefixtures("gc_disabled")
def test_run_does_not_keep_result_alive() -> None:
    """The result is freed by reference counting once the caller drops it."""
    payload, _ = duet.run(_make_payload, 0)
    payload_ref = weakref.ref(payload)
    del payload
    assert payload_ref() is None


@pytest.mark.usefixtures("gc_disabled")
def test_run_does_not_keep_result_of_last_awaited_future_alive() -> None:
    payload = duet.run(_payload_from_last_awaited_future)
    payload_ref = weakref.ref(payload)
    del payload
    assert payload_ref() is None
