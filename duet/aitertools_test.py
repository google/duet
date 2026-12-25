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

import threading

import pytest

import duet
from duet import futuretools


@pytest.mark.parametrize("operation", ["add", "done", "error"])
@duet.sync
async def test_collector_producer_during_waiter_creation(
    monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    """Force the producer to finish before the consumer publishes its waiter."""
    collector: duet.AsyncCollector[int] = duet.AsyncCollector()
    original_future = futuretools.AwaitableFuture
    error = ValueError("producer failed")
    produced = threading.Event()

    def produce() -> None:
        if operation == "add":
            collector.add(42)
        elif operation == "done":
            collector.done()
        else:
            collector.error(error)
        produced.set()

    def create_waiter() -> futuretools.AwaitableFuture[None]:
        monkeypatch.setattr(futuretools, "AwaitableFuture", original_future)
        producer = threading.Thread(target=produce, daemon=True)
        producer.start()
        producer.join(timeout=5)
        assert produced.is_set()
        return original_future()

    async with duet.timeout_scope(2):
        monkeypatch.setattr(futuretools, "AwaitableFuture", create_waiter)
        if operation == "add":
            assert await collector.__anext__() == 42
        elif operation == "done":
            with pytest.raises(StopAsyncIteration):
                await collector.__anext__()
        else:
            with pytest.raises(ValueError, match="producer failed") as raised:
                await collector.__anext__()
            assert raised.value is error


@pytest.mark.parametrize("operation", ["done", "error"])
@duet.sync
async def test_collector_drains_buffer_before_terminal_signal(operation: str) -> None:
    collector: duet.AsyncCollector[int] = duet.AsyncCollector()
    error = ValueError("producer failed")
    collector.add(1)
    collector.add(2)
    if operation == "done":
        collector.done()
    else:
        collector.error(error)

    assert await collector.__anext__() == 1
    assert await collector.__anext__() == 2
    if operation == "done":
        with pytest.raises(StopAsyncIteration):
            await collector.__anext__()
    else:
        with pytest.raises(ValueError, match="producer failed") as raised:
            await collector.__anext__()
        assert raised.value is error
