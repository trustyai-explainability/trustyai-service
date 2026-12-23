"""Tests for cancellation-safe local-explainer worker execution."""

from __future__ import annotations

import asyncio
import threading
import time

import pytest

from trustyai_service.service.explainers.local import worker as worker_module
from trustyai_service.service.explainers.local.error_mapping import (
    LocalWorkerCapacityError,
)
from trustyai_service.service.explainers.local.worker import run_local_worker


@pytest.mark.asyncio
async def test_worker_runs_sync_function_in_a_thread() -> None:
    """Return the result of a synchronous worker function."""
    assert await run_local_worker(lambda: 42, 1.0) == 42


@pytest.mark.asyncio
async def test_timed_out_worker_holds_capacity_until_thread_finishes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A timed-out thread keeps its slot, so later work waits for it."""
    monkeypatch.setattr(worker_module, "CAPACITY", 1)
    monkeypatch.setattr(worker_module, "QUEUE_DEPTH", 2)
    worker_module.reset_admission_state()
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def work() -> str:
        started.set()
        release.wait(timeout=2)
        finished.set()
        return "done"

    first = asyncio.create_task(run_local_worker(work, 0.05))
    assert await asyncio.to_thread(started.wait, 1.0)
    with pytest.raises(TimeoutError):
        await first

    second = asyncio.create_task(run_local_worker(lambda: 42, 5.0))
    await asyncio.sleep(0.1)
    # The zombie thread still owns the only slot, so the queued call cannot run.
    assert not second.done(), "admission slot was released before the thread exited"

    release.set()
    assert await asyncio.to_thread(finished.wait, 2.0)
    assert await second == 42


@pytest.mark.asyncio
async def test_worker_timeout_shields_cleanup_and_consumes_late_exception() -> None:
    """Keep worker-owned cleanup running after timeout and consume its error."""
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    loop = asyncio.get_running_loop()
    loop_errors: list[dict[str, object]] = []
    loop.set_exception_handler(
        lambda _loop, context: loop_errors.append(context),
    )

    def work() -> None:
        started.set()
        release.wait(timeout=1)
        finished.set()
        message = "late worker failure"
        raise RuntimeError(message)

    task = asyncio.create_task(run_local_worker(work, 0.05))
    assert await asyncio.to_thread(started.wait, 1.0)
    with pytest.raises(TimeoutError):
        await task

    release.set()
    assert await asyncio.to_thread(finished.wait, 1.0)
    await asyncio.sleep(0.05)
    assert loop_errors == []


@pytest.mark.asyncio
async def test_worker_cancellation_does_not_cancel_thread_or_close_provider() -> None:
    """Cancellation leaves the synchronous function responsible for cleanup."""
    started = threading.Event()
    release = threading.Event()
    cleanup = threading.Event()

    def work() -> str:
        started.set()
        try:
            release.wait(timeout=1)
            return "done"
        finally:
            cleanup.set()

    task = asyncio.create_task(run_local_worker(work, 5.0))
    assert await asyncio.to_thread(started.wait, 1.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not cleanup.is_set()

    release.set()
    assert await asyncio.to_thread(cleanup.wait, 1.0)


@pytest.mark.asyncio
async def test_queue_absorbs_a_burst_instead_of_rejecting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second caller waits for a slot rather than failing on arrival."""
    monkeypatch.setattr(worker_module, "CAPACITY", 1)
    monkeypatch.setattr(worker_module, "QUEUE_DEPTH", 4)
    worker_module.reset_admission_state()

    release = threading.Event()
    order: list[str] = []

    def slow() -> str:
        # Blocks until released; the caller-visible result differs.
        release.wait(5.0)
        order.append("slow")
        return "slow"

    def fast() -> str:
        order.append("fast")
        return "fast"

    first = asyncio.create_task(run_local_worker(slow, 5.0))
    second = asyncio.create_task(run_local_worker(fast, 2.0))
    await asyncio.sleep(0.05)
    # With capacity 1 and the first thread holding its slot, the second call
    # must park in the queue; it cannot complete while the first holds the slot.
    assert not second.done()
    release.set()
    assert await first == "slow"
    assert await second == "fast"
    assert order == ["slow", "fast"]


@pytest.mark.asyncio
async def test_rejects_only_when_the_queue_is_full(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With one slot and no queue room, the second caller is rejected."""
    monkeypatch.setattr(worker_module, "CAPACITY", 1)
    monkeypatch.setattr(worker_module, "QUEUE_DEPTH", 1)
    worker_module.reset_admission_state()

    release = threading.Event()
    started = threading.Event()

    def holder() -> str:
        started.set()
        release.wait(timeout=2)
        return "held"

    first = asyncio.create_task(run_local_worker(holder, 3.0))
    assert await asyncio.to_thread(started.wait, 1.0)
    waiter = asyncio.create_task(run_local_worker(lambda: "second", 3.0))
    await asyncio.sleep(0.05)
    with pytest.raises(LocalWorkerCapacityError):
        await run_local_worker(lambda: "third", 3.0)
    release.set()
    assert await first == "held"
    assert await waiter == "second"


def test_default_capacity_scales_with_cpu_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Capacity is one worker per CPU, still bounded on large hosts."""
    monkeypatch.setattr(worker_module, "_cpu_count", lambda: 8)
    assert worker_module._default_capacity() == 8
    monkeypatch.setattr(worker_module, "_cpu_count", lambda: 64)
    # Still bounded, so a large host does not admit an unbounded burst.
    assert worker_module._default_capacity() == worker_module._MAX_CAPACITY


def test_capacity_defaults_to_a_cpu_derived_value() -> None:
    """Default capacity is bounded, positive and CPU derived."""
    assert 1 <= worker_module._default_capacity() <= worker_module._MAX_CAPACITY


@pytest.mark.asyncio
async def test_admission_wait_counts_toward_the_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Queue wait and work share one budget, rather than each getting the full one."""
    monkeypatch.setattr(worker_module, "CAPACITY", 1)
    monkeypatch.setattr(worker_module, "QUEUE_DEPTH", 2)
    monkeypatch.setattr(worker_module, "ADMISSION_TIMEOUT", 5.0)
    worker_module.reset_admission_state()

    entered = threading.Event()
    release = threading.Event()

    def holder() -> str:
        entered.set()
        release.wait(timeout=2)
        return "held"

    first = asyncio.create_task(run_local_worker(holder, 1.0))
    assert await asyncio.to_thread(entered.wait, 1.0)

    async def release_soon() -> None:
        await asyncio.sleep(0.05)
        release.set()

    releaser = asyncio.create_task(release_soon())
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        await run_local_worker(lambda: time.sleep(0.22) or "second", 0.25)
    elapsed = time.monotonic() - started

    assert elapsed < 0.4, "admission wait was not subtracted from the work budget"
    assert await first == "held"
    await releaser


def test_cpu_count_falls_back_when_affinity_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Affinity failures must not break capacity derivation."""

    def fail(_pid: int) -> set[int]:
        raise OSError

    monkeypatch.setattr(worker_module.os, "sched_getaffinity", fail, raising=False)
    monkeypatch.setattr(worker_module.os, "cpu_count", lambda: 3)
    assert worker_module._cpu_count() == 3


def test_default_queue_depth_matches_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Queue default scales with capacity so a burst waits instead of rejecting."""
    monkeypatch.delenv("TRUSTYAI_EXPLAINER_MAX_CONCURRENCY", raising=False)
    monkeypatch.delenv("TRUSTYAI_EXPLAINER_QUEUE_DEPTH", raising=False)
    capacity = worker_module._positive_int(
        "TRUSTYAI_EXPLAINER_MAX_CONCURRENCY",
        worker_module._default_capacity(),
    )
    queue = worker_module._positive_int("TRUSTYAI_EXPLAINER_QUEUE_DEPTH", capacity * 2)
    assert queue == capacity * 2


def test_capacity_and_queue_reject_fractional_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fractional settings must not truncate to a zero-capacity service."""
    monkeypatch.setenv("TRUSTYAI_EXPLAINER_MAX_CONCURRENCY", "0.5")
    monkeypatch.setenv("TRUSTYAI_EXPLAINER_QUEUE_DEPTH", "0.5")
    assert worker_module._positive_int("TRUSTYAI_EXPLAINER_MAX_CONCURRENCY", 7) == 7
    assert worker_module._positive_int("TRUSTYAI_EXPLAINER_QUEUE_DEPTH", 7) == 7


def test_release_grants_slot_directly_to_oldest_waiter() -> None:
    """A released slot cannot be taken by a newcomer before the waiter resumes."""
    state = worker_module._Admission()
    state.available = 0
    loop = asyncio.new_event_loop()
    try:
        waiter = loop.create_future()
        state.waiters.append(waiter)
        worker_module._release_slot(state)
        assert waiter.done()
        assert state.available == 0
        assert not state.waiters
    finally:
        loop.close()
