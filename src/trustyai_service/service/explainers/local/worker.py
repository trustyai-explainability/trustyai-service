"""Run blocking local-explainer work with bounded admission instead of a hard cap.

Benchmarks of the old design showed two problems with the previous fixed
four-slot semaphore: throughput did not improve with concurrency (1.0x at four
workers) and every request beyond the fourth was rejected with ``503`` on
arrival. This module replaces it with:

* capacity derived from the host CPU by default (``min(32, cpu)`` via
  ``os.sched_getaffinity``; cgroup CPU quota is not consulted), overridable
  with ``TRUSTYAI_EXPLAINER_MAX_CONCURRENCY``. One worker per CPU because the
  workload is GIL-bound: four concurrent explanations measured 1.07x serial
  throughput, so slots beyond the CPU count only queue work the interpreter
  cannot run;
* a bounded wait queue (``TRUSTYAI_EXPLAINER_QUEUE_DEPTH``, default twice the
  capacity) so a burst is absorbed rather than rejected;
* a separate admission wait (``TRUSTYAI_EXPLAINER_ADMISSION_TIMEOUT``, default
  5 seconds) so a queued request cannot consume its whole execution budget while
  waiting;
* rejection only when the wait queue is full, admission times out, or the
  request budget elapsed before a slot was granted, still as
  ``LocalWorkerCapacityError`` so the documented error contract does not
  change. At the exact capacity boundary with a wake pending, a caller may
  still be rejected; clients should treat 503 as retryable.

Cancelling or timing out the caller does not cancel the underlying thread: the
shield lets it finish its provider cleanup, and the admission slot is held until
that thread really exits.

Admission state is per event loop. A module-level asyncio primitive would bind to
the first loop that touched it, which breaks test suites that create a loop per
test and would silently serialise a second loop in production embedding.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, cast
from weakref import WeakKeyDictionary

from .error_mapping import LocalWorkerCapacityError

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from asyncio import AbstractEventLoop
    from collections.abc import Callable

_MAX_CAPACITY = 32
# One worker per CPU, not four. The workload is GIL-bound: measured throughput at
# four concurrent explanations was 1.07x serial, and a 32-wide burst on a 16-CPU
# node degraded p50 to ~1s while still shedding 31% of requests. Capacity above the
# CPU count only buys queueing that the interpreter cannot run.
_CAPACITY_PER_CPU = 1


def _cpu_count() -> int:
    """Return the host CPUs visible to this process via affinity.

    This does not account for cgroup CPU quota; on a large host with a small
    container limit, capacity stays at the host-derived default (32 max) and
    should be overridden with ``TRUSTYAI_EXPLAINER_MAX_CONCURRENCY``.
    """
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def _default_capacity() -> int:
    """Derive admission capacity from the CPUs available to this process."""
    return max(1, min(_MAX_CAPACITY, _CAPACITY_PER_CPU * _cpu_count()))


def _positive_number(name: str, default: float, cast: Callable[[str], float]) -> float:
    """Read a positive finite number, falling back on malformed values."""
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = cast(raw)
    except ValueError:
        logger.warning("Ignoring non-numeric %s=%r; using %s", name, raw, default)
        return default
    if not math.isfinite(value) or value <= 0:
        logger.warning("Ignoring non-positive %s=%r; using %s", name, raw, default)
        return default
    return value


CAPACITY = int(
    _positive_number(
        "TRUSTYAI_EXPLAINER_MAX_CONCURRENCY", float(_default_capacity()), float
    )
)
# Twice the capacity: a burst of this size waits for a slot instead of being
# rejected, while a genuinely overwhelmed service still fails fast at the edge of
# the queue and after ADMISSION_TIMEOUT.
QUEUE_DEPTH = int(
    _positive_number("TRUSTYAI_EXPLAINER_QUEUE_DEPTH", float(CAPACITY * 2), float)
)
ADMISSION_TIMEOUT = _positive_number("TRUSTYAI_EXPLAINER_ADMISSION_TIMEOUT", 5.0, float)


class _Admission:
    """Per-loop admission state: FIFO slots plus the number of waiting callers."""

    __slots__ = ("slots", "waiting")

    def __init__(self) -> None:
        self.slots: asyncio.Queue[None] = asyncio.Queue()
        for _ in range(CAPACITY):
            self.slots.put_nowait(None)
        self.waiting = 0


_STATES: WeakKeyDictionary[AbstractEventLoop, _Admission] = WeakKeyDictionary()


def reset_admission_state() -> None:
    """Forget per-loop admission state; used by tests after changing capacity."""
    _STATES.clear()


def _admission() -> _Admission:
    """Return admission state for the running loop, creating it on first use."""
    loop = asyncio.get_running_loop()
    state = _STATES.get(loop)
    if state is None:
        state = _Admission()
        _STATES[loop] = state
    return state


def _hold_slot_until_thread_exits[T](task: asyncio.Task[T], state: _Admission) -> None:
    """Hold the admission slot until the underlying thread exits.

    Bridge creation can fail, leaving no observer to hold the slot or consume
    the thread's exception. Return the slot only when the thread finishes, and
    log the exception it raised, so a failing worker is neither invisible nor
    able to consume capacity early.
    """

    def _finish(done: asyncio.Task[T]) -> None:
        state.slots.put_nowait(None)
        try:
            error = done.exception()
        except asyncio.CancelledError:
            return
        if error is not None:
            logger.warning(
                "local explainer worker raised after bridge creation failed: %s",
                type(error).__name__,
            )

    task.add_done_callback(_finish)


async def run_local_worker[T](function: Callable[[], T], duration: float) -> T:
    """Run a synchronous explanation in a thread under bounded admission.

    Args:
        function: blocking work to run off the event loop.
        duration: budget in seconds; time spent waiting for admission counts.

    Returns:
        T: whatever ``function`` returns.

    Raises:
        LocalWorkerCapacityError: the wait queue is full, admission timed out,
            or the request budget elapsed before a slot was granted.
        TimeoutError: the work outlived its budget after being admitted.

    """
    started = time.monotonic()
    state = _admission()
    if state.waiting or state.slots.empty():
        if state.waiting >= QUEUE_DEPTH:
            msg = "Local explainer capacity is exhausted"
            raise LocalWorkerCapacityError(msg)
        state.waiting += 1
        admission_wait = min(max(duration, 0.0), ADMISSION_TIMEOUT)
        try:
            await asyncio.wait_for(state.slots.get(), admission_wait)
        except TimeoutError as exc:
            msg = "Local explainer capacity is exhausted"
            raise LocalWorkerCapacityError(msg) from exc
        finally:
            state.waiting -= 1
    else:
        # Queue.get on a non-empty queue completes without yielding, so the slot
        # cannot be stolen between the empty check and the get.
        await state.slots.get()

    remaining = duration - (time.monotonic() - started)
    if remaining <= 0:
        state.slots.put_nowait(None)
        msg = "Local explainer capacity is exhausted"
        raise LocalWorkerCapacityError(msg)

    task: asyncio.Task[T] | None = None
    try:
        task = asyncio.create_task(asyncio.to_thread(function))

        async def bridge() -> tuple[bool, T | BaseException]:
            """Observe the worker result while converting late errors to data."""
            try:
                return True, await task
            except BaseException as error:  # noqa: BLE001
                return False, error
            finally:
                state.slots.put_nowait(None)

        bridge_task = asyncio.create_task(bridge())
    except BaseException:
        if task is not None:
            _hold_slot_until_thread_exits(task, state)
        else:
            state.slots.put_nowait(None)
        raise
    succeeded, result = await asyncio.wait_for(asyncio.shield(bridge_task), remaining)
    if succeeded:
        return cast("T", result)
    raise cast("BaseException", result)
