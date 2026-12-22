"""Bounded observability fields for local-explainer request logs."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from numbers import Real


@dataclass
class LocalExplanationObservability:
    """Provider counters and metadata source for structured log records.

    The endpoint and a detached worker may capture concurrently after a
    timeout, so writes and snapshots are serialized.
    """

    provider_latency: float | None = None
    inference_batch_count: int | None = None
    metadata_source: str | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def capture(self, value: object) -> None:
        """Capture numeric provider counters without retaining exception details."""
        provider = getattr(value, "provider", None)
        source = provider if provider is not None else value
        metadata_source = getattr(value, "metadata_source", None)
        if not isinstance(metadata_source, str):
            metadata_source = getattr(source, "metadata_source", None)
        latency = getattr(source, "provider_latency", None)
        batch_count = getattr(source, "inference_batch_count", None)

        captured_source = metadata_source if isinstance(metadata_source, str) else None
        captured_latency = (
            float(latency)
            if isinstance(latency, Real)
            and not isinstance(latency, bool)
            and math.isfinite(float(latency))
            else None
        )
        captured_batch = (
            batch_count
            if isinstance(batch_count, int) and not isinstance(batch_count, bool)
            else None
        )
        with self._lock:
            if captured_source is not None:
                self.metadata_source = captured_source
            if captured_latency is not None:
                self.provider_latency = captured_latency
            if captured_batch is not None:
                self.inference_batch_count = captured_batch

    def snapshot(self) -> tuple[float | None, int | None, str | None]:
        """Return a consistent ``(latency, batch_count, source)`` snapshot."""
        with self._lock:
            return (
                self.provider_latency,
                self.inference_batch_count,
                self.metadata_source,
            )
