"""Prometheus metrics for the local explainer read path.

These exist so the performance gate can assert properties it cannot see from
outside the process: how many metadata rows an explanation examined, whether the
index and the scan agreed, and how long loading took.

Deliberately no model-name labels: the number of models is unbounded and a
per-model label would multiply series without a question that needs it.
"""

from __future__ import annotations

from prometheus_client import Counter, Histogram

# Metadata rows examined to resolve one prediction id. Zero means the index was
# used; anything proportional to the dataset means a scan happened.
ROWS_SCANNED = Histogram(
    "trustyai_explanation_rows_scanned",
    "Stored metadata rows examined to resolve one prediction id.",
    buckets=(0.0, 1.0, 10.0, 100.0, 1_000.0, 10_000.0, 100_000.0, 1_000_000.0),
)

# Wall time spent loading the instance and background for one explanation.
STORAGE_SECONDS = Histogram(
    "trustyai_explanation_storage_seconds",
    "Time spent loading explanation data from storage.",
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.5, 1.0, 5.0),
)

# Shadow mode disagreements between the indexed and scanned views of a request.
INDEX_MISMATCH = Counter(
    "trustyai_explanation_index_mismatch_total",
    "Requests where the explainer index disagreed with the scanning read path.",
)

# Rebuilds triggered when a read finds the index stale or corrupt. A slow-burn
# rebuild regime is otherwise invisible: every read succeeds via the index, so
# nothing looks wrong until a rebuild itself starts failing.
INDEX_REBUILD = Counter(
    "trustyai_explanation_index_rebuild_total",
    "Index rebuilds triggered by a stale or corrupt read path.",
)


# Requests that fell back to scanning, by reason. Without this a broken index
# degrades silently to the O(rows) path that the index exists to remove.
INDEX_FALLBACK = Counter(
    "trustyai_explanation_index_fallback_total",
    "Explanation reads that fell back to scanning, by reason.",
    ("reason",),
)


def record_scan(rows: int) -> None:
    """Record that a scanning read examined ``rows`` metadata rows."""
    ROWS_SCANNED.observe(float(rows))


def record_index_hit() -> None:
    """Record that a read resolved the row from the index without scanning."""
    ROWS_SCANNED.observe(0.0)


def record_storage_seconds(seconds: float) -> None:
    """Record the storage phase duration for one explanation."""
    STORAGE_SECONDS.observe(max(seconds, 0.0))


def record_index_fallback(reason: str) -> None:
    """Record one read that fell back to scanning."""
    INDEX_FALLBACK.labels(reason=reason).inc()


def record_index_mismatch() -> None:
    """Record one disagreement between the index and the scan."""
    INDEX_MISMATCH.inc()


def record_index_rebuild() -> None:
    """Record one index rebuild triggered by a stale or corrupt read."""
    INDEX_REBUILD.inc()


# Materialize the labeled series at import so /metrics exposes them even before
# the first event; an absent series would silence rate()-based alerts.
INDEX_FALLBACK.labels(reason="unsupported")
INDEX_FALLBACK.labels(reason="unusable")
