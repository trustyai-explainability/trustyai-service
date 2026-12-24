"""Prometheus metrics for the local explainer read path.

These exist so operators can see degraded mode: how many rows a read path
had to examine and how long loading took. ``rows_scanned == 0`` means the
index answered; anything proportional to the dataset means a scan happened.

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


def record_storage_seconds(seconds: float) -> None:
    """Record the storage phase duration for one explanation."""
    STORAGE_SECONDS.observe(max(seconds, 0.0))


def record_index_fallback(reason: str) -> None:
    """Record one read that fell back to scanning."""
    INDEX_FALLBACK.labels(reason=reason).inc()


# Materialize the labeled series at import so /metrics exposes them even before
# the first event; an absent series would silence rate()-based alerts.
INDEX_FALLBACK.labels(reason="unsupported")
INDEX_FALLBACK.labels(reason="unusable")
