"""Tests for the HDF5 explainer index and the index-backed storage reads."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from trustyai_service.service.constants import (
    INPUT_SUFFIX,
    METADATA_SUFFIX,
    SYNTHETIC_TAG,
)
from trustyai_service.service.data.storage import pvc_index
from trustyai_service.service.data.storage.pvc import PVCStorage

if TYPE_CHECKING:
    from pathlib import Path

MODEL = "indexed-model"
FEATURES = ["feature-0", "feature-1"]
METADATA_COLUMNS = ["id", "timestamp", "is_synthetic", "tags"]


def _storage(tmp_path: Path) -> PVCStorage:
    return PVCStorage(data_directory=str(tmp_path), data_file="index-test.hdf5")


async def _write_model(
    storage: PVCStorage,
    *,
    organic: int = 3,
    synthetic: int = 1,
) -> list[str]:
    """Write input + metadata rows and return the prediction ids in row order."""
    total = organic + synthetic
    inputs = np.arange(total * len(FEATURES), dtype=np.float64).reshape(
        total, len(FEATURES)
    )
    await storage.write_data(f"{MODEL}{INPUT_SUFFIX}", inputs, FEATURES)

    ids = [f"id-{position:03d}" for position in range(total)]
    metadata = [
        [
            prediction_id,
            f"2026-01-01T00:00:{position:02d}",
            False,
            SYNTHETIC_TAG if position >= organic else "",
        ]
        for position, prediction_id in enumerate(ids)
    ]
    await storage.write_data(f"{MODEL}{METADATA_SUFFIX}", metadata, METADATA_COLUMNS)
    return ids


@pytest.mark.asyncio
async def test_lookup_resolves_every_written_row(tmp_path: Path) -> None:
    """Every stored prediction id resolves to its own row."""
    storage = _storage(tmp_path)
    ids = await _write_model(storage)
    await storage.rebuild_explainer_index(MODEL)

    for expected_row, prediction_id in enumerate(ids):
        assert await storage.lookup_row(MODEL, prediction_id) == expected_row
    assert await storage.lookup_row(MODEL, "missing-id") is None


@pytest.mark.asyncio
async def test_read_rows_preserves_requested_order(tmp_path: Path) -> None:
    """Gathered rows come back in the order asked for, not row order."""
    storage = _storage(tmp_path)
    await _write_model(storage)
    await storage.rebuild_explainer_index(MODEL)

    rows = await storage.read_rows(f"{MODEL}{INPUT_SUFFIX}", [3, 0, 2])
    assert rows.shape == (3, len(FEATURES))
    assert rows[0][0] == 6.0
    assert rows[1][0] == 0.0
    assert rows[2][0] == 4.0


@pytest.mark.asyncio
async def test_organic_tail_excludes_synthetic_and_target(tmp_path: Path) -> None:
    """Background selection returns organic rows only, newest window, ascending."""
    storage = _storage(tmp_path)
    await _write_model(storage, organic=3, synthetic=1)
    await storage.rebuild_explainer_index(MODEL)

    # Row 3 is synthetic, so it must never appear in the background.
    tail = await storage.organic_tail(MODEL, exclude_row=2, count=5)
    assert tail == [0, 1]


@pytest.mark.asyncio
async def test_index_is_rebuilt_when_it_disagrees_with_data(tmp_path: Path) -> None:
    """A missing or lagging index self-heals instead of returning a wrong row."""
    storage = _storage(tmp_path)
    ids = await _write_model(storage)

    # No rebuild: first lookup must trigger one.
    assert await storage.lookup_row(MODEL, ids[2]) == 2

    # Append rows without touching the index, simulating a crash mid-ingest.
    await storage.write_data(
        f"{MODEL}{INPUT_SUFFIX}", np.zeros((1, len(FEATURES))), FEATURES
    )
    await storage.write_data(
        f"{MODEL}{METADATA_SUFFIX}",
        [["late-id", "2026-01-01T00:01:00", False, ""]],
        METADATA_COLUMNS,
    )
    assert await storage.lookup_row(MODEL, "late-id") == 4


@pytest.mark.asyncio
async def test_data_version_changes_after_rebuild(tmp_path: Path) -> None:
    """The version is observable so a read path can key a cache on it."""
    storage = _storage(tmp_path)
    await _write_model(storage)
    first = await storage.data_version(MODEL)
    await storage.rebuild_explainer_index(MODEL)
    second = await storage.data_version(MODEL)
    assert second > first
    await storage.rebuild_explainer_index(MODEL)
    assert await storage.data_version(MODEL) > second


@pytest.mark.asyncio
async def test_batch_write_maintains_index_without_rebuild(tmp_path: Path) -> None:
    """Writing through write_data_batch indexes the batch, no backfill needed."""
    storage = _storage(tmp_path)
    rows = np.arange(4 * len(FEATURES), dtype=np.float64).reshape(4, len(FEATURES))
    metadata = [
        ["batch-id-0", "2026-01-01T00:00:00", 0.0, []],
        ["batch-id-1", "2026-01-01T00:00:01", 1.0, [SYNTHETIC_TAG]],
        ["batch-id-2", "2026-01-01T00:00:02", 2.0, []],
        ["batch-id-3", "2026-01-01T00:00:03", 3.0, []],
    ]
    await storage.write_data_batch(
        [
            (f"{MODEL}{INPUT_SUFFIX}", rows, FEATURES),
            (
                f"{MODEL}{METADATA_SUFFIX}",
                np.array(metadata, dtype=object),
                METADATA_COLUMNS,
            ),
        ]
    )

    assert await storage.lookup_row(MODEL, "batch-id-3") == 3
    assert await storage.lookup_row(MODEL, "batch-id-0") == 0
    # Row 1 is tagged synthetic, so the background is rows 0 and 2, ascending.
    assert await storage.organic_tail(MODEL, exclude_row=None, count=5) == [0, 2, 3]


@pytest.mark.asyncio
async def test_second_batch_appends_to_the_index(tmp_path: Path) -> None:
    """A later batch extends the index instead of replacing it."""
    storage = _storage(tmp_path)
    first = np.zeros((2, len(FEATURES)))
    await storage.write_data_batch(
        [
            (f"{MODEL}{INPUT_SUFFIX}", first, FEATURES),
            (
                f"{MODEL}{METADATA_SUFFIX}",
                np.array([["a-0", "t", 0.0, []], ["a-1", "t", 1.0, []]], dtype=object),
                METADATA_COLUMNS,
            ),
        ]
    )
    second = np.ones((2, len(FEATURES)))
    await storage.write_data_batch(
        [
            (f"{MODEL}{INPUT_SUFFIX}", second, FEATURES),
            (
                f"{MODEL}{METADATA_SUFFIX}",
                np.array([["b-0", "t", 2.0, []], ["b-1", "t", 3.0, []]], dtype=object),
                METADATA_COLUMNS,
            ),
        ]
    )

    assert await storage.lookup_row(MODEL, "a-1") == 1
    assert await storage.lookup_row(MODEL, "b-0") == 2
    assert await storage.lookup_row(MODEL, "b-1") == 3


@pytest.mark.asyncio
async def test_backfill_indexes_every_stored_model(tmp_path: Path) -> None:
    """The backfill warms each model's index and is idempotent."""
    storage = _storage(tmp_path)
    for model in ("model-a", "model-b"):
        await storage.write_data_batch(
            [
                (f"{model}{INPUT_SUFFIX}", np.zeros((2, len(FEATURES))), FEATURES),
                (
                    f"{model}{METADATA_SUFFIX}",
                    np.array(
                        [[f"{model}-0", "t", 0.0, []], [f"{model}-1", "t", 1.0, []]],
                        dtype=object,
                    ),
                    METADATA_COLUMNS,
                ),
            ]
        )

    from trustyai_service.service.data.storage.backfill import backfill  # noqa: PLC0415

    first = await backfill(storage)
    second = await backfill(storage)
    assert first == second == {"model-a": 2, "model-b": 2}
    assert await storage.lookup_row("model-b", "model-b-1") == 1


@pytest.mark.asyncio
async def test_organic_tail_reads_only_the_newest_window(tmp_path: Path) -> None:
    """Tail selection stays correct when the excluded target is the newest row."""
    storage = _storage(tmp_path)
    rows = 200
    await storage.write_data_batch(
        [
            (f"{MODEL}{INPUT_SUFFIX}", np.zeros((rows, len(FEATURES))), FEATURES),
            (
                f"{MODEL}{METADATA_SUFFIX}",
                np.array(
                    [
                        [f"row-{position}", "t", float(position), []]
                        for position in range(rows)
                    ],
                    dtype=object,
                ),
                METADATA_COLUMNS,
            ),
        ]
    )
    # 199 is the newest row and must be excluded, so the window slides one back.
    assert await storage.organic_tail(MODEL, exclude_row=199, count=5) == [
        194,
        195,
        196,
        197,
        198,
    ]
    assert await storage.organic_tail(MODEL, exclude_row=None, count=3) == [
        197,
        198,
        199,
    ]


@pytest.mark.asyncio
async def test_index_failure_does_not_fail_ingest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A derived-index failure must not fail or duplicate a committed data batch."""
    storage = _storage(tmp_path)
    rows = np.zeros((2, len(FEATURES)))
    metadata = np.array(
        [["fail-0", "t", 0.0, []], ["fail-1", "t", 1.0, []]], dtype=object
    )

    def fail_record(*_args: object, **_kwargs: object) -> None:
        msg = "simulated index write failure"
        raise OSError(msg)

    original = pvc_index.record
    monkeypatch.setattr(pvc_index, "record", fail_record)
    await storage.write_data_batch(
        [
            (f"{MODEL}{INPUT_SUFFIX}", rows, FEATURES),
            (f"{MODEL}{METADATA_SUFFIX}", metadata, METADATA_COLUMNS),
        ]
    )

    assert await storage.dataset_rows(f"{MODEL}{INPUT_SUFFIX}") == 2
    monkeypatch.setattr(pvc_index, "record", original)
    assert await storage.lookup_row(MODEL, "fail-1") == 1


@pytest.mark.asyncio
async def test_partial_index_append_is_invalidated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure after part of an append must not leave a usable-looking index."""
    storage = _storage(tmp_path)
    rows = np.zeros((2, len(FEATURES)))
    metadata = np.array(
        [["partial-0", "t", 0.0, []], ["partial-1", "t", 1.0, []]], dtype=object
    )
    original = pvc_index.record

    def partial_record(*args: object, **kwargs: object) -> None:
        original(*args, **kwargs)
        msg = "simulated failure after a partial append"
        raise OSError(msg)

    monkeypatch.setattr(pvc_index, "record", partial_record)
    await storage.write_data_batch(
        [
            (f"{MODEL}{INPUT_SUFFIX}", rows, FEATURES),
            (f"{MODEL}{METADATA_SUFFIX}", metadata, METADATA_COLUMNS),
        ]
    )
    monkeypatch.setattr(pvc_index, "record", original)

    assert await storage.lookup_row(MODEL, "partial-1") == 1
