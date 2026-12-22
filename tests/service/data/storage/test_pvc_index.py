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
async def test_batch_write_maintains_index_without_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ingest indexes the batch eagerly; reads resolve from the index alone."""

    async def fail_rebuild(_model_id: str) -> None:
        msg = "rebuild_explainer_index must not be called"
        raise AssertionError(msg)

    storage = _storage(tmp_path)
    monkeypatch.setattr(storage, "rebuild_explainer_index", fail_rebuild)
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

    explanation = await storage.explanation_rows(MODEL, "batch-id-3", 5)
    assert explanation is not None
    instance, background, names = explanation
    assert names == FEATURES
    np.testing.assert_array_equal(instance[0], rows[3])
    # Row 1 is tagged synthetic, so the background is rows 0 and 2, ascending.
    np.testing.assert_array_equal(background, rows[[0, 2]])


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

    for prediction_id, expected in (
        ("a-0", 0.0),
        ("a-1", 0.0),
        ("b-0", 1.0),
        ("b-1", 1.0),
    ):
        explanation = await storage.explanation_rows(MODEL, prediction_id, 4)
        assert explanation is not None, prediction_id
        instance, _background, names = explanation
        assert names == FEATURES
        assert instance.shape == (1, len(FEATURES))
        np.testing.assert_array_equal(instance[0], np.full(len(FEATURES), expected))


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
    monkeypatch.setattr(pvc_index, "record", original)

    # The batch committed; the index was invalidated, so a read falls back
    # to the scan path instead of serving stale rows.
    assert await storage.dataset_rows(f"{MODEL}{INPUT_SUFFIX}") == 2
    assert await storage.explanation_rows(MODEL, "fail-1", 5) is None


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

    # The append failed, so the index must self-invalidate; the caller scans.
    assert await storage.explanation_rows(MODEL, "partial-1", 5) is None


@pytest.mark.asyncio
async def test_rebuild_uses_deserialized_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The gzip pin: rebuild deserializes metadata via read_data, not raw bytes."""
    storage = _storage(tmp_path)
    ids = await _write_model(storage)
    calls = 0
    original_read_data = storage.read_data

    async def counting_read_data(*args, **kwargs):  # noqa: ANN003, ANN002, ANN202
        nonlocal calls
        calls += 1
        return await original_read_data(*args, **kwargs)

    monkeypatch.setattr(storage, "read_data", counting_read_data)
    stats = await storage.rebuild_explainer_index(MODEL)

    assert calls >= 1
    assert stats.indexed_rows == len(ids)
    explanation = await storage.explanation_rows(MODEL, ids[0], 4)
    assert explanation is not None


@pytest.mark.asyncio
async def test_first_batch_is_indexed_by_ingest_not_lazily(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ingest must record the first batch; reads must not depend on a rebuild."""

    async def fail_rebuild(_model_id: str) -> None:
        msg = "rebuild_explainer_index must not be called"
        raise AssertionError(msg)

    storage = _storage(tmp_path)
    monkeypatch.setattr(storage, "rebuild_explainer_index", fail_rebuild)
    rows = np.arange(4 * len(FEATURES), dtype=np.float64).reshape(4, len(FEATURES))
    metadata = [
        ["first-id-0", "2026-01-01T00:00:00", 0.0, []],
        ["first-id-1", "2026-01-01T00:00:01", 1.0, []],
        ["first-id-2", "2026-01-01T00:00:02", 2.0, []],
        ["first-id-3", "2026-01-01T00:00:03", 3.0, []],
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

    explanation = await storage.explanation_rows(MODEL, "first-id-3", 4)
    assert explanation is not None
    instance, _background, names = explanation
    assert names == FEATURES
    np.testing.assert_array_equal(instance[0], rows[3])
