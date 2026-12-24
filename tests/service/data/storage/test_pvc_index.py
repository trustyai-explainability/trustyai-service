"""Tests for the HDF5 explainer index and the index-backed storage reads."""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pytest

from trustyai_service.service.constants import (
    INPUT_SUFFIX,
    METADATA_SUFFIX,
    SYNTHETIC_TAG,
)
from trustyai_service.service.data.storage import pvc_index
from trustyai_service.service.data.storage.pvc import PVCStorage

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

    # The batch committed; the index was invalidated, so the next read
    # rebuilds it once and serves the committed rows.
    assert await storage.dataset_rows(f"{MODEL}{INPUT_SUFFIX}") == 2
    explanation = await storage.explanation_rows(MODEL, "fail-1", 5)
    assert explanation is not None
    np.testing.assert_array_equal(explanation[0][0], rows[1])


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

    # The append failed, so the index self-invalidates; the next read
    # rebuilds it and serves the committed rows.
    explanation = await storage.explanation_rows(MODEL, "partial-1", 5)
    assert explanation is not None
    np.testing.assert_array_equal(explanation[0][0], rows[1])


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


@pytest.mark.asyncio
async def test_delete_input_removes_index_and_recreated_ids_do_not_alias(
    tmp_path: Path,
) -> None:
    """A same-count recreation must not serve IDs from the deleted dataset."""
    storage = _storage(tmp_path)
    rows = np.arange(4 * len(FEATURES), dtype=np.float64).reshape(4, len(FEATURES))
    old_metadata = np.array(
        [[f"old-{position}", "t", float(position), []] for position in range(4)],
        dtype=object,
    )
    await storage.write_data_batch(
        [
            (f"{MODEL}{INPUT_SUFFIX}", rows, FEATURES),
            (f"{MODEL}{METADATA_SUFFIX}", old_metadata, METADATA_COLUMNS),
        ]
    )
    assert await storage.explanation_rows(MODEL, "old-0", 5) is not None

    await storage.delete_dataset(f"{MODEL}{INPUT_SUFFIX}")
    await storage.delete_dataset(f"{MODEL}{METADATA_SUFFIX}")
    new_metadata = np.array(
        [[f"new-{position}", "t", float(position), []] for position in range(4)],
        dtype=object,
    )
    await storage.write_data_batch(
        [
            (f"{MODEL}{INPUT_SUFFIX}", rows + 100, FEATURES),
            (f"{MODEL}{METADATA_SUFFIX}", new_metadata, METADATA_COLUMNS),
        ]
    )

    assert await storage.explanation_rows(MODEL, "old-0", 5) is None
    explanation = await storage.explanation_rows(MODEL, "new-0", 5)
    assert explanation is not None
    np.testing.assert_array_equal(explanation[0][0], rows[0] + 100)


@pytest.mark.asyncio
async def test_metadata_rewrite_invalidates_organic_rows(tmp_path: Path) -> None:
    """A tag rewrite must change the indexed background, not just the scan."""
    storage = _storage(tmp_path)
    rows = np.arange(4 * len(FEATURES), dtype=np.float64).reshape(4, len(FEATURES))
    metadata = np.array(
        [[f"id-{position}", "t", float(position), []] for position in range(4)],
        dtype=object,
    )
    await storage.write_data_batch(
        [
            (f"{MODEL}{INPUT_SUFFIX}", rows, FEATURES),
            (f"{MODEL}{METADATA_SUFFIX}", metadata, METADATA_COLUMNS),
        ]
    )
    before = await storage.explanation_rows(MODEL, "id-2", 5)
    assert before is not None
    np.testing.assert_array_equal(before[1], rows[[0, 1, 3]])

    await storage.delete_dataset(f"{MODEL}{METADATA_SUFFIX}")
    rewritten = np.array(
        [
            [
                f"id-{position}",
                "t",
                float(position),
                [SYNTHETIC_TAG] if position == 3 else [],
            ]
            for position in range(4)
        ],
        dtype=object,
    )
    await storage.write_data(f"{MODEL}{METADATA_SUFFIX}", rewritten, METADATA_COLUMNS)

    after = await storage.explanation_rows(MODEL, "id-2", 5)
    assert after is not None
    np.testing.assert_array_equal(after[1], rows[[0, 1]])


@pytest.mark.asyncio
async def test_committed_row_count_ignores_uncommitted_id_tail(
    tmp_path: Path,
) -> None:
    """IDs written after the committed-row attribute are not addressable."""
    storage = _storage(tmp_path)
    rows = np.arange(4 * len(FEATURES), dtype=np.float64).reshape(4, len(FEATURES))
    metadata = np.array(
        [[f"id-{position}", "t", float(position), []] for position in range(4)],
        dtype=object,
    )
    await storage.write_data_batch(
        [
            (f"{MODEL}{INPUT_SUFFIX}", rows, FEATURES),
            (f"{MODEL}{METADATA_SUFFIX}", metadata, METADATA_COLUMNS),
        ]
    )
    assert await storage.explanation_rows(MODEL, "id-0", 5) is not None

    with storage._open_index(f"{MODEL}{INPUT_SUFFIX}", "a") as db:
        group = db[pvc_index.INDEX_GROUP]
        group["ids"].resize(5, axis=0)  # type: ignore[index]
        group["ids"][4] = b"ghost"  # type: ignore[index]
        group["rows"].resize(5, axis=0)  # type: ignore[index]
        group["rows"][4] = 4  # type: ignore[index]
        group["organic"].resize(4, axis=0)  # type: ignore[index]
        group["organic"][3] = 4  # type: ignore[index]
        group.attrs[pvc_index.DIRTY_ATTR] = True
        assert pvc_index.read_stats(db).indexed_rows == 4

    assert await storage.explanation_rows(MODEL, "ghost", 5) is None
    assert await storage.explanation_rows(MODEL, "id-0", 5) is not None


@pytest.mark.asyncio
async def test_invalid_metadata_id_makes_index_unusable(tmp_path: Path) -> None:
    """Index construction must apply the scan's metadata validation."""
    storage = _storage(tmp_path)
    rows = np.arange(3 * len(FEATURES), dtype=np.float64).reshape(3, len(FEATURES))
    metadata = np.array(
        [[None, "t", 0.0, []], ["ok", "t", 1.0, []], ["ok2", "t", 2.0, []]],
        dtype=object,
    )
    await storage.write_data_batch(
        [
            (f"{MODEL}{INPUT_SUFFIX}", rows, FEATURES),
            (f"{MODEL}{METADATA_SUFFIX}", metadata, METADATA_COLUMNS),
        ]
    )

    with pytest.raises(OSError, match="index"):
        await storage.explanation_rows(MODEL, "ok", 5)


@pytest.mark.asyncio
async def test_metadata_skew_makes_index_unusable(tmp_path: Path) -> None:
    """Index reads must not serve clamped metadata the scan would reject."""
    storage = _storage(tmp_path)
    rows = np.arange(5 * len(FEATURES), dtype=np.float64).reshape(5, len(FEATURES))
    metadata = np.array(
        [[f"id-{position}", "t", float(position), []] for position in range(3)],
        dtype=object,
    )
    await storage.write_data(f"{MODEL}{INPUT_SUFFIX}", rows, FEATURES)
    await storage.write_data(f"{MODEL}{METADATA_SUFFIX}", metadata, METADATA_COLUMNS)

    with pytest.raises(OSError, match="index"):
        await storage.explanation_rows(MODEL, "id-0", 5)


@pytest.mark.asyncio
async def test_rebuild_is_attempted_once_per_data_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed rebuild must not repeat on every read of the same data."""
    storage = _storage(tmp_path)
    rows = np.arange(3 * len(FEATURES), dtype=np.float64).reshape(3, len(FEATURES))
    metadata = np.array(
        [[f"id-{position}", "t", float(position), []] for position in range(3)],
        dtype=object,
    )
    await storage.write_data(f"{MODEL}{INPUT_SUFFIX}", rows, FEATURES)
    await storage.write_data(f"{MODEL}{METADATA_SUFFIX}", metadata, METADATA_COLUMNS)

    calls = 0
    original = storage.rebuild_explainer_index

    async def counting_rebuild(model_id: str) -> pvc_index.IndexStats:
        nonlocal calls
        calls += 1
        return await original(model_id)

    monkeypatch.setattr(storage, "rebuild_explainer_index", counting_rebuild)
    first = await storage.explanation_rows(MODEL, "id-0", 5)
    assert first is not None
    assert calls == 1
    second = await storage.explanation_rows(MODEL, "id-1", 5)
    assert second is not None
    assert calls == 1

    # Invalid metadata fails once, then is remembered until a metadata write.
    await storage.delete_dataset(f"{MODEL}{METADATA_SUFFIX}")
    bad = np.array(
        [[None, "t", 0.0, []], ["id-1", "t", 1.0, []], ["id-2", "t", 2.0, []]],
        dtype=object,
    )
    await storage.write_data(f"{MODEL}{METADATA_SUFFIX}", bad, METADATA_COLUMNS)
    with pytest.raises(OSError, match="index"):
        await storage.explanation_rows(MODEL, "id-1", 5)
    assert calls == 2
    with pytest.raises(OSError, match="index"):
        await storage.explanation_rows(MODEL, "id-1", 5)
    assert calls == 2

    await storage.delete_dataset(f"{MODEL}{METADATA_SUFFIX}")
    await storage.write_data(f"{MODEL}{METADATA_SUFFIX}", metadata, METADATA_COLUMNS)
    recovered = await storage.explanation_rows(MODEL, "id-1", 5)
    assert recovered is not None
    assert calls == 3


@pytest.mark.asyncio
async def test_missing_sorted_view_is_rebuilt_before_lookup(tmp_path: Path) -> None:
    """A missing sorted_rows dataset must not make the index unusable."""
    storage = _storage(tmp_path)
    rows = np.arange(4 * len(FEATURES), dtype=np.float64).reshape(4, len(FEATURES))
    metadata = np.array(
        [[f"id-{position}", "t", float(position), []] for position in range(4)],
        dtype=object,
    )
    await storage.write_data_batch(
        [
            (f"{MODEL}{INPUT_SUFFIX}", rows, FEATURES),
            (f"{MODEL}{METADATA_SUFFIX}", metadata, METADATA_COLUMNS),
        ]
    )
    assert await storage.explanation_rows(MODEL, "id-0", 5) is not None

    with storage._open_index(f"{MODEL}{INPUT_SUFFIX}", "a") as db:
        del db[f"{pvc_index.INDEX_GROUP}/sorted_rows"]
        db[pvc_index.INDEX_GROUP].attrs[pvc_index.DIRTY_ATTR] = False

    explanation = await storage.explanation_rows(MODEL, "id-0", 5)
    assert explanation is not None
    np.testing.assert_array_equal(explanation[0][0], rows[0])


def test_index_lives_outside_the_data_file(tmp_path: Path) -> None:
    """The index must not share a file with inference data.

    Older service and migration code iterates every key of the data file and
    requires a ``column_names`` attribute. A group in that file makes the PVC to
    DB migration fail, which would break an upgrade from the previous release.
    """
    import h5py  # noqa: PLC0415

    storage = _storage(tmp_path)
    asyncio.run(_write_model(storage))
    asyncio.run(storage.rebuild_explainer_index(MODEL))

    data_file = Path(storage._get_filename(f"{MODEL}{INPUT_SUFFIX}"))
    index_dir = tmp_path / "explainer-index"
    assert data_file.is_file()
    assert index_dir.is_dir()
    assert list(index_dir.glob("*.hdf5")), "index file should be under explainer-index/"

    with h5py.File(data_file, "r") as db:
        assert pvc_index.INDEX_GROUP not in db
        for key in db:
            # Every key must look like a data dataset to the pre-index migrator.
            assert "column_names" in db[key].attrs

    # The migration glob is non-recursive, so the index directory is not scanned.
    root_files = set(tmp_path.glob("*.hdf5"))
    assert data_file in root_files
    assert not any(path.is_dir() for path in root_files)
    assert not any(path.name == "explainer-index" for path in root_files)


def test_index_directory_is_not_listed_as_a_dataset(tmp_path: Path) -> None:
    """A directory is never a dataset, even if its name contains the data file."""
    storage = PVCStorage(data_directory=str(tmp_path), data_file="index")
    asyncio.run(
        storage.write_data(
            f"{MODEL}{INPUT_SUFFIX}",
            np.arange(4, dtype=np.float64).reshape(2, 2),
            FEATURES,
        )
    )
    (tmp_path / "explainer-index").mkdir(exist_ok=True)

    assert asyncio.run(storage.list_all_datasets()) == [f"{MODEL}{INPUT_SUFFIX}"]
