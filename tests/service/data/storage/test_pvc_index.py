"""Tests for the HDF5 explainer index and the index-backed storage reads."""

from __future__ import annotations

import asyncio
from pathlib import Path

import h5py
import numpy as np
import pytest

from trustyai_service.service.constants import (
    INPUT_SUFFIX,
    METADATA_SUFFIX,
    SYNTHETIC_TAG,
)
from trustyai_service.service.data.storage import pvc_index
from trustyai_service.service.data.storage.pvc import H5PYContext, PVCStorage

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

    first, failures_first = await backfill(storage)
    second, failures_second = await backfill(storage)
    assert failures_first == failures_second == []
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


class _ReadOnlyContext:
    """H5PYContext double that refuses write-mode opens."""

    def __init__(self, parent, dataset_name, mode):  # noqa: ANN001, ANN204
        self.parent = parent
        self.dataset_name = dataset_name
        self.mode = mode
        self.filename = parent._get_filename(dataset_name)

    def __enter__(self):  # noqa: ANN204
        if self.mode == "a":
            msg = "read-only mount"
            raise OSError(msg)
        from pathlib import Path as _Path  # noqa: PLC0415

        if not _Path(self.filename).exists():
            from trustyai_service.service.data.storage.pvc import (  # noqa: PLC0415
                MissingH5PYDataError,
            )

            raise MissingH5PYDataError(self.dataset_name)
        import h5py  # noqa: PLC0415

        self.db = h5py.File(self.filename, mode="r")
        return self.db

    def __exit__(self, *_args):  # noqa: ANN002, ANN204
        if hasattr(self, "db"):
            self.db.close()


@pytest.mark.asyncio
async def test_read_only_mount_degrades_instead_of_crashing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A read-only mount never rebuilds; reads degrade to scan/None/0."""
    storage = _storage(tmp_path)
    ids = await _write_model(storage)
    await storage.rebuild_explainer_index(MODEL)
    # Stale the index without the ingest hook: append a data row directly so
    # the index file keeps its old row count.
    allocated = storage.allocate_valid_dataset_name(f"{MODEL}{INPUT_SUFFIX}")
    with H5PYContext(storage, f"{MODEL}{INPUT_SUFFIX}", "a") as db:
        dataset = db[allocated]
        dataset.resize(dataset.shape[0] + 1, axis=0)
        dataset[-1] = np.zeros(len(FEATURES))

    monkeypatch.setattr(
        "trustyai_service.service.data.storage.pvc.H5PYContext", _ReadOnlyContext
    )
    original_open_index = storage._open_index

    def read_only_index(input_dataset: str, mode: str) -> object:
        if mode == "a":
            msg = "read-only mount"
            raise OSError(msg)
        return original_open_index(input_dataset, "r")

    monkeypatch.setattr(storage, "_open_index", read_only_index)

    # In-range ids remain readable; the stale background cannot be served.
    assert await storage.lookup_row(MODEL, ids[0]) == 0
    with pytest.raises(OSError, match="read-only mount"):
        await storage.organic_tail(MODEL, exclude_row=None, count=2)
    assert await storage.data_version(MODEL) > 0


@pytest.mark.asyncio
async def test_rebuild_rejects_metadata_skew(tmp_path: Path) -> None:
    """A metadata/input skew must not build a clamped, partially valid index."""
    storage = _storage(tmp_path)
    await storage.write_data(
        f"{MODEL}{INPUT_SUFFIX}", np.zeros((2, len(FEATURES))), FEATURES
    )
    metadata = [[f"id-{position}", "t", False, ""] for position in range(3)]
    await storage.write_data(
        f"{MODEL}{METADATA_SUFFIX}", np.array(metadata, dtype=object), METADATA_COLUMNS
    )

    with pytest.raises(ValueError, match="misaligned"):
        await storage.rebuild_explainer_index(MODEL)

    assert await storage.lookup_row(MODEL, "id-0") is None
    assert await storage.lookup_row(MODEL, "id-2") is None


@pytest.mark.asyncio
async def test_corrupt_index_ids_trigger_full_rebuild(tmp_path: Path) -> None:
    """Garbage id bytes do not crash the read path; the index rebuilds."""
    storage = _storage(tmp_path)
    ids = await _write_model(storage)
    await storage.rebuild_explainer_index(MODEL)
    with storage._open_index(f"{MODEL}{INPUT_SUFFIX}", "a") as db:
        ds = db[f"{pvc_index.INDEX_GROUP}/{pvc_index._IDS}"]
        ds[0] = b"\xff\xfe\xfd-not-utf8"

    assert await storage.lookup_row(MODEL, ids[0]) == 0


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
    assert await storage.lookup_row(MODEL, ids[0]) == 0


@pytest.mark.asyncio
async def test_backfill_isolates_a_failing_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One broken model does not abort the rest of the backfill."""
    storage = _storage(tmp_path)
    for model, rows in (("good-model", 2), ("bad-model", 1)):
        await storage.write_data(
            f"{model}{INPUT_SUFFIX}", np.zeros((rows, len(FEATURES))), FEATURES
        )
        await storage.write_data(
            f"{model}{METADATA_SUFFIX}",
            np.array([[f"{model}-0", "t", False, ""]] * rows, dtype=object),
            METADATA_COLUMNS,
        )

    original_read_data = storage.read_data

    async def selective_read_data(dataset_name, *args, **kwargs):  # noqa: ANN001, ANN003, ANN002, ANN202
        if "bad-model" in dataset_name:
            msg = "corrupt metadata"
            raise ValueError(msg)
        return await original_read_data(dataset_name, *args, **kwargs)

    monkeypatch.setattr(storage, "read_data", selective_read_data)

    from trustyai_service.service.data.storage.backfill import backfill  # noqa: PLC0415

    indexed, failures = await backfill(storage)

    assert indexed == {"good-model": 2}
    assert failures == ["bad-model"]


@pytest.mark.asyncio
async def test_index_missing_format_version_rebuilds(tmp_path: Path) -> None:
    """An index without a format marker is treated as absent and rebuilt."""
    storage = _storage(tmp_path)
    ids = await _write_model(storage)
    await storage.rebuild_explainer_index(MODEL)
    with storage._open_index(f"{MODEL}{INPUT_SUFFIX}", "a") as db:
        del db[pvc_index.INDEX_GROUP].attrs["format_version"]

    assert await storage.lookup_row(MODEL, ids[0]) == 0


@pytest.mark.asyncio
async def test_first_batch_is_indexed_by_ingest_not_lazily(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ingest must record the first batch; reads must not depend on a rebuild."""
    storage = _storage(tmp_path)

    async def fail_rebuild(_model_id: str) -> None:
        msg = "rebuild_explainer_index must not be called"
        raise AssertionError(msg)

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

    assert await storage.lookup_row(MODEL, "first-id-3") == 3


@pytest.mark.asyncio
async def test_skewed_index_falls_back_without_serving(tmp_path: Path) -> None:
    """A metadata/input skew must never serve a clamped index."""
    storage = _storage(tmp_path)
    await storage.write_data(
        f"{MODEL}{INPUT_SUFFIX}", np.zeros((3, len(FEATURES))), FEATURES
    )
    await storage.write_data(
        f"{MODEL}{METADATA_SUFFIX}",
        np.array([["id-0", "t", 0.0, []]], dtype=object),
        METADATA_COLUMNS,
    )

    assert await storage.lookup_row(MODEL, "id-0") is None
    assert await storage.lookup_row(MODEL, "id-0") is None


@pytest.mark.asyncio
async def test_corrupt_index_row_values_trigger_rebuild_not_wrong_rows(
    tmp_path: Path,
) -> None:
    """Row values outside the input range are rejected, not served."""
    storage = _storage(tmp_path)
    ids = await _write_model(storage)
    await storage.rebuild_explainer_index(MODEL)
    with storage._open_index(f"{MODEL}{INPUT_SUFFIX}", "a") as db:
        ds = db[f"{pvc_index.INDEX_GROUP}/{pvc_index._ROWS}"]
        for position in range(ds.shape[0]):
            ds[position] = -(position + 1)

    # The corrupt view must not serve, and a rebuild recovers the truth.
    assert await storage.lookup_row(MODEL, ids[0]) == 0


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
    assert await storage.lookup_row(MODEL, "old-0") == 0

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

    assert await storage.lookup_row(MODEL, "old-0") is None
    assert await storage.lookup_row(MODEL, "new-0") == 0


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
    assert await storage.lookup_row(MODEL, "id-0") == 0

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

    assert await storage.lookup_row(MODEL, "ghost") is None
    assert await storage.lookup_row(MODEL, "id-0") == 0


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
    assert await storage.organic_tail(MODEL, exclude_row=2, count=5) == [0, 1, 3]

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

    assert await storage.organic_tail(MODEL, exclude_row=2, count=5) == [0, 1]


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
    with pytest.raises(ValueError, match="invalid prediction ID"):
        await storage.rebuild_explainer_index(MODEL)
    assert await storage.lookup_row(MODEL, "ok") is None


def test_index_lives_outside_the_data_file(tmp_path: Path) -> None:
    """The index must not share a file with inference data.

    Older service and migration code iterates every key of the data file and
    requires a ``column_names`` attribute. A group in that file makes the PVC to
    DB migration fail, which would break an upgrade from the previous release.
    """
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
