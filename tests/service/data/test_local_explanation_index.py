"""Tests for the index read path and shadow comparison in the loader."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import numpy as np
import pytest

from trustyai_service.service.config import feature_flags
from trustyai_service.service.constants import (
    INPUT_SUFFIX,
    METADATA_SUFFIX,
    SYNTHETIC_TAG,
)
from trustyai_service.service.data import local_explanation as loader_module
from trustyai_service.service.data.local_explanation import (
    LocalExplanationData,
    load_local_explanation_data,
)
from trustyai_service.service.data.storage import pvc as pvc_module
from trustyai_service.service.data.storage.pvc import PVCStorage
from trustyai_service.service.explainers.local.error_mapping import (
    LocalDataError,
    LocalDataNotFoundError,
)

if TYPE_CHECKING:
    from pathlib import Path

MODEL = "loader-model"
FEATURES = ["feature-0", "feature-1"]
METADATA_COLUMNS = ["id", "iso_time", "unix_timestamp", "tags"]
BACKGROUND = 2


async def _seeded_storage(tmp_path: Path) -> tuple[PVCStorage, str]:
    """Write five rows (one synthetic) and return storage plus the target id."""
    storage = PVCStorage(data_directory=str(tmp_path), data_file="loader.hdf5")
    inputs = np.arange(5 * len(FEATURES), dtype=np.float64).reshape(5, len(FEATURES))
    metadata = [
        [f"pred-{position}", "2026-01-01T00:00:00", float(position), tags]
        for position, tags in enumerate(
            [[], [], [SYNTHETIC_TAG], [], []],
        )
    ]
    await storage.write_data_batch(
        [
            (f"{MODEL}{INPUT_SUFFIX}", inputs, FEATURES),
            (
                f"{MODEL}{METADATA_SUFFIX}",
                np.array(metadata, dtype=object),
                METADATA_COLUMNS,
            ),
        ]
    )
    return storage, "pred-2"


def _load(storage: PVCStorage, prediction_id: str) -> LocalExplanationData:
    return asyncio.run(
        load_local_explanation_data(
            MODEL, prediction_id, BACKGROUND, storage_interface=storage
        )
    )


@pytest.mark.parametrize("mode", ["index", "shadow"])
def test_index_and_scan_agree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """The indexed read returns exactly what the scan returns."""
    storage, prediction_id = asyncio.run(_seeded_storage(tmp_path))

    monkeypatch.setattr(feature_flags, "EXPLAINER_INDEX_MODE", "scan")
    scanned = _load(storage, prediction_id)

    monkeypatch.setattr(feature_flags, "EXPLAINER_INDEX_MODE", mode)
    indexed = _load(storage, prediction_id)

    assert indexed.feature_names == scanned.feature_names
    assert np.array_equal(indexed.instance, scanned.instance)
    assert np.array_equal(indexed.background, scanned.background)


def test_index_path_uses_at_most_two_opens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One explanation opens the HDF5 file at most twice on the index path."""
    storage, prediction_id = asyncio.run(_seeded_storage(tmp_path))
    monkeypatch.setattr(feature_flags, "EXPLAINER_INDEX_MODE", "index")

    counter = {"opens": 0}
    original = pvc_module.H5PYContext

    class CountingContext(original):  # type: ignore[misc, valid-type]
        def __init__(self, *args: object, **kwargs: object) -> None:
            counter["opens"] += 1
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(pvc_module, "H5PYContext", CountingContext)
    try:
        _load(storage, prediction_id)
    finally:
        monkeypatch.setattr(pvc_module, "H5PYContext", original)

    assert counter["opens"] <= 2, f"{counter['opens']} opens on the index path"


def test_index_path_raises_for_unknown_prediction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unknown id is a not-found, not an empty explanation."""
    storage, _prediction_id = asyncio.run(_seeded_storage(tmp_path))
    monkeypatch.setattr(feature_flags, "EXPLAINER_INDEX_MODE", "index")

    with pytest.raises(LocalDataNotFoundError):
        _load(storage, "does-not-exist")


def test_scan_mode_remains_reachable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Scan stays available as a fallback via the environment variable."""
    monkeypatch.setenv("TRUSTYAI_EXPLAINER_INDEX", "scan")

    assert feature_flags._index_mode() == "scan"


def test_index_is_the_default_read_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """The read path uses the index by default; scan stays available as a fallback."""
    monkeypatch.delenv("TRUSTYAI_EXPLAINER_INDEX", raising=False)

    assert feature_flags._index_mode() == "index"


def test_backend_without_index_falls_back_to_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A backend that does not implement the index capability is scanned."""
    storage, prediction_id = asyncio.run(_seeded_storage(tmp_path))
    monkeypatch.setattr(feature_flags, "EXPLAINER_INDEX_MODE", "index")

    async def unsupported(*_args: object, **_kwargs: object) -> None:
        raise NotImplementedError

    monkeypatch.setattr(storage, "explanation_rows", unsupported)
    monkeypatch.setattr(feature_flags, "EXPLAINER_INDEX_MODE", "scan")
    scanned = _load(storage, prediction_id)
    monkeypatch.setattr(feature_flags, "EXPLAINER_INDEX_MODE", "index")
    indexed = _load(storage, prediction_id)

    assert np.array_equal(indexed.instance, scanned.instance)
    assert np.array_equal(indexed.background, scanned.background)
    assert indexed.feature_names == scanned.feature_names


def test_read_only_stale_index_falls_back_to_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read-only mount without a usable index is scanned, not rejected."""
    storage = PVCStorage(data_directory=str(tmp_path), data_file="readonly.hdf5")
    inputs = np.arange(3 * len(FEATURES), dtype=np.float64).reshape(3, 2)
    metadata = [["ro-0", "t", 0.0, []], ["ro-1", "t", 1.0, []], ["ro-2", "t", 2.0, []]]
    asyncio.run(storage.write_data(f"{MODEL}{INPUT_SUFFIX}", inputs, FEATURES))
    asyncio.run(
        storage.write_data(f"{MODEL}{METADATA_SUFFIX}", metadata, METADATA_COLUMNS)
    )
    paths = [path for path in tmp_path.iterdir() if path.is_file()]
    for path in paths:
        path.chmod(0o444)
    monkeypatch.setattr(feature_flags, "EXPLAINER_INDEX_MODE", "index")
    try:
        loaded = _load(storage, "ro-1")
    finally:
        for path in paths:
            path.chmod(0o644)

    assert loaded.instance.tolist() == [2.0, 3.0]
    assert len(loaded.background) == 2


def test_shadow_scan_failure_does_not_fail_the_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Shadow comparison is observational; a scan failure serves the index."""
    storage, prediction_id = asyncio.run(_seeded_storage(tmp_path))
    monkeypatch.setattr(feature_flags, "EXPLAINER_INDEX_MODE", "shadow")

    async def fail_scan(*_args: object, **_kwargs: object) -> None:
        msg = "simulated scan failure"
        raise LocalDataError(msg)

    monkeypatch.setattr(loader_module, "_load_by_scanning", fail_scan)
    loaded = _load(storage, prediction_id)

    assert loaded.prediction_id == prediction_id


def test_shadow_scan_failure_records_a_zero_rows_scanned_observation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A shadow scan that examines nothing still records an observation."""
    storage, prediction_id = asyncio.run(_seeded_storage(tmp_path))
    monkeypatch.setattr(feature_flags, "EXPLAINER_INDEX_MODE", "shadow")

    async def fail_scan(*_args: object, **_kwargs: object) -> None:
        msg = "simulated scan failure"
        raise LocalDataError(msg)

    recorded: list[float] = []

    def spy_record_scan(rows: int) -> None:
        recorded.append(float(rows))

    monkeypatch.setattr(loader_module, "_load_by_scanning", fail_scan)
    monkeypatch.setattr(loader_module.metrics, "record_scan", spy_record_scan)
    _load(storage, prediction_id)

    assert recorded == [0.0]


def test_index_path_without_organic_background_matches_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An index read with no organic background falls back to the scan error."""
    storage = PVCStorage(data_directory=str(tmp_path), data_file="no-background.hdf5")
    inputs = np.array([[1.0, 2.0], [3.0, 4.0]])
    metadata = [
        ["only-target", "t", 0.0, []],
        ["only-other", "t", 1.0, [SYNTHETIC_TAG]],
    ]
    asyncio.run(
        storage.write_data_batch(
            [
                (f"{MODEL}{INPUT_SUFFIX}", inputs, FEATURES),
                (
                    f"{MODEL}{METADATA_SUFFIX}",
                    np.array(metadata, dtype=object),
                    METADATA_COLUMNS,
                ),
            ]
        )
    )
    monkeypatch.setattr(feature_flags, "EXPLAINER_INDEX_MODE", "index")

    with pytest.raises(LocalDataNotFoundError):
        _load(storage, "only-target")


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["index", "shadow"])
async def test_index_path_serves_serialized_rows_via_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """Serialized (is_bytes) input data falls back to the scan path, both modes."""
    storage = PVCStorage(data_directory=str(tmp_path), data_file="loader.hdf5")
    # Object-dtype cells serialize to gzip blobs; the scan path rejects them
    # with its typed data error. The index path must do the same, never serve
    # raw blobs as features.
    inputs = np.array(
        [
            ["1.5", "2.0"],
            ["3.0", "4.0"],
            ["5.0", "6.0"],
            ["7.0", "8.0"],
            ["9.0", "10.0"],
        ],
        dtype=object,
    )
    await storage.write_data(f"{MODEL}{INPUT_SUFFIX}", inputs, FEATURES)
    metadata = [
        [f"pred-{position}", "2026-01-01T00:00:00", float(position), []]
        for position in range(5)
    ]
    await storage.write_data(
        f"{MODEL}{METADATA_SUFFIX}", np.array(metadata, dtype=object), METADATA_COLUMNS
    )
    await storage.rebuild_explainer_index(MODEL)

    monkeypatch.setattr(feature_flags, "EXPLAINER_INDEX_MODE", mode)
    with pytest.raises(LocalDataError):
        await loader_module.load_local_explanation_data(
            MODEL, "pred-2", BACKGROUND, storage_interface=storage
        )


@pytest.mark.asyncio
async def test_index_path_duplicates_match_scan_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A duplicate prediction id falls back to the scan, which rejects it."""
    storage = PVCStorage(data_directory=str(tmp_path), data_file="loader.hdf5")
    inputs = np.arange(5 * len(FEATURES), dtype=np.float64).reshape(5, len(FEATURES))
    await storage.write_data(f"{MODEL}{INPUT_SUFFIX}", inputs, FEATURES)
    metadata = [
        [
            f"pred-{position}" if position < 4 else "pred-0",
            "2026-01-01T00:00:00",
            float(position),
            [],
        ]
        for position in range(5)
    ]
    await storage.write_data(
        f"{MODEL}{METADATA_SUFFIX}", np.array(metadata, dtype=object), METADATA_COLUMNS
    )
    await storage.rebuild_explainer_index(MODEL)

    monkeypatch.setattr(feature_flags, "EXPLAINER_INDEX_MODE", "index")
    with pytest.raises(LocalDataError):
        await loader_module.load_local_explanation_data(
            MODEL, "pred-0", BACKGROUND, storage_interface=storage
        )


@pytest.mark.asyncio
async def test_index_and_scan_agree_on_legacy_and_comma_tags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Legacy 'synthetic' tags are synthetic everywhere; comma strings are organic."""
    storage = PVCStorage(data_directory=str(tmp_path), data_file="loader.hdf5")
    inputs = np.arange(5 * len(FEATURES), dtype=np.float64).reshape(5, len(FEATURES))
    await storage.write_data(f"{MODEL}{INPUT_SUFFIX}", inputs, FEATURES)
    metadata = [
        ["pred-0", "2026-01-01T00:00:00", 0.0, ["synthetic"]],
        ["pred-1", "2026-01-01T00:00:01", 1.0, [f"{SYNTHETIC_TAG},extra"]],
        ["pred-2", "2026-01-01T00:00:02", 2.0, []],
        ["pred-3", "2026-01-01T00:00:03", 3.0, [SYNTHETIC_TAG]],
        ["pred-4", "2026-01-01T00:00:04", 4.0, []],
    ]
    await storage.write_data(
        f"{MODEL}{METADATA_SUFFIX}", np.array(metadata, dtype=object), METADATA_COLUMNS
    )
    await storage.rebuild_explainer_index(MODEL)

    monkeypatch.setattr(feature_flags, "EXPLAINER_INDEX_MODE", "scan")
    scanned = await loader_module.load_local_explanation_data(
        MODEL, "pred-2", BACKGROUND, storage_interface=storage
    )
    monkeypatch.setattr(feature_flags, "EXPLAINER_INDEX_MODE", "index")
    indexed = await loader_module.load_local_explanation_data(
        MODEL, "pred-2", BACKGROUND, storage_interface=storage
    )

    assert np.array_equal(indexed.background, scanned.background)
    # rows 0 and 3 are synthetic in both paths; row 1 (comma string) is organic
    assert [float(v) for v in indexed.background[:, 0]] == [2.0, 8.0]


def test_index_path_missing_aliases_falls_back_to_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing feature aliases defer to the scan path's typed data error."""
    storage, prediction_id = asyncio.run(_seeded_storage(tmp_path))
    monkeypatch.setattr(feature_flags, "EXPLAINER_INDEX_MODE", "index")

    allocated = storage.allocate_valid_dataset_name(f"{MODEL}{INPUT_SUFFIX}")
    with pvc_module.H5PYContext(storage, f"{MODEL}{INPUT_SUFFIX}", "a") as db:
        del db[allocated].attrs["column_names"]

    with pytest.raises(LocalDataError):
        _load(storage, prediction_id)


@pytest.mark.asyncio
async def test_index_path_non_finite_input_matches_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non-finite inputs are rejected, not silently served, on the index path."""
    storage = PVCStorage(data_directory=str(tmp_path), data_file="loader.hdf5")
    inputs = np.arange(5 * len(FEATURES), dtype=np.float64).reshape(5, len(FEATURES))
    inputs[2, 0] = np.nan
    await storage.write_data(f"{MODEL}{INPUT_SUFFIX}", inputs, FEATURES)
    metadata = [
        [f"pred-{position}", "2026-01-01T00:00:00", float(position), []]
        for position in range(5)
    ]
    await storage.write_data(
        f"{MODEL}{METADATA_SUFFIX}", np.array(metadata, dtype=object), METADATA_COLUMNS
    )
    prediction_id = "pred-2"
    await storage.rebuild_explainer_index(MODEL)

    for mode in ("index", "scan"):
        monkeypatch.setattr(feature_flags, "EXPLAINER_INDEX_MODE", mode)
        with pytest.raises(LocalDataError):
            await loader_module.load_local_explanation_data(
                MODEL, prediction_id, BACKGROUND, storage_interface=storage
            )


@pytest.mark.asyncio
async def test_permanently_short_metadata_does_not_rebuild_per_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prefix-short metadata is served from the clamped index, no rebuild loop."""
    storage = PVCStorage(data_directory=str(tmp_path), data_file="loader.hdf5")
    inputs = np.arange(3 * len(FEATURES), dtype=np.float64).reshape(3, len(FEATURES))
    await storage.write_data(f"{MODEL}{INPUT_SUFFIX}", inputs, FEATURES)
    # Metadata is a prefix of the input rows: the index can cover rows 0..1;
    # row 2 has no metadata and is simply not in the index.
    metadata = [
        ["pred-0", "2026-01-01T00:00:00", 0.0, []],
        ["pred-2", "2026-01-01T00:00:02", 2.0, []],
    ]
    await storage.write_data(
        f"{MODEL}{METADATA_SUFFIX}", np.array(metadata, dtype=object), METADATA_COLUMNS
    )

    calls = 0
    original_rebuild = storage.rebuild_explainer_index

    async def counting_rebuild(*args: object, **kwargs: object) -> object:
        nonlocal calls
        calls += 1
        return await original_rebuild(*args, **kwargs)

    monkeypatch.setattr(storage, "rebuild_explainer_index", counting_rebuild)
    monkeypatch.setattr(feature_flags, "EXPLAINER_INDEX_MODE", "index")

    async def load_row0() -> tuple[object, object]:
        result = await load_local_explanation_data(
            MODEL, "pred-2", BACKGROUND, storage_interface=storage
        )
        return result.instance, result.background

    first_instance, _ = await load_row0()
    calls_after_first = calls
    second_instance, _ = await load_row0()

    np.testing.assert_array_equal(first_instance, np.asarray([2.0, 3.0]))
    np.testing.assert_array_equal(second_instance, np.asarray([2.0, 3.0]))
    # The first read triggers one rebuild; the second is served without one.
    assert calls_after_first == 1
    assert calls == calls_after_first


def _fallback_count(reason: str) -> float:
    """Read the fallback counter for one reason label."""
    from prometheus_client import REGISTRY  # noqa: PLC0415

    value = REGISTRY.get_sample_value(
        "trustyai_explanation_index_fallback_total", {"reason": reason}
    )
    return value or 0.0


def test_unusable_index_falls_back_to_scan_and_is_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A storage that cannot use its index is scanned, not failed, and is visible."""
    storage, prediction_id = asyncio.run(_seeded_storage(tmp_path))
    monkeypatch.setattr(feature_flags, "EXPLAINER_INDEX_MODE", "index")
    before = _fallback_count("unusable")

    async def unusable(*_args: object, **_kwargs: object) -> None:
        from trustyai_service.service.data.storage.storage_interface import (  # noqa: PLC0415
            IndexUnusableError,
        )

        message = "index unusable"
        raise IndexUnusableError(message)

    monkeypatch.setattr(storage, "explanation_rows", unusable)
    result = _load(storage, prediction_id)

    # The scan path produced a real explanation despite the broken index.
    assert result.feature_names
    assert _fallback_count("unusable") == before + 1


def test_backend_without_capability_is_counted_as_unsupported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A backend that predates the capability is scanned and reported as such."""
    storage, prediction_id = asyncio.run(_seeded_storage(tmp_path))
    monkeypatch.setattr(feature_flags, "EXPLAINER_INDEX_MODE", "index")
    monkeypatch.delattr(type(storage), "explanation_rows", raising=False)
    before = _fallback_count("unsupported")

    assert _load(storage, prediction_id).feature_names
    assert _fallback_count("unsupported") == before + 1


def test_fallback_metric_series_exist_at_import() -> None:
    """The labeled fallback series are materialized at import, not lazily."""
    from prometheus_client import REGISTRY  # noqa: PLC0415

    assert (
        REGISTRY.get_sample_value(
            "trustyai_explanation_index_fallback_total", {"reason": "unsupported"}
        )
        is not None
    )
    assert (
        REGISTRY.get_sample_value(
            "trustyai_explanation_index_fallback_total", {"reason": "unusable"}
        )
        is not None
    )
    assert (
        REGISTRY.get_sample_value("trustyai_explanation_index_rebuild_total")
        is not None
    )
