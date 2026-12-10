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


def test_index_is_the_default_read_path() -> None:
    """The read path uses the index by default; scan stays available as a fallback."""
    assert feature_flags.EXPLAINER_INDEX_MODE == "index"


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
