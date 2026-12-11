"""Bounded, schema-aware storage loading for local explanations."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from trustyai_service.service.config import feature_flags
from trustyai_service.service.constants import (
    INPUT_SUFFIX,
    METADATA_ID_COL,
    METADATA_SUFFIX,
    METADATA_TAGS_COL,
    METADATA_TIMESTAMP_COL,
)
from trustyai_service.service.data.storage import get_global_storage_interface
from trustyai_service.service.data.storage.storage_interface import (
    IndexUnusableError,
)
from trustyai_service.service.data.synthetic_tags import is_synthetic_tag
from trustyai_service.service.explainers.local import metrics
from trustyai_service.service.explainers.local.error_mapping import (
    LocalDataError,
    LocalDataNotFoundError,
)

if TYPE_CHECKING:
    from trustyai_service.service.data.storage.storage_interface import (
        StorageInterface,
    )

logger = logging.getLogger(__name__)

_CHUNK_SIZE = 1000
_MATRIX_RANK = 2


@dataclass(frozen=True)
class LocalExplanationData:
    """Stored target instance and bounded organic background data."""

    model_id: str
    prediction_id: str
    instance: np.ndarray
    feature_names: list[str]
    background: np.ndarray


@dataclass(frozen=True)
class _BackgroundSpec:
    """Dataset and shape information for one bounded background scan."""

    input_dataset: str
    metadata_dataset: str
    target_index: int
    total_rows: int
    input_width: int
    max_background_rows: int


def _decode_id_value(value: object) -> str:
    """Decode a stored ID, including zero-dimensional NumPy scalar arrays."""
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
    if isinstance(value, (bytes, np.bytes_)):
        try:
            return bytes(value).decode("utf-8")
        except UnicodeDecodeError as exc:
            msg = "Stored text metadata is not valid UTF-8"
            raise LocalDataError(msg) from exc
    return str(value)


def _decode_text(value: object) -> str:
    """Decode stored byte text while preserving ordinary string values."""
    return _decode_id_value(value)


def _decode_metadata_id(value: object) -> str:
    """Decode and validate one stored metadata prediction ID."""
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
    if value is None:
        msg = "Stored metadata contains an invalid prediction ID"
        raise LocalDataError(msg)
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        msg = "Stored metadata contains an invalid prediction ID"
        raise LocalDataError(msg)

    decoded = _decode_id_value(value)
    if not decoded.strip():
        msg = "Stored metadata contains an invalid prediction ID"
        raise LocalDataError(msg)
    return decoded


def _validate_metadata_row(row: np.ndarray) -> None:
    """Require the shared metadata columns before interpreting a row."""
    if row.shape[0] <= METADATA_TIMESTAMP_COL:
        msg = "Stored metadata is missing required columns"
        raise LocalDataError(msg)


def _is_synthetic(value: object) -> bool:
    """Return whether a metadata tag cell carries a synthetic-row tag."""
    return is_synthetic_tag(value)


def _normalize_matrix(
    value: object,
    *,
    expected_rows: int,
    expected_columns: int | None,
    name: str,
) -> np.ndarray:
    """Normalize backend row reads without flattening multi-row data."""
    if value is None:
        msg = f"Stored {name} data is unavailable"
        raise LocalDataNotFoundError(msg)
    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as exc:
        msg = f"Stored {name} data is not a valid matrix"
        raise LocalDataError(msg) from exc

    if array.ndim == 1:
        if expected_rows == 1:
            array = array.reshape(1, -1)
        elif len(array) == expected_rows:
            array = array.reshape(expected_rows, 1)
        else:
            msg = f"Stored {name} data must preserve its multi-row shape"
            raise LocalDataError(msg)
    if array.ndim != _MATRIX_RANK:
        msg = f"Stored {name} data must be a two-dimensional matrix"
        raise LocalDataError(msg)
    if array.shape[0] != expected_rows:
        msg = f"Stored {name} rows are misaligned"
        raise LocalDataError(msg)
    if expected_columns is not None and array.shape[1] != expected_columns:
        msg = f"Stored {name} columns do not match their aliases"
        raise LocalDataError(msg)
    return array


def _numeric_matrix(
    value: object,
    *,
    expected_rows: int,
    expected_columns: int | None,
    name: str,
) -> np.ndarray:
    """Validate and return finite numeric storage rows as float64."""
    array = _normalize_matrix(
        value,
        expected_rows=expected_rows,
        expected_columns=expected_columns,
        name=name,
    )
    if array.dtype.kind not in "biuf":
        msg = f"Stored {name} data must be numeric"
        raise LocalDataError(msg)
    try:
        numeric = array.astype(np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        msg = f"Stored {name} data must be numeric"
        raise LocalDataError(msg) from exc
    if not np.isfinite(numeric).all():
        msg = f"Stored {name} data must be finite"
        raise LocalDataError(msg)
    return numeric


def _row_count(value: object, *, name: str) -> int:
    """Validate a storage row count and return a Python integer."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        msg = f"Stored {name} row count is invalid"
        raise LocalDataError(msg)
    count = int(value)
    if count < 0:
        msg = f"Stored {name} row count is invalid"
        raise LocalDataError(msg)
    return count


async def _metadata_target_index(
    storage: StorageInterface,
    dataset_name: str,
    prediction_id: str,
    metadata_rows: int,
) -> int:
    """Scan bounded metadata chunks and reject missing or duplicate IDs."""
    matches: list[int] = []
    scan_rows = metadata_rows
    for offset in range(0, scan_rows, _CHUNK_SIZE):
        requested_rows = min(_CHUNK_SIZE, scan_rows - offset)
        raw_metadata = await storage.read_data(
            dataset_name,
            start_row=offset,
            n_rows=requested_rows,
        )
        metadata = _normalize_matrix(
            raw_metadata,
            expected_rows=requested_rows,
            expected_columns=None,
            name="metadata",
        )
        for row_offset, row in enumerate(metadata):
            _validate_metadata_row(row)
            if row.shape[0] <= METADATA_ID_COL:
                msg = "Stored metadata is missing prediction IDs"
                raise LocalDataError(msg)
            if _decode_metadata_id(row[METADATA_ID_COL]) == prediction_id:
                matches.append(offset + row_offset)

    if len(matches) > 1:
        msg = "Prediction ID is ambiguous"
        raise LocalDataError(msg)
    if not matches:
        msg = "Prediction ID was not found"
        raise LocalDataNotFoundError(msg)
    return matches[0]


def _background_offsets(total_rows: int) -> range:
    """Return newest-first chunk offsets for a chunked background scan."""
    if total_rows == 0:
        return range(0)
    first_chunk = ((total_rows - 1) // _CHUNK_SIZE) * _CHUNK_SIZE
    return range(first_chunk, -1, -_CHUNK_SIZE)


async def _read_background_chunk(
    storage: StorageInterface,
    spec: _BackgroundSpec,
    offset: int,
    expected_rows: int,
    selected_rows: int,
) -> tuple[np.ndarray | None, list[int]]:
    """Read and filter one newest-first storage chunk."""
    raw_metadata = await storage.read_data(
        spec.metadata_dataset,
        start_row=offset,
        n_rows=expected_rows,
    )
    metadata = _normalize_matrix(
        raw_metadata,
        expected_rows=expected_rows,
        expected_columns=None,
        name="metadata",
    )
    row_count = metadata.shape[0]

    remaining = spec.max_background_rows - selected_rows
    selected_indices: list[int] = []
    for row_offset in range(row_count - 1, -1, -1):
        row = metadata[row_offset]
        _validate_metadata_row(row)
        absolute_index = offset + row_offset
        tags = row[METADATA_TAGS_COL] if row.shape[0] > METADATA_TAGS_COL else []
        if absolute_index == spec.target_index or _is_synthetic(tags):
            continue
        selected_indices.append(row_offset)
        if len(selected_indices) >= remaining:
            break
    selected_indices.sort()
    if not selected_indices:
        return None, []

    raw_input = await storage.read_data(
        spec.input_dataset,
        start_row=offset,
        n_rows=expected_rows,
    )
    input_matrix = _normalize_matrix(
        raw_input,
        expected_rows=expected_rows,
        expected_columns=spec.input_width,
        name="input",
    )
    selected_input = _numeric_matrix(
        input_matrix[selected_indices],
        expected_rows=len(selected_indices),
        expected_columns=spec.input_width,
        name="input",
    )

    return selected_input, selected_indices


async def _load_background(
    storage: StorageInterface,
    spec: _BackgroundSpec,
) -> np.ndarray:
    """Read newest organic rows and restore them to storage order."""
    input_chunks: list[np.ndarray] = []
    selected_rows = 0

    for offset in _background_offsets(spec.total_rows):
        expected_rows = min(_CHUNK_SIZE, spec.total_rows - offset)
        input_matrix, selected_indices = await _read_background_chunk(
            storage,
            spec,
            offset,
            expected_rows,
            selected_rows,
        )
        if not selected_indices:
            continue
        input_chunks.append(input_matrix)
        selected_rows += len(selected_indices)

        if selected_rows >= spec.max_background_rows:
            break

    if not input_chunks:
        msg = "No organic background data is available"
        raise LocalDataNotFoundError(msg)

    input_chunks.reverse()
    return np.concatenate(input_chunks, axis=0)


async def _load_target_context(
    storage: StorageInterface,
    *,
    input_dataset: str,
    metadata_dataset: str,
    prediction_id: str,
) -> tuple[int, int, list[str], np.ndarray]:
    """Load aligned target metadata and input rows."""
    if not await storage.dataset_exists(
        metadata_dataset
    ) or not await storage.dataset_exists(input_dataset):
        msg = "No stored data exists for the requested model"
        raise LocalDataNotFoundError(msg)

    metadata_rows = _row_count(
        await storage.dataset_rows(metadata_dataset), name="metadata"
    )
    input_rows = _row_count(await storage.dataset_rows(input_dataset), name="input")
    if metadata_rows != input_rows:
        msg = "Stored input and metadata rows are misaligned"
        raise LocalDataError(msg)
    target_index = await _metadata_target_index(
        storage,
        metadata_dataset,
        prediction_id,
        metadata_rows,
    )
    feature_names = [
        _decode_id_value(name)
        for name in await storage.get_aliased_column_names(input_dataset)
    ]
    if not feature_names or len(set(feature_names)) != len(feature_names):
        msg = "Stored input aliases are missing or ambiguous"
        raise LocalDataError(msg)
    raw_instance = await storage.read_data(
        input_dataset,
        start_row=target_index,
        n_rows=1,
    )
    instance = _numeric_matrix(
        raw_instance,
        expected_rows=1,
        expected_columns=len(feature_names),
        name="input",
    )
    return input_rows, target_index, feature_names, instance


async def load_local_explanation_data(
    model_id: str,
    prediction_id: str,
    max_background_rows: int,
    *,
    storage_interface: StorageInterface | None = None,
) -> LocalExplanationData:
    """Load one target row and a bounded organic background from storage."""
    if isinstance(max_background_rows, bool) or not isinstance(
        max_background_rows, int
    ):
        msg = "max_background_rows must be a positive integer"
        raise TypeError(msg)
    if max_background_rows < 1:
        msg = "max_background_rows must be positive"
        raise ValueError(msg)

    storage = (
        get_global_storage_interface()
        if storage_interface is None
        else storage_interface
    )
    normalized_prediction_id = _decode_id_value(prediction_id)
    mode = feature_flags.EXPLAINER_INDEX_MODE
    started = time.monotonic()

    try:
        if mode != "scan":
            try:
                indexed = await _load_from_index(
                    storage, model_id, normalized_prediction_id, max_background_rows
                )
            except OSError as exc:
                # A stale index on a read-only mount cannot be rebuilt. Fall back to
                # the scanning path instead of failing an otherwise serviceable read.
                logger.warning(
                    "explainer index read failed for model=%s; scanning instead",
                    model_id,
                    exc_info=exc,
                )
                metrics.record_index_fallback("unusable")
                indexed = None
            if indexed is not None:
                if mode != "shadow":
                    # In shadow mode the scan below records the cost of the
                    # shadow read; in pure index mode a zero records the hit.
                    metrics.record_index_hit()
                if mode == "shadow":
                    try:
                        scanned = await _load_by_scanning(
                            storage,
                            model_id,
                            normalized_prediction_id,
                            max_background_rows,
                        )
                    except (LocalDataError, OSError) as exc:
                        # Shadow comparison must not turn a valid indexed result into a
                        # failed request. A scan that examined nothing still owes one
                        # rows_scanned observation so gate A6/A7 see a signal.
                        logger.warning(
                            "shadow scan failed for model=%s; serving the indexed result",
                            model_id,
                            exc_info=exc,
                        )
                        metrics.record_scan(0)
                    else:
                        _compare_index_and_scan(indexed=indexed, scanned=scanned)
                return indexed

        return await _load_by_scanning(
            storage, model_id, normalized_prediction_id, max_background_rows
        )
    finally:
        metrics.record_storage_seconds(time.monotonic() - started)


async def _load_from_index(
    storage: StorageInterface,
    model_id: str,
    prediction_id: str,
    max_background_rows: int,
) -> LocalExplanationData | None:
    """Load an explanation through the storage index, when the backend has one.

    Returns None when the backend does not implement the capability, so the caller
    can fall back to scanning.
    """
    explanation_rows = getattr(storage, "explanation_rows", None)
    if not callable(explanation_rows):
        # Duck-typed test doubles and older third-party backends may predate the
        # capability; treat them as scan-only rather than raising AttributeError.
        metrics.record_index_fallback("unsupported")
        return None
    try:
        rows = await explanation_rows(model_id, prediction_id, max_background_rows)
    except NotImplementedError:
        metrics.record_index_fallback("unsupported")
        return None
    except IndexUnusableError:
        # The index could not prove where the row is; the scan still can.
        metrics.record_index_fallback("unusable")
        return None
    if rows is None:
        # A lagging index can miss an ID that the scan path still resolves. Let
        # the caller scan rather than turning an index miss into a 404.
        # Deliberately uncounted: this covers both a genuinely missing prediction
        # id and an index that silently cannot answer; flat fallback_total means
        # "the learnable causes", and rows_scanned remains the signal for this
        # class. See PR #477 for the accepted trade-off.
        return None
    instance, background, feature_names = rows
    feature_names = [str(name) for name in feature_names]
    if not feature_names or len(set(feature_names)) != len(feature_names):
        # Same stored-data defect the scanning path rejects; never serve it
        # silently from the index just because the index read worked.
        msg = "Stored input aliases are missing or ambiguous"
        raise LocalDataError(msg)
    instance = _numeric_matrix(
        instance,
        expected_rows=1,
        expected_columns=len(feature_names),
        name="input",
    )
    background = _numeric_matrix(
        background,
        expected_rows=int(background.shape[0]),
        expected_columns=len(feature_names),
        name="input",
    )
    return LocalExplanationData(
        model_id=model_id,
        prediction_id=prediction_id,
        instance=instance[0],
        feature_names=feature_names,
        background=background,
    )


def _compare_index_and_scan(
    *, indexed: LocalExplanationData, scanned: LocalExplanationData
) -> None:
    """Log a mismatch between the indexed and scanned views of one request.

    Shadow mode serves the indexed result either way: the comparison proves the
    index before it is trusted, it does not gate the request.
    """
    mismatch = (
        indexed.feature_names != scanned.feature_names
        or not np.array_equal(indexed.instance, scanned.instance)
        or not np.array_equal(indexed.background, scanned.background)
    )
    if mismatch:
        metrics.record_index_mismatch()
        logger.error(
            "explainer index and scan disagree",
            extra={
                "model_name": indexed.model_id,
                "indexed_rows": int(indexed.background.shape[0]),
                "scanned_rows": int(scanned.background.shape[0]),
            },
        )


async def _load_by_scanning(
    storage: StorageInterface,
    model_id: str,
    prediction_id: str,
    max_background_rows: int,
) -> LocalExplanationData:
    """Load an explanation by scanning stored metadata and rows."""
    input_dataset = model_id + INPUT_SUFFIX
    metadata_dataset = model_id + METADATA_SUFFIX

    prediction_id = _decode_id_value(prediction_id)
    (
        input_rows,
        target_index,
        feature_names,
        instance_matrix,
    ) = await _load_target_context(
        storage,
        input_dataset=input_dataset,
        metadata_dataset=metadata_dataset,
        prediction_id=prediction_id,
    )

    metrics.record_scan(input_rows)
    background = await _load_background(
        storage,
        _BackgroundSpec(
            input_dataset=input_dataset,
            metadata_dataset=metadata_dataset,
            target_index=target_index,
            total_rows=input_rows,
            input_width=len(feature_names),
            max_background_rows=max_background_rows,
        ),
    )
    return LocalExplanationData(
        model_id=model_id,
        prediction_id=prediction_id,
        instance=instance_matrix[0],
        feature_names=feature_names,
        background=background,
    )
