"""Shared orchestration glue for the local explainer endpoints.

LIME and KernelSHAP share one delivery pipeline: load the stored target and
organic background on the request event loop, admit the work through the
bounded worker, own one absolute monotonic deadline across the request, and
map every failure onto the stable HTTP error contract. This module holds the
identical pieces of that pipeline exactly once; algorithm-specific behavior
stays in the per-algorithm endpoint modules.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import TYPE_CHECKING, Any

import numpy as np
from fastapi import HTTPException

from trustyai_service.service.data.local_explanation import (
    LocalExplanationData,
    load_local_explanation_data,
)
from trustyai_service.service.explainers.local.error_mapping import (
    ErrorResponse,
    LocalDataError,
    LocalDataNotFoundError,
    map_error,
)
from trustyai_service.service.explainers.local.model_provider import (
    ProviderDeadlineError,
    ProviderRequestLimitError,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from trustyai_service.endpoints.explainers.local_models import (
        LocalExplanationModelConfig,
    )
    from trustyai_service.service.explainers.local.execution import (
        PredictionExecution,
    )
    from trustyai_service.service.explainers.local.observability import (
        LocalExplanationObservability,
    )

logger = logging.getLogger(__name__)

MISSING_DATA_DETAIL = "Local explanation data was not found"
LOADER_MISSING_DATA_DETAIL = "No stored data exists for the requested model"
LOADER_DATA_ERROR_PREFIXES = (
    "No organic background data",
    "Prediction ID ",
    "Stored ",
)
CLASS_INDEX_TASK_DETAIL = "class_index is only valid for classification"
CLASS_INDEX_INVALID_DETAIL = "class_index is invalid for model output"
WIDER_CLASS_DETAIL = "class_index is required for wider classification output"
BINARY_CLASS_COUNT = 2
_MATRIX_RANK = 2


def remaining_before_deadline(deadline: float) -> float:
    """Return the positive duration remaining before one monotonic deadline."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ProviderDeadlineError
    return remaining


def is_loader_data_error(error: ValueError) -> bool:
    """Recognize plain semantic errors emitted by the shared storage loader."""
    message = str(error)
    return message.startswith(LOADER_DATA_ERROR_PREFIXES)


async def load_explanation_data(
    model: LocalExplanationModelConfig,
    *,
    prediction_id: str,
    n_training_rows: int,
    deadline: float,
) -> LocalExplanationData:
    """Load stored explanation data on the request event loop.

    Storage backends keep loop-bound asyncio locks, so the load must run on the
    endpoint loop rather than inside the worker thread.
    """
    try:
        return await asyncio.wait_for(
            load_local_explanation_data(
                model.model_name,
                prediction_id,
                n_training_rows,
            ),
            timeout=remaining_before_deadline(deadline),
        )
    except TimeoutError as exc:
        raise ProviderDeadlineError from exc
    except LocalDataNotFoundError:
        raise
    except LocalDataError:
        raise
    except LookupError as exc:
        if type(exc) is not LookupError or str(exc) != LOADER_MISSING_DATA_DETAIL:
            raise
        raise LocalDataNotFoundError(MISSING_DATA_DETAIL) from exc
    except ValueError as exc:
        if not is_loader_data_error(exc):
            raise
        raise LocalDataError(str(exc)) from exc


def provider_observability(
    execution: PredictionExecution,
) -> tuple[float | None, int | None]:
    """Read existing provider counters without expanding the provider contract."""
    provider = execution.provider
    latency = getattr(provider, "provider_latency", None)
    provider_latency = (
        float(latency)
        if isinstance(latency, (int, float)) and not isinstance(latency, bool)
        else None
    )
    batch_count = getattr(provider, "inference_batch_count", None)
    inference_batch_count = (
        int(batch_count)
        if isinstance(batch_count, int) and not isinstance(batch_count, bool)
        else None
    )
    return provider_latency, inference_batch_count


def raise_http_error(error: Exception) -> None:
    """Raise one safe FastAPI error produced by the shared endpoint mapper."""
    mapped: ErrorResponse = map_error(error)
    raise HTTPException(
        status_code=mapped.status_code,
        detail=mapped.as_http_detail(),
    ) from error


def map_algorithm_error(
    error: Exception,
    *,
    allocation_error_type: type[Exception],
    allocation_detail: str,
) -> Exception:
    """Translate bounded core resource failures to the endpoint error contract."""
    if isinstance(error, allocation_error_type):
        return ProviderRequestLimitError(allocation_detail)
    return error


def log_failure(  # noqa: PLR0913
    *,
    explainer: str,
    model: LocalExplanationModelConfig,
    prediction_id: str,
    task: str,
    error: Exception,
    started: float,
    observability: LocalExplanationObservability,
    extra: Mapping[str, Any] | None = None,
) -> None:
    """Write safe structured failure fields without exception or payload details."""
    observability.capture(error)
    mapped = map_error(error)
    fields: dict[str, Any] = {
        "explainer": explainer,
        "model_name": model.model_name,
        "model_version": model.model_version,
        "prediction_id": prediction_id,
        "task": task,
        "final_status": mapped.status_code,
        "error_code": mapped.code,
        "latency_seconds": time.monotonic() - started,
        "provider_latency": observability.provider_latency,
        "inference_batch_count": observability.inference_batch_count,
        "metadata_source": observability.metadata_source,
    }
    if extra:
        fields.update(extra)
    logger.warning("local_explanation_failed", extra=fields)


def find_constant_columns(
    background: np.ndarray,
    feature_names: Sequence[str] | None = None,
) -> list[str]:
    """Return the names of background columns with zero variance.

    A constant background column makes LIME's distance kernel divide by a zero
    scale, producing all-NaN neighborhoods and non-finite local fits. Callers
    decide whether to reject the request or scrub the column.
    """
    array = np.asarray(background)
    if array.ndim != _MATRIX_RANK or array.shape[0] == 0:
        return []
    flat = np.ptp(array.astype(float), axis=0)
    constant = np.flatnonzero(flat == 0.0)
    return [
        str(feature_names[index]) if feature_names is not None else str(index)
        for index in constant
    ]
