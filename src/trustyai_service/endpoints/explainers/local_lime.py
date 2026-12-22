"""Local LIME explanations using predictions from the deployed model.

Generated explanation rows are sent to the outbound KServe V2 provider.
"""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from http import HTTPStatus

import numpy as np
from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt

from trustyai_service.core.explainers.local.lime import (
    _LIME_AVAILABLE,
    LIMEAllocationError,
    LIMEExplanationResult,
    LIMEUnavailableError,
    _validate_allocation_budget,
    compute_lime_confidence_intervals,
    compute_lime_explanation,
    create_lime_explainer,
)
from trustyai_service.endpoints import routes
from trustyai_service.endpoints.explainers.local_models import (
    LocalExplanationModelConfig,
)
from trustyai_service.service.data.local_explanation import (
    LocalExplanationData,
)
from trustyai_service.service.explainers.local.endpoint_runtime import (
    BINARY_CLASS_COUNT,
    CLASS_INDEX_INVALID_DETAIL,
    CLASS_INDEX_TASK_DETAIL,
    WIDER_CLASS_DETAIL,
    load_explanation_data,
    log_failure,
    map_algorithm_error,
    raise_http_error,
)
from trustyai_service.service.explainers.local.endpoint_runtime import (
    remaining_before_deadline as _remaining,
)
from trustyai_service.service.explainers.local.execution import (
    LocalExecutionSpec,
    PredictionExecution,
    create_prediction_execution,
)
from trustyai_service.service.explainers.local.model_provider import (
    ProviderInvalidRequestError,
)
from trustyai_service.service.explainers.local.observability import (
    LocalExplanationObservability,
)
from trustyai_service.service.explainers.local.types import TaskType
from trustyai_service.service.explainers.local.worker import run_local_worker

logger = logging.getLogger(__name__)
router = APIRouter()

_LIME_ALLOCATION_DETAIL = "LIME request exceeds the memory budget; reduce num_samples"


class LimeExplainerConfig(BaseModel):
    """Configuration for one bounded LIME explanation."""

    model_config = ConfigDict(extra="forbid")

    num_samples: StrictInt = Field(default=5000, ge=2, le=100_000)
    n_training_rows: StrictInt = Field(default=10_000, ge=1, le=100_000)
    kernel_width: StrictFloat | None = Field(default=None, gt=0, allow_inf_nan=False)
    num_features: StrictInt = Field(default=10, ge=1, le=1000)
    timeout: StrictFloat = Field(default=300, gt=0, le=3600)
    confidence: StrictFloat | None = Field(default=None, gt=0, le=1)
    n_bootstrap: StrictInt = Field(default=10, ge=1, le=50)
    seed: StrictInt | None = Field(default=None, ge=0, le=2**32 - 1)
    class_index: StrictInt | None = Field(default=None, ge=0)


class LimeExplanationConfig(BaseModel):
    """Combined canonical model and algorithm configuration."""

    model_config = ConfigDict(extra="forbid")

    model: LocalExplanationModelConfig
    explainer: LimeExplainerConfig | None = None


class LimeExplanationRequest(BaseModel):
    """Request for one stored-prediction LIME explanation."""

    model_config = ConfigDict(extra="forbid")

    predictionId: str = Field(min_length=1)
    config: LimeExplanationConfig


class LIMEFeatureAttribution(BaseModel):
    """One feature attribution and optional bootstrap confidence bounds."""

    feature_name: str
    importance: float
    confidence_lower: float | None = None
    confidence_upper: float | None = None


class LIMEExplanationResponse(BaseModel):
    """Serialized local LIME explanation with distinct raw and local values.

    ``prediction_output`` is the raw deployed-model output row for the explained
    instance (a vector for classification, a scalar for regression). In contrast,
    ``local_prediction`` is the local linear model value for the explained
    class and must not be interpreted as the deployed model prediction.
    """

    prediction_id: str
    model: str
    attributions: list[LIMEFeatureAttribution]
    score: float
    local_prediction: float
    intercept: float
    task: TaskType
    output_name: str | None = None
    prediction_output: float | list[float]
    class_index: int | None = None


@dataclass(frozen=True)
class _LIMEWorkerResult:
    """Values returned by the synchronous explanation worker."""

    result: LIMEExplanationResult
    lower_bounds: dict[str, float] | None
    upper_bounds: dict[str, float] | None
    prediction_output: float | list[float]
    class_index: int | None
    output_name: str | None
    provider_latency: float | None
    inference_batch_count: int | None
    metadata_source: str | None = None


def _prediction_output(
    prediction: np.ndarray,
    task: TaskType,
) -> float | list[float]:
    """Serialize the complete normalized instance prediction."""
    if task is TaskType.CLASSIFICATION:
        return prediction[0].astype(float).tolist()
    return float(prediction.reshape(-1)[0])


def _output_width(execution: PredictionExecution) -> int | None:
    """Return the negotiated flat output width, or None when unknowable."""
    if getattr(execution, "metadata_source", None) == "request_fallback":
        return None
    metadata = getattr(execution, "metadata", None)
    shape = tuple(getattr(metadata, "output_shape", None) or ())
    if not shape:
        return None
    if len(shape) == 1:
        return 1 if shape[0] == -1 else (shape[0] if shape[0] > 0 else None)
    width = shape[-1]
    return width if isinstance(width, int) and width > 0 else None


def _select_class_index(
    prediction: np.ndarray,
    task: TaskType,
    requested: int | None,
) -> int | None:
    """Default binary output to class 1 and require selectors for wider output."""
    if task is not TaskType.CLASSIFICATION:
        if requested is not None:
            raise ProviderInvalidRequestError(CLASS_INDEX_TASK_DETAIL)
        return None
    width = prediction.shape[1]
    if requested is None and width != BINARY_CLASS_COUNT:
        raise ProviderInvalidRequestError(WIDER_CLASS_DETAIL)
    selected = BINARY_CLASS_COUNT - 1 if requested is None else requested
    if not 0 <= selected < width:
        raise ProviderInvalidRequestError(CLASS_INDEX_INVALID_DETAIL)
    return selected


def _deadline_guarded_predict(
    predict_fn: Callable[[np.ndarray], np.ndarray], deadline: float
) -> Callable[[np.ndarray], np.ndarray]:
    """Check the same absolute deadline around every explainer prediction."""

    def guarded_predict(values: np.ndarray) -> np.ndarray:
        """Stop model-backed work when the deadline expires."""
        _remaining(deadline)
        result = predict_fn(values)
        _remaining(deadline)
        return result

    return guarded_predict


def _worker(
    data: LocalExplanationData,
    model: LocalExplanationModelConfig,
    config: LimeExplainerConfig,
    deadline: float,
    observability: LocalExplanationObservability | None = None,
) -> _LIMEWorkerResult:
    """Execute and compute LIME in one provider-owning worker."""
    execution: PredictionExecution | None = None
    try:
        _remaining(deadline)
        execution = create_prediction_execution(
            LocalExecutionSpec(
                base_url=str(model.base_url),
                model_name=model.model_name,
                model_version=model.model_version,
                input_name=model.input_name,
                output_name=model.output_name,
                task=model.task,
                input_datatype=model.input_datatype,
            ),
            data,
            deadline,
            None,
        )
        _remaining(deadline)
        output_width = _output_width(execution)
        if output_width is not None:
            _validate_allocation_budget(
                data.instance.astype(float),
                config.num_samples,
                prediction_width=output_width,
            )

        predict_fn = _deadline_guarded_predict(execution.predict_fn, deadline)
        instance_prediction = predict_fn(data.instance.reshape(1, -1))
        _remaining(deadline)
        prediction_width = (
            int(np.asarray(instance_prediction).reshape(1, -1).shape[1])
            if model.task is TaskType.CLASSIFICATION
            else 1
        )
        _validate_allocation_budget(
            data.instance.astype(float),
            config.num_samples,
            prediction_width=prediction_width,
            background_rows=int(data.background.shape[0]),
        )
        selected_class = _select_class_index(
            instance_prediction,
            model.task,
            config.class_index,
        )
        _remaining(deadline)
        algorithm = create_lime_explainer(
            data.background,
            data.feature_names,
            classification=model.task is TaskType.CLASSIFICATION,
            kernel_width=config.kernel_width,
            seed=config.seed,
        )
        _remaining(deadline)
        explanation = compute_lime_explanation(
            algorithm,
            data.instance.astype(float),
            predict_fn,
            num_samples=config.num_samples,
            num_features=config.num_features,
            label=selected_class,
        )
        _remaining(deadline)
        lower_bounds: dict[str, float] | None = None
        upper_bounds: dict[str, float] | None = None
        if config.confidence is not None:
            confidence = compute_lime_confidence_intervals(
                algorithm,
                data.instance.astype(float),
                predict_fn,
                num_samples=config.num_samples,
                num_features=config.num_features,
                confidence=config.confidence,
                n_bootstrap=config.n_bootstrap,
                seed=config.seed,
                label=selected_class,
                deadline_check=lambda: _remaining(deadline),
            )
            lower_bounds = confidence.lower_bounds
            upper_bounds = confidence.upper_bounds
            _remaining(deadline)
        prediction_output = _prediction_output(instance_prediction, model.task)
        _remaining(deadline)
        capture = observability or LocalExplanationObservability()
        capture.capture(execution)
        provider_latency, inference_batch_count, metadata_source = capture.snapshot()
        return _LIMEWorkerResult(
            result=explanation,
            lower_bounds=lower_bounds,
            upper_bounds=upper_bounds,
            prediction_output=prediction_output,
            class_index=selected_class,
            output_name=execution.resolved_output_name,
            provider_latency=provider_latency,
            inference_batch_count=inference_batch_count,
            metadata_source=metadata_source,
        )
    finally:
        if execution is not None:
            if observability is not None:
                observability.capture(execution)
            execution.close()


def _validate_lime_request(
    model: LocalExplanationModelConfig,
    config: LimeExplainerConfig,
) -> None:
    """Validate semantic model and LIME options before starting the worker."""
    if model.task is TaskType.REGRESSION and config.class_index is not None:
        raise ProviderInvalidRequestError(CLASS_INDEX_TASK_DETAIL)


def _validate_lime_background(
    data: LocalExplanationData,
    config: LimeExplainerConfig,
) -> None:
    """Reject an over-budget neighborhood before any provider traffic."""
    _validate_allocation_budget(
        data.instance.astype(float),
        config.num_samples,
        background_rows=int(data.background.shape[0]),
    )


@router.post(routes.EXPLAINER_LOCAL_LIME)
async def local_lime_explanation(
    request: LimeExplanationRequest,
) -> LIMEExplanationResponse:
    """Compute one local LIME explanation using predictions from the deployed model.

    Stored inputs provide the target and organic background rows. The deployed
    KServe V2 model predicts the target and every generated perturbation batch.
    """
    started = time.monotonic()
    model = request.config.model
    config = request.config.explainer or LimeExplainerConfig()
    observability = LocalExplanationObservability()
    if not _LIME_AVAILABLE:
        error = LIMEUnavailableError()
        log_failure(
            explainer="LIME",
            model=model,
            prediction_id=request.predictionId,
            task=model.task.value,
            error=error,
            started=started,
            observability=observability,
        )
        raise_http_error(error)

    try:
        _validate_lime_request(model, config)
    except Exception as exc:  # noqa: BLE001
        error = map_algorithm_error(
            exc,
            allocation_error_type=LIMEAllocationError,
            allocation_detail=_LIME_ALLOCATION_DETAIL,
        )
        log_failure(
            explainer="LIME",
            model=model,
            prediction_id=request.predictionId,
            task=model.task.value,
            error=error,
            started=started,
            observability=observability,
        )
        raise_http_error(error)

    deadline = started + config.timeout
    try:
        data = await load_explanation_data(
            model,
            prediction_id=request.predictionId,
            n_training_rows=config.n_training_rows,
            deadline=deadline,
        )
        _validate_lime_background(data, config)
        worker_result = await run_local_worker(
            lambda: _worker(data, model, config, deadline, observability),
            _remaining(deadline),
        )
    except Exception as exc:  # noqa: BLE001
        error = map_algorithm_error(
            exc,
            allocation_error_type=LIMEAllocationError,
            allocation_detail=_LIME_ALLOCATION_DETAIL,
        )
        log_failure(
            explainer="LIME",
            model=model,
            prediction_id=request.predictionId,
            task=model.task.value,
            error=error,
            started=started,
            observability=observability,
        )
        raise_http_error(error)

    result = worker_result.result
    lower_bounds = worker_result.lower_bounds
    upper_bounds = worker_result.upper_bounds
    logger.info(
        "local_explanation_complete",
        extra={
            "explainer": "LIME",
            "model_name": model.model_name,
            "model_version": model.model_version,
            "prediction_id": request.predictionId,
            "task": model.task.value,
            "latency_seconds": time.monotonic() - started,
            "provider_latency": worker_result.provider_latency,
            "inference_batch_count": worker_result.inference_batch_count,
            "metadata_source": worker_result.metadata_source,
            "final_status": HTTPStatus.OK,
            "error_code": None,
        },
    )
    return LIMEExplanationResponse(
        prediction_id=request.predictionId,
        model=model.model_name,
        attributions=[
            LIMEFeatureAttribution(
                feature_name=feature_name,
                importance=importance,
                confidence_lower=(
                    lower_bounds.get(feature_name) if lower_bounds is not None else None
                ),
                confidence_upper=(
                    upper_bounds.get(feature_name) if upper_bounds is not None else None
                ),
            )
            for feature_name, importance in result.feature_weights
        ],
        score=result.score,
        local_prediction=result.local_prediction,
        intercept=result.intercept,
        task=model.task,
        output_name=worker_result.output_name,
        prediction_output=worker_result.prediction_output,
        class_index=worker_result.class_index,
    )


__all__ = [
    "LIMEExplanationResponse",
    "LIMEFeatureAttribution",
    "LimeExplainerConfig",
    "LimeExplanationConfig",
    "LimeExplanationRequest",
    "local_lime_explanation",
    "router",
]
