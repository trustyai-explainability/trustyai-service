"""Pure callable-based KernelSHAP computation."""

from __future__ import annotations

import logging
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from importlib import import_module, util
from numbers import Integral, Real
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np

logger = logging.getLogger(__name__)

_DEFAULT_BOOTSTRAP_SAMPLES = 10
_CENTROID_CAP_FACTOR = 0.5
_SHAP_WORKING_MATRIX_COUNT = 7
_BACKGROUND_COPY_COUNT = 4
_GRAM_WORKSPACE_COUNT = 2
_SHAP_ALLOCATION_BUDGET_BYTES = 512 * 1024 * 1024
_FLOAT_BYTES = np.dtype(np.float64).itemsize
_MATRIX_RANK = 2
_VECTOR_RANK = 1
_SINGLETON = 1
_EMPTY = 0
_SUPPORTED_LINKS = frozenset({"identity", "logit"})
_SUPPORTED_L1_REGULARIZERS = frozenset({"auto", "aic", "bic"})
_NUM_FEATURES_PREFIX = "num_features("
_MAX_NUM_FEATURES_REGULARIZER = 100_000
_MAX_NUM_FEATURES_TEXT = str(_MAX_NUM_FEATURES_REGULARIZER)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

# shap samples coalitions through NumPy's legacy *global* RNG, which is shared
# by every worker thread in the process. Seeding must hold for the entire
# seeded region (including the shap call), or concurrent same-seed runs
# interleave draws and silently diverge. This is why the context manager
# yields under the lock and restores the state on exit.
_SHAP_SEED_LOCK = threading.Lock()


@contextmanager
def _seeded_global_rng(seed: int | None) -> Iterator[None]:
    """Serialize KernelSHAP's use of NumPy's process-global legacy RNG.

    KernelSHAP samples coalitions through ``np.random.{choice,permutation}``.
    The legacy RNG is process-global, so unseeded calls also have to hold the
    lock: otherwise they advance the state underneath a concurrent seeded
    call. Seeded calls save, seed, and restore the state; unseeded calls only
    serialize access.
    """
    with _SHAP_SEED_LOCK:
        if seed is None:
            yield
            return
        state = np.random.get_state()  # noqa: NPY002
        np.random.seed(int(seed))  # noqa: NPY002
        try:
            yield
        finally:
            np.random.set_state(state)  # noqa: NPY002


def _optional_module_available(module_name: str) -> bool:
    """Report whether an optional distribution is discoverable."""
    try:
        return util.find_spec(module_name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


_SHAP_AVAILABLE = _optional_module_available("shap")


class SHAPUnavailableError(ImportError):
    """The optional SHAP dependency is not available."""

    def __init__(self) -> None:
        """Create an endpoint-neutral dependency error."""
        super().__init__("SHAP dependency is unavailable")


class SHAPAllocationError(ValueError):
    """The requested SHAP matrices exceed the allocation budget."""


class SHAPRequestError(ValueError):
    """The requested SHAP computation is infeasible for the stored data."""


def _load_shap_module() -> object:
    """Load SHAP only when an explanation is requested."""
    if not _SHAP_AVAILABLE:
        raise SHAPUnavailableError
    try:
        module = cast("_ShapModuleProtocol", import_module("shap"))
        kmeans = module.kmeans
        kernel_explainer = module.KernelExplainer
    except (
        AttributeError,
        ImportError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as exc:
        raise SHAPUnavailableError from exc
    if not callable(kmeans) or not callable(kernel_explainer):
        raise SHAPUnavailableError
    return module


class _KernelExplainerProtocol(Protocol):
    """Structural view of the installed KernelExplainer."""

    expected_value: object
    link: object

    def shap_values(self, values: np.ndarray, **kwargs: object) -> object:
        """Return SHAP values for the supplied instances."""
        ...


class _LinkProtocol(Protocol):
    """Structural view of a SHAP link object."""

    def f(self, values: object) -> object:
        """Apply the link function."""
        ...


class _ShapModuleProtocol(Protocol):
    """Structural view of the lazily imported SHAP module."""

    kmeans: Callable[[np.ndarray, int], object]
    KernelExplainer: Callable[..., object]


class _PredictionFunctionError(Exception):
    """Marker that preserves a prediction callable's original exception."""

    def __init__(self, original: Exception) -> None:
        """Keep the exact exception object raised by the callable."""
        self.original = original
        super().__init__(str(original))


@dataclass(frozen=True)
class ShapExplanationResult:
    """Attributions and link-space prediction values from KernelSHAP."""

    values: np.ndarray
    base_value: float
    linked_prediction: float


def _positive_int(value: int, name: str) -> int:
    """Validate a positive integer algorithm option."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        msg = f"{name} must be a positive integer"
        raise ValueError(msg)
    return int(value)


def _validate_link(link: str) -> str:
    """Validate the link names supported by the local SHAP contract."""
    if not isinstance(link, str) or link not in _SUPPORTED_LINKS:
        msg = "link must be 'identity' or 'logit'"
        raise ValueError(msg)
    return link


def _validate_l1_reg(value: str | float) -> str | float:
    """Validate the regularizer forms supported by KernelExplainer."""
    if isinstance(value, bool):
        msg = "l1_reg must be a supported string or finite non-negative number"
        raise TypeError(msg)
    if isinstance(value, Real):
        numeric_value = float(value)
        if not np.isfinite(numeric_value) or numeric_value < 0.0:
            msg = "l1_reg must be a finite non-negative number"
            raise ValueError(msg)
        return numeric_value
    if not isinstance(value, str):
        msg = "l1_reg must be a supported string or finite non-negative number"
        raise TypeError(msg)
    if value in _SUPPORTED_L1_REGULARIZERS:
        return value
    if value.startswith(_NUM_FEATURES_PREFIX) and value.endswith(")"):
        feature_count = value[len(_NUM_FEATURES_PREFIX) : -1]
        if (
            feature_count
            and feature_count[0] != "0"
            and all("0" <= character <= "9" for character in feature_count)
            and (
                len(feature_count) < len(_MAX_NUM_FEATURES_TEXT)
                or (
                    len(feature_count) == len(_MAX_NUM_FEATURES_TEXT)
                    and feature_count <= _MAX_NUM_FEATURES_TEXT
                )
            )
        ):
            return value
    msg = "l1_reg must be 'auto', 'aic', 'bic', 'num_features(n)', or a finite non-negative number"
    raise ValueError(msg)


def _validate_confidence(confidence: float) -> float:
    """Validate a confidence level in the open/closed unit interval."""
    if isinstance(confidence, bool) or not isinstance(confidence, Real):
        msg = "confidence must be a finite number in (0, 1]"
        raise TypeError(msg)
    value = float(confidence)
    if not np.isfinite(value) or not 0.0 < value <= 1.0:
        msg = "confidence must be a finite number in (0, 1]"
        raise ValueError(msg)
    return value


def _validate_inputs(
    background: np.ndarray,
    instance: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate the tabular arrays required by KernelSHAP."""
    background_array = np.asarray(background)
    instance_array = np.asarray(instance)
    if background_array.ndim != _MATRIX_RANK or background_array.shape[0] == _EMPTY:
        msg = "background must be a non-empty two-dimensional array"
        raise ValueError(msg)
    if instance_array.ndim != _VECTOR_RANK:
        msg = "instance must be a one-dimensional array"
        raise ValueError(msg)
    if background_array.shape[1] != instance_array.shape[0]:
        msg = "background and instance feature widths must match"
        raise ValueError(msg)
    if (
        background_array.dtype.kind not in "biuf"
        or instance_array.dtype.kind not in "biuf"
    ):
        msg = "background and instance must be numeric arrays"
        raise TypeError(msg)
    if background_array.shape[1] == _EMPTY:
        msg = "background and instance must contain at least one feature"
        raise ValueError(msg)
    try:
        background_array = background_array.astype(float, copy=False)
        instance_array = instance_array.astype(float, copy=False)
    except (TypeError, ValueError, OverflowError) as exc:
        msg = "background and instance must be numeric arrays"
        raise TypeError(msg) from exc
    if not np.isfinite(background_array).all() or not np.isfinite(instance_array).all():
        msg = "background and instance must contain finite values"
        raise ValueError(msg)
    return background_array, instance_array


def _scalar_prediction(value: object) -> float:
    """Normalize the supplied scalar prediction without invoking a callable."""
    try:
        values = np.asarray(value, dtype=float).reshape(-1)
    except (TypeError, ValueError, OverflowError) as exc:
        msg = "instance_prediction must contain one finite numeric value"
        raise ValueError(msg) from exc
    if values.size != 1 or not np.isfinite(values[0]):
        msg = "instance_prediction must contain one finite numeric value"
        raise ValueError(msg)
    return float(values[0])


def _compute_n_centroids(background_length: int, n_samples: int) -> int:
    """Bound the k-means summary size for stable small backgrounds."""
    return min(
        n_samples,
        max(1, int(background_length * _CENTROID_CAP_FACTOR)),
    )


def _validate_allocation_budget(
    background_rows: int,
    feature_count: int,
    n_samples: int,
) -> int:
    """Reject SHAP matrices whose conservative peak exceeds the memory budget.

    The estimate covers the synthetic coalition matrix, KernelSHAP's working
    matrices, the k-means summary, the source background and its imputer copies,
    and the worst-case ``X.T @ WX`` Gram/solve workspace. The Gram term is
    quadratic in feature width because ``l1_reg=0`` and ``num_features(P)`` skip
    feature selection. Bootstrap iterations are sequential, so their count does
    not multiply the peak.
    """
    n_centroids = _compute_n_centroids(background_rows, n_samples)
    background_bytes = background_rows * feature_count * _FLOAT_BYTES
    centroid_bytes = n_centroids * feature_count * _FLOAT_BYTES
    # np.tile'd synthetic coalition matrix (this is the term the old budget knew)
    synthetic_bytes = n_centroids * n_samples * feature_count * _FLOAT_BYTES
    # KernelSHAP also holds, alongside the synthetic matrix: StandardScaler's
    # copy of mask_aug, mask_aug itself, WX and etmp, plus LassoLarsIC's
    # copy_X Fortran copy (the default `auto` regularizer takes that path).
    # Measured against shap 0.52.0 _kernel.py and sklearn's lars_path, the
    # working set is about seven wide matrices.
    shap_working_bytes = (
        _SHAP_WORKING_MATRIX_COUNT * n_samples * feature_count * _FLOAT_BYTES
    )
    # shap.kmeans imputes a full copy of the background before clustering;
    # measured peak is about four background-sized buffers including source.
    background_peak_bytes = _BACKGROUND_COPY_COUNT * background_bytes
    # X.T @ WX is P x P when feature selection is skipped, with solve workspace.
    gram_bytes = _GRAM_WORKSPACE_COUNT * feature_count * feature_count * _FLOAT_BYTES
    peak_bytes = (
        synthetic_bytes
        + shap_working_bytes
        + centroid_bytes
        + background_peak_bytes
        + gram_bytes
    )
    if peak_bytes > _SHAP_ALLOCATION_BUDGET_BYTES:
        msg = "SHAP request exceeds the bounded memory allocation budget"
        raise SHAPAllocationError(msg)
    return n_centroids


def _normalize_values(raw: object, feature_count: int) -> np.ndarray:
    """Normalize scalar-output SHAP values to one value per feature."""
    try:
        values = np.asarray(raw, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        msg = "SHAP returned malformed attributions"
        raise RuntimeError(msg) from exc
    if values.ndim == _MATRIX_RANK and values.shape[0] == _SINGLETON:
        values = values[0]
    if values.ndim != 1 or values.size != feature_count:
        msg = "SHAP returned multi-output or malformed attributions"
        raise RuntimeError(msg)
    if not np.isfinite(values).all():
        msg = "SHAP returned non-finite attributions"
        raise RuntimeError(msg)
    return values


def _normalize_base_value(value: object) -> float:
    """Normalize SHAP's scalar expected value."""
    try:
        values = np.asarray(value, dtype=float).reshape(-1)
    except (TypeError, ValueError, OverflowError) as exc:
        msg = "SHAP returned a malformed base value"
        raise RuntimeError(msg) from exc
    if values.size != 1 or not np.isfinite(values[0]):
        msg = "SHAP returned a malformed base value"
        raise RuntimeError(msg)
    return float(values[0])


def _linked_prediction(explainer: _KernelExplainerProtocol, prediction: float) -> float:
    """Apply the KernelExplainer-owned link to the supplied prediction once."""
    try:
        link = cast("_LinkProtocol", explainer.link)
    except (AttributeError, RuntimeError) as exc:
        raise SHAPUnavailableError from exc
    try:
        values = np.asarray(link.f(np.asarray([prediction], dtype=float)), dtype=float)
    except AttributeError as exc:
        raise SHAPUnavailableError from exc
    except (TypeError, ValueError, OverflowError) as exc:
        msg = "SHAP link returned a malformed prediction"
        raise RuntimeError(msg) from exc
    values = values.reshape(-1)
    if values.size != 1 or not np.isfinite(values[0]):
        msg = "SHAP link returned a malformed prediction"
        raise RuntimeError(msg)
    return float(values[0])


def _validate_regularizer_feasibility(
    regularizer: str | float, feature_count: int, sample_count: int
) -> None:
    """Reject auto/aic/bic shapes that KernelSHAP cannot fit."""
    if regularizer in _SUPPORTED_L1_REGULARIZERS and feature_count > 2 * sample_count:
        msg = (
            "SHAP auto/aic/bic regularizer needs n_samples >= feature_count/2; "
            "use num_features(n) or a numeric regularizer"
        )
        raise SHAPRequestError(msg)


def _summarize_background(
    kmeans: Callable[..., np.ndarray],
    background: np.ndarray,
    n_centroids: int,
) -> np.ndarray:
    """Summarize background, retrying with fewer clusters when duplicates empty one."""
    try:
        return kmeans(background, n_centroids)
    except ValueError as exc:
        distinct = int(np.unique(background, axis=0).shape[0])
        reduced = max(1, min(n_centroids, distinct))
        if reduced >= n_centroids:
            msg = "SHAP background could not be summarized"
            raise SHAPRequestError(msg) from exc
        try:
            return kmeans(background, reduced)
        except ValueError as retry_exc:
            msg = "SHAP background could not be summarized"
            raise SHAPRequestError(msg) from retry_exc


def _validate_additivity(
    values: np.ndarray, base_value: float, linked_prediction: float
) -> None:
    """Reject a regularizer that selected no usable features."""
    reconstructed = base_value + float(values.sum())
    if not np.isclose(reconstructed, linked_prediction, rtol=1e-5, atol=1e-6):
        msg = (
            "SHAP regularizer produced non-additive attributions; "
            "use auto, aic, bic, or num_features(n)"
        )
        raise SHAPRequestError(msg)


def _compute_shap_result(  # noqa: PLR0913
    background: np.ndarray,
    instance: np.ndarray,
    predict_fn: Callable[[np.ndarray], np.ndarray],
    *,
    instance_prediction: float,
    n_samples: int,
    link: str,
    l1_reg: str | float,
    shap_seed: int | None,
) -> ShapExplanationResult:
    """Share point-computation logic between the public APIs."""
    background_array, instance_array = _validate_inputs(background, instance)
    sample_count = _positive_int(n_samples, "n_samples")
    selected_link = _validate_link(link)
    regularizer = _validate_l1_reg(l1_reg)
    prediction = _scalar_prediction(instance_prediction)
    _validate_regularizer_feasibility(regularizer, instance_array.size, sample_count)

    n_centroids = _validate_allocation_budget(
        len(background_array),
        instance_array.size,
        sample_count,
    )
    shap_module = cast("_ShapModuleProtocol", _load_shap_module())
    try:
        kmeans = shap_module.kmeans
        kernel_explainer = shap_module.KernelExplainer
    except (AttributeError, RuntimeError) as exc:
        raise SHAPUnavailableError from exc
    if not callable(kmeans) or not callable(kernel_explainer):
        raise SHAPUnavailableError
    try:
        summary = _summarize_background(kmeans, background_array, n_centroids)
        explainer = cast(
            "_KernelExplainerProtocol",
            kernel_explainer(predict_fn, summary, link=selected_link),
        )
    except _PredictionFunctionError:
        raise
    except (AttributeError, RuntimeError, TypeError) as exc:
        raise SHAPUnavailableError from exc
    try:
        shap_values = explainer.shap_values
    except (AttributeError, RuntimeError) as exc:
        raise SHAPUnavailableError from exc
    if not callable(shap_values):
        raise SHAPUnavailableError
    try:
        with _seeded_global_rng(shap_seed):
            raw_values = shap_values(
                instance_array.reshape(1, -1),
                nsamples=sample_count,
                l1_reg=regularizer,
                silent=True,
            )
    except _PredictionFunctionError:
        raise
    except (AttributeError, TypeError) as exc:
        raise SHAPUnavailableError from exc
    values = _normalize_values(raw_values, instance_array.size)
    try:
        expected_value = explainer.expected_value
    except (AttributeError, RuntimeError) as exc:
        raise SHAPUnavailableError from exc
    base_value = _normalize_base_value(expected_value)
    linked_prediction = _linked_prediction(explainer, prediction)
    _validate_additivity(values, base_value, linked_prediction)
    return ShapExplanationResult(
        values=values.astype(float, copy=False),
        base_value=base_value,
        linked_prediction=linked_prediction,
    )


def compute_shap_result(  # noqa: PLR0913
    background: np.ndarray,
    instance: np.ndarray,
    predict_fn: Callable[[np.ndarray], np.ndarray],
    *,
    instance_prediction: float,
    n_samples: int,
    link: str,
    l1_reg: str | float,
    seed: int | None = None,
) -> ShapExplanationResult:
    """Compute one KernelSHAP result using the supplied prediction callable."""
    try:
        return _compute_shap_result(
            background,
            instance,
            _guard_prediction_fn(predict_fn),
            instance_prediction=instance_prediction,
            n_samples=n_samples,
            link=link,
            l1_reg=l1_reg,
            shap_seed=seed,
        )
    except _PredictionFunctionError as exc:
        raise exc.original from None


def _guard_prediction_fn(
    predict_fn: Callable[[np.ndarray], np.ndarray],
) -> Callable[[np.ndarray], np.ndarray]:
    """Mark callable failures so bootstrap handling cannot skip them."""

    def guarded(values: np.ndarray) -> np.ndarray:
        try:
            return predict_fn(values)
        except Exception as exc:
            raise _PredictionFunctionError(exc) from exc

    return guarded


def compute_confidence_intervals(  # noqa: PLR0913
    background: np.ndarray,
    instance: np.ndarray,
    predict_fn: Callable[[np.ndarray], np.ndarray],
    *,
    instance_prediction: float,
    n_samples: int,
    link: str,
    l1_reg: str | float,
    confidence: float,
    n_bootstrap: int = _DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int | None,
    deadline_check: Callable[[], float] | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Estimate KernelSHAP attribution bounds by seeded background resampling."""
    confidence_value = _validate_confidence(confidence)
    regularizer = _validate_l1_reg(l1_reg)
    if confidence_value == 1.0:
        return None, None

    background_array, instance_array = _validate_inputs(background, instance)
    sample_count = _positive_int(n_samples, "n_samples")
    bootstrap_count = _positive_int(n_bootstrap, "n_bootstrap")
    selected_link = _validate_link(link)
    prediction = _scalar_prediction(instance_prediction)
    _validate_allocation_budget(
        len(background_array),
        instance_array.size,
        sample_count,
    )
    rng = np.random.default_rng(seed)
    bootstrap_values: list[np.ndarray] = []

    for _ in range(bootstrap_count):
        if deadline_check is not None:
            deadline_check()
        indexes = rng.integers(0, len(background_array), size=len(background_array))
        sample = background_array[indexes]
        replicate_seed = int(rng.integers(0, 2**32 - 1))
        try:
            result = _compute_shap_result(
                sample,
                instance_array,
                _guard_prediction_fn(predict_fn),
                instance_prediction=prediction,
                n_samples=sample_count,
                link=selected_link,
                l1_reg=regularizer,
                shap_seed=replicate_seed,
            )
        except _PredictionFunctionError as exc:
            raise exc.original from None
        except np.linalg.LinAlgError:
            logger.debug("Skipping numerically degenerate SHAP bootstrap sample")
            continue
        bootstrap_values.append(result.values)

    if not bootstrap_values:
        logger.warning(
            "SHAP bootstrap produced no usable fits across %d replicate(s)",
            bootstrap_count,
        )
        msg = "SHAP bootstrap produced no usable fits"
        raise ValueError(msg)

    alpha = (1.0 - confidence_value) / 2.0
    values = np.asarray(bootstrap_values)
    lower = np.percentile(values, alpha * 100.0, axis=0)
    upper = np.percentile(values, (1.0 - alpha) * 100.0, axis=0)
    return lower.astype(float, copy=False), upper.astype(float, copy=False)
