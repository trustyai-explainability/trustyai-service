"""Unified test factories for local explainer endpoints (LIME, SHAP, etc.).

Local explainer endpoints differ from global ones:
- Request key is ``predictionId`` (instance lookup), not ``modelId``
- Storage is loaded through ``service.data.local_explanation``'s global-storage
  accessor
- Error paths include a 400 for unknown predictionId (not present in global)

For global explainer factories (PDP, global LIME) see
``tests/endpoints/explainers/global/factory.py`` (not yet created — no global
explainer has a real implementation).

All local explainer endpoints share:
- POST /explainers/local/{explainer} — compute explanation for a stored prediction
- ``service.data.local_explanation.get_global_storage_interface`` (patch the
  loader boundary directly)
- An availability flag (e.g. ``_LIME_AVAILABLE``) checked at handler entry

Patch targets for every factory function (the algorithm module is selected from
the endpoint path):
- ``{DATA_MODULE}.get_global_storage_interface``  — direct local-data storage
- ``{LIME_MODULE|SHAP_MODULE}.{_LIME_AVAILABLE|_SHAP_AVAILABLE}``  — availability guard
- No ModelData patch is required; local data loading bypasses that lifecycle.
"""

from collections.abc import Callable
from http import HTTPStatus
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
from fastapi.testclient import TestClient

LIME_MODULE = "trustyai_service.endpoints.explainers.local_lime"
SHAP_MODULE = "trustyai_service.endpoints.explainers.local_shap"
DATA_MODULE = "trustyai_service.service.data.local_explanation"


def _make_storage_mocks(
    pred_id: str,
    feature_names: list[str],
    n_organic_rows: int = 30,
) -> MagicMock:
    """Provide bounded input and metadata records without stored outputs."""
    rng = np.random.default_rng(0)
    n_features = len(feature_names)

    # Metadata: one target row followed by organic rows.
    metadata = np.array(
        [[pred_id, "2025-01-01T00:00:00", 1.0, []]]
        + [
            [f"organic-{index}", "2025-01-01T00:00:00", 1.0, []]
            for index in range(n_organic_rows)
        ],
        dtype="O",
    )
    input_row = rng.standard_normal((1, n_features))
    mock_si = MagicMock()
    mock_si.dataset_exists = AsyncMock(
        side_effect=lambda name: name.endswith(("_inputs", "_metadata"))
    )
    input_rows = np.vstack(
        [input_row, rng.standard_normal((n_organic_rows, n_features))]
    )

    def read_data(
        name: str, start_row: int = 0, n_rows: int | None = None
    ) -> np.ndarray:
        """Return the requested bounded storage slice."""
        end = None if n_rows is None else start_row + n_rows
        if name.endswith("_metadata"):
            return metadata[start_row:end]
        if name.endswith("_inputs"):
            return input_rows[start_row:end]
        msg = "local explanation fixtures must not read stored outputs"
        raise AssertionError(msg)

    mock_si.read_data = AsyncMock(side_effect=read_data)
    mock_si.get_aliased_column_names = AsyncMock(return_value=feature_names)

    mock_si.dataset_rows = AsyncMock(return_value=n_organic_rows + 1)

    return mock_si


def make_explainer_unavailable_test(
    explainer_name: str,
    availability_flag: str,
    endpoint_path: str,
    client: TestClient,
    request_payload: dict[str, Any],
) -> Callable[[], None]:
    """503 when the explainer package is not installed.

    Args:
        explainer_name: Human-readable name for assertion messages.
        availability_flag: Full dotted path to the availability bool, e.g.
            ``"trustyai_service.endpoints.explainers.local_lime._LIME_AVAILABLE"``.
        endpoint_path: HTTP path, e.g. ``"/explainers/local/lime"``.
        client: ``TestClient`` wired to the explainer router.
        request_payload: Valid JSON body for the POST request.

    """

    @patch(availability_flag, new=False)
    def test_impl() -> None:
        response = client.post(endpoint_path, json=request_payload)
        assert response.status_code == HTTPStatus.SERVICE_UNAVAILABLE, (
            f"{explainer_name}: expected 503, got {response.status_code}: {response.text}"
        )
        detail = response.json()["detail"]
        assert detail["code"] == "dependency_unavailable", (
            f"{explainer_name}: expected dependency_unavailable code"
        )

    return test_impl


def make_compute_endpoint_test(
    explainer_name: str,
    endpoint_path: str,
    client: TestClient,
    request_payload: dict[str, Any],
    expected_response_keys: list[str],
    feature_names: list[str],
    compute_thread_return: object,
    availability_flag: str,
    pred_id: str = "pred-123",
) -> Callable[[], None]:
    """200 contract test: valid request returns all expected response keys.

    The explainer computation (LIME/SHAP) is bypassed by patching
    ``run_local_worker`` to return ``compute_thread_return`` directly.  This
    helper is for endpoint response-contract tests only; real-model tests must
    exercise the provider through a fake KServe HTTP server and must not use
    this bypass.

    Args:
        explainer_name: Human-readable name for assertion messages.
        endpoint_path: HTTP path, e.g. ``"/explainers/local/lime"``.
        client: ``TestClient`` wired to the explainer router.
        request_payload: Valid JSON body (must use the same ``predictionId``
            as ``pred_id``).
        expected_response_keys: Top-level keys that must appear in the 200
            response JSON (e.g. ``["prediction_id", "model", "attributions"]``).
        feature_names: Input feature column names used to build mock storage.
        compute_thread_return: Return value from mocked ``run_local_worker``;
            it must match the current handler's worker-result contract.
        availability_flag: Full dotted path to the availability bool, e.g.
            ``"trustyai_service.endpoints.explainers.local_lime._LIME_AVAILABLE"``.
            Patched to ``True`` so the guard passes.
        pred_id: Prediction ID stored in mock metadata; must match the
            ``predictionId`` field in ``request_payload``.

    """
    module = SHAP_MODULE if endpoint_path.endswith("/shap") else LIME_MODULE

    @patch(availability_flag, new=True)
    def test_impl() -> None:
        mock_si = _make_storage_mocks(pred_id, feature_names)
        with (
            patch(f"{module}.run_local_worker", new_callable=AsyncMock) as mock_worker,
            patch(f"{DATA_MODULE}.get_global_storage_interface") as mock_global,
        ):
            mock_global.return_value = mock_si
            mock_worker.return_value = compute_thread_return
            response = client.post(endpoint_path, json=request_payload)

        assert response.status_code == HTTPStatus.OK, (
            f"{explainer_name}: expected 200, got {response.status_code}: {response.text}"
        )
        data = response.json()
        for key in expected_response_keys:
            assert key in data, (
                f"{explainer_name}: missing key '{key}' in response. Got: {list(data.keys())}"
            )

    return test_impl
