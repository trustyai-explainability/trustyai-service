"""Feature flags controlling endpoint availability.

Disabled endpoints are excluded from the FastAPI router registry at startup.
Each flag can be overridden at deployment time via the environment variable
``TRUSTYAI_ENABLE_<FLAG_NAME>`` (upper-cased), e.g.
``TRUSTYAI_ENABLE_DRIFT=false`` disables the entire drift group.

``ENDPOINTS`` is evaluated once at import time. Environment variable changes
after process start have no effect. Tests should ``patch.dict`` the
``ENDPOINTS`` dict directly rather than mutating ``os.environ``.
"""

import logging
import os

logger = logging.getLogger(__name__)

_TRUTHY = frozenset({"1", "true", "yes", "on", "enabled"})
_FALSY = frozenset({"0", "false", "no", "off", "disabled"})


def _flag(name: str, *, default: bool) -> bool:
    env = os.getenv(f"TRUSTYAI_ENABLE_{name.upper()}")
    if env is not None:
        normalized = env.strip().lower()
        if normalized in _TRUTHY:
            return True
        if normalized in _FALSY:
            return False
        logger.warning(
            "Ignoring unrecognized value %r for TRUSTYAI_ENABLE_%s; using default %s",
            env,
            name.upper(),
            default,
        )
    return default


EXPLAINER_INDEX_ENV = "TRUSTYAI_EXPLAINER_INDEX"
EXPLAINER_INDEX_MODES = ("scan", "shadow", "index")
_DEFAULT_INDEX_MODE = "index"


def _index_mode() -> str:
    """Read the explainer read-path mode: ``scan``, ``shadow`` or ``index``.

    ``scan`` reads storage the pre-index way, ``shadow`` reads the index and also
    runs the scan to compare, ``index`` trusts the index. ``index`` is the default
    once shadow traffic has been clean for a release. Unknown values fall back
    to the default with a warning rather than failing the service at import time.
    """
    env = os.getenv(EXPLAINER_INDEX_ENV)
    if env is None:
        return _DEFAULT_INDEX_MODE
    normalized = env.strip().lower()
    if normalized in EXPLAINER_INDEX_MODES:
        return normalized
    logger.warning(
        "Ignoring unrecognized value %r for %s; using %s",
        env,
        EXPLAINER_INDEX_ENV,
        _DEFAULT_INDEX_MODE,
    )
    return _DEFAULT_INDEX_MODE


# Read-path mode is evaluated once at import, like the endpoint flags.
EXPLAINER_INDEX_MODE: str = _index_mode()

ENDPOINTS: dict[str, bool] = {
    "fairness": _flag("fairness", default=True),
    "fairness_spd": _flag("fairness_spd", default=True),
    "fairness_dir": _flag("fairness_dir", default=True),
    "drift": _flag("drift", default=True),
    "drift_ks_test": _flag("drift_ks_test", default=True),
    "drift_jensen_shannon": _flag("drift_jensen_shannon", default=True),
    "drift_compare_means": _flag("drift_compare_means", default=True),
    "drift_mmd": _flag("drift_mmd", default=True),
    # Explainers default to disabled: experimental, computationally expensive
    "explainer": _flag("explainer", default=False),
    "explainer_local": _flag("explainer_local", default=False),
    "explainer_global": _flag("explainer_global", default=False),
}
