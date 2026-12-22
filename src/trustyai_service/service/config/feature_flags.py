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
EXPLAINER_INDEX_MODES = ("scan", "index")
_DEFAULT_INDEX_MODE = "index"


def _index_mode() -> str:
    """Read the explainer read-path mode: ``scan`` or ``index``.

    ``scan`` reads storage the pre-index way, ``index`` serves from the
    index with the scan as an internal fallback. An unset variable uses the
    product default. A removed (``shadow``) or misspelled value fails safe to
    ``scan`` rather than silently enabling a mode the operator did not choose.
    """
    env = os.getenv(EXPLAINER_INDEX_ENV)
    if env is None:
        return _DEFAULT_INDEX_MODE
    normalized = env.strip().lower()
    if normalized in EXPLAINER_INDEX_MODES:
        return normalized
    if normalized == "shadow":
        logger.warning(
            "%s=shadow is no longer supported; using scan",
            EXPLAINER_INDEX_ENV,
        )
    else:
        logger.warning(
            "Ignoring unrecognized value %r for %s; using scan",
            env,
            EXPLAINER_INDEX_ENV,
        )
    return "scan"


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
