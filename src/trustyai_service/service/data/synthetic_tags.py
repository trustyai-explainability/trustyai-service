"""Shared synthetic-row detection for storage backends, loaders, and metrics.

One grammar, one definition: a row is synthetic when any tag in its (possibly
nested) tag cell is exactly ``_trustyai_synthetic`` or the legacy
``synthetic`` tag. No comma splitting; a plain string cell must equal a tag.
Missing or unreadable tags count as organic, matching the pre-index behavior.
"""

from __future__ import annotations

import numpy as np

from trustyai_service.service.constants import SYNTHETIC_TAG

LEGACY_SYNTHETIC_TAG = "synthetic"
SYNTHETIC_TAGS = frozenset({SYNTHETIC_TAG, LEGACY_SYNTHETIC_TAG})


def iter_tag_values(value: object) -> list[object]:
    """Flatten list-like tag storage values into scalar tags."""
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple, set)):
        values: list[object] = []
        for item in value:
            values.extend(iter_tag_values(item))
        return values
    return [] if value is None else [value]


def decode_tag_value(value: object) -> str:
    """Decode a stored tag scalar into text."""
    if isinstance(value, (bytes, np.bytes_)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray) and value.ndim == 0:
        return decode_tag_value(value.item())
    return str(value)


def is_synthetic_tag(value: object) -> bool:
    """Return whether a stored tag cell marks a row as synthetic."""
    return any(
        decode_tag_value(tag) in SYNTHETIC_TAGS for tag in iter_tag_values(value)
    )
