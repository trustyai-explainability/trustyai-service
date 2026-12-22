"""Validation shared by metadata scans and the derived explainer index.

The index must never make an invalid metadata row addressable. Both the
authoritative scan path and index construction use these helpers so they agree
on which rows are usable.
"""

from __future__ import annotations

import numpy as np

from trustyai_service.service.constants import METADATA_TIMESTAMP_COL


class MetadataRowError(ValueError):
    """A stored metadata row cannot be interpreted safely."""


def decode_metadata_id(value: object) -> str:
    """Decode and validate one stored metadata prediction ID."""
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
    if value is None:
        msg = "Stored metadata contains an invalid prediction ID"
        raise MetadataRowError(msg)
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        msg = "Stored metadata contains an invalid prediction ID"
        raise MetadataRowError(msg)
    if isinstance(value, (bytes, np.bytes_)):
        try:
            decoded = bytes(value).decode("utf-8")
        except UnicodeDecodeError as exc:
            msg = "Stored text metadata is not valid UTF-8"
            raise MetadataRowError(msg) from exc
    else:
        decoded = str(value)
    if not decoded.strip():
        msg = "Stored metadata contains an invalid prediction ID"
        raise MetadataRowError(msg)
    return decoded


def validate_metadata_row(row: np.ndarray) -> None:
    """Require the shared metadata columns before interpreting a row."""
    if row.shape[0] <= METADATA_TIMESTAMP_COL:
        msg = "Stored metadata is missing required columns"
        raise MetadataRowError(msg)
