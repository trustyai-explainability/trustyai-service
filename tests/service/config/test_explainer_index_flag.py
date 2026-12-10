"""Tests for the explainer read-path mode flag."""

from __future__ import annotations

import pytest

from trustyai_service.service.config import feature_flags


@pytest.mark.parametrize(
    ("env_value", "expected"),
    [
        ("scan", "scan"),
        ("shadow", "shadow"),
        ("index", "index"),
        ("  INDEX  ", "index"),
        ("nonsense", "index"),
        (None, "index"),
    ],
)
def test_index_mode_parsing(
    monkeypatch: pytest.MonkeyPatch, env_value: str | None, expected: str
) -> None:
    """Only documented modes are accepted; anything else falls back to the default."""
    if env_value is None:
        monkeypatch.delenv(feature_flags.EXPLAINER_INDEX_ENV, raising=False)
    else:
        monkeypatch.setenv(feature_flags.EXPLAINER_INDEX_ENV, env_value)
    assert feature_flags._index_mode() == expected
