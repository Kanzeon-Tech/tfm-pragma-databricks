"""Testes do gerador de config de arm (poc.make_config)."""

from __future__ import annotations

from pathlib import Path

import pytest

from poc.make_config import _coerce, make_config

pytest.importorskip("yaml")


def test_coerce_types() -> None:
    assert _coerce("true") is True
    assert _coerce("false") is False
    assert _coerce("16384") == 16384
    assert _coerce("0.5") == 0.5
    assert _coerce("small") == "small"


def test_make_config_overrides(tmp_path: Path) -> None:
    base = tmp_path / "base.yaml"
    base.write_text("max_steps: 100\ntoken_budget: 16384\ndeterministic: false\nseed: 0\n")
    cfg = make_config(base, {"token_budget": 8192, "deterministic": True})
    assert cfg["token_budget"] == 8192
    assert cfg["deterministic"] is True
    assert cfg["max_steps"] == 100  # inalterado
    assert cfg["seed"] == 0
