"""Testes do comparador de curvas de loss (poc.compare_runs)."""

from __future__ import annotations

import json
from pathlib import Path

from poc.compare_runs import compare


def _write_run(d: Path, losses: dict[int, float]) -> Path:
    d.mkdir(parents=True)
    lines = [json.dumps({"step": s, "loss": v}) for s, v in losses.items()]
    (d / "metrics.jsonl").write_text("\n".join(lines))
    return d


def test_bit_exact_when_identical(tmp_path: Path) -> None:
    a = _write_run(tmp_path / "a", {50: 5.0, 60: 4.5, 70: 4.0})
    b = _write_run(tmp_path / "b", {50: 5.0, 60: 4.5, 70: 4.0})
    r = compare(a, b)
    assert r["max_abs_loss_diff"] == 0.0
    assert r["bit_exact"] is True
    assert r["within_1e-3"] is True


def test_within_tolerance(tmp_path: Path) -> None:
    a = _write_run(tmp_path / "a", {50: 5.0000, 60: 4.5000})
    b = _write_run(tmp_path / "b", {50: 5.0005, 60: 4.4998})
    r = compare(a, b)
    assert r["bit_exact"] is False
    assert r["within_1e-3"] is True


def test_only_common_steps(tmp_path: Path) -> None:
    a = _write_run(tmp_path / "a", {10: 6.0, 50: 5.0, 60: 4.5})
    b = _write_run(tmp_path / "b", {50: 5.0, 60: 4.5, 99: 3.9})
    r = compare(a, b)
    assert r["common_steps"] == [50, 60]
