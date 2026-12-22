"""Testes do parsing de métricas (poc.measure), sem depender de GPU/torch."""

from __future__ import annotations

import json
from pathlib import Path

from poc.measure import summarize, to_markdown

# Schema real observado no run da W2 (campos do metrics.jsonl do pragmatiq).
_METRICS = [
    {"step": 1, "loss": 7.42, "mlm_acc": 0.0, "tokens_per_sec_window": 1700.0, "gpu_mem_gb": 0.11},
    {
        "step": 10,
        "loss": 7.35,
        "mlm_acc": 0.0,
        "tokens_per_sec_window": 99000.0,
        "gpu_mem_gb": 0.14,
    },
    {
        "step": 20,
        "loss": 7.19,
        "mlm_acc": 0.01,
        "tokens_per_sec_window": 134000.0,
        "gpu_mem_gb": 0.14,
    },
    {
        "step": 30,
        "loss": 6.98,
        "mlm_acc": 0.01,
        "tokens_per_sec_window": 120000.0,
        "gpu_mem_gb": 0.20,
    },
]


def _make_run(tmp_path: Path) -> Path:
    run = tmp_path / "run"
    run.mkdir()
    (run / "metrics.jsonl").write_text("\n".join(json.dumps(m) for m in _METRICS))
    (run / "run.yaml").write_text(
        "model_size: small\n"
        "dim: 192\n"
        "token_budget: 16384\n"
        "grad_accum_steps: 1\n"
        "seed: 0\n"
        "max_steps: 150\n"
    )
    return run


def test_summarize_reads_metrics_and_config(tmp_path: Path) -> None:
    s = summarize(_make_run(tmp_path))
    assert s["model_size"] == "small"
    assert s["token_budget"] in (16384, "16384")
    assert s["steps_logged"] == 4
    assert s["last_step"] == 30
    assert s["loss_first"] == 7.42
    assert s["loss_last"] == 6.98
    # pico de VRAM = máximo observado
    assert s["vram_peak_gb"] == 0.2
    # throughput estável = mediana da 2ª metade (descarta o aquecimento)
    assert s["tokens_per_sec_stable_median"] == 127000.0
    # sem checkpoint, n_params é None (não inventa)
    assert s["n_params"] is None


def test_summarize_tolerates_missing_files(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    s = summarize(empty)
    assert s["n_params"] is None
    assert "steps_logged" not in s  # sem metrics, não inventa campos


def test_to_markdown_renders(tmp_path: Path) -> None:
    md = to_markdown(summarize(_make_run(tmp_path)))
    assert "| métrica | valor |" in md
    assert "model_size" in md
