"""Lê um run do pragmatiq e resume as medições da W3/W4.

Fontes dentro de runs/<name>/:
  - metrics.jsonl: step, loss, mlm_acc, tokens_per_sec, tokens_per_sec_window, gpu_mem_gb
  - run.yaml: config resolvida (model_size, dim, token_budget, seed, ...)
  - checkpoints/last.pt: pesos, usados para contar n_params exato (o pragmatiq não
    grava a contagem de params em lugar nenhum do run).

Uso:
  python -m poc.measure <run_dir>            # imprime JSON + tabela markdown
  from poc.measure import summarize           # uso programático
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any


def _read_metrics(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "metrics.jsonl"
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _read_run_yaml(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "run.yaml"
    if not path.exists():
        return {}
    try:
        import yaml

        return yaml.safe_load(path.read_text()) or {}
    except Exception:  # noqa: BLE001 - fallback sem yaml
        cfg: dict[str, Any] = {}
        for line in path.read_text().splitlines():
            if ":" in line:
                k, _, v = line.partition(":")
                cfg[k.strip()] = v.strip()
        return cfg


def count_params(checkpoint_path: Path) -> int | None:
    """Conta parâmetros somando numel dos tensores do state_dict do checkpoint."""
    if not checkpoint_path.exists():
        return None
    try:
        import torch

        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except Exception:  # noqa: BLE001 - checkpoint ilegível
        return None

    state = ckpt
    for key in ("model", "model_state_dict", "state_dict"):
        if isinstance(state, dict) and key in state:
            state = state[key]
            break

    total = 0
    found = False
    if isinstance(state, dict):
        for value in state.values():
            if hasattr(value, "numel"):
                total += int(value.numel())
                found = True
    return total if found else None


def summarize(run_dir: str | Path) -> dict[str, Any]:
    run_dir = Path(run_dir)
    metrics = _read_metrics(run_dir)
    cfg = _read_run_yaml(run_dir)

    out: dict[str, Any] = {
        "run_dir": str(run_dir),
        "model_size": cfg.get("model_size"),
        "dim": cfg.get("dim"),
        "token_budget": cfg.get("token_budget"),
        "grad_accum_steps": cfg.get("grad_accum_steps"),
        "seed": cfg.get("seed"),
        "deterministic": cfg.get("deterministic"),
        "max_steps": cfg.get("max_steps"),
    }

    n_params = count_params(run_dir / "checkpoints" / "last.pt")
    out["n_params"] = n_params

    if metrics:
        steps = [m.get("step") for m in metrics if "step" in m]
        tps = [m["tokens_per_sec_window"] for m in metrics if "tokens_per_sec_window" in m]
        vram = [m["gpu_mem_gb"] for m in metrics if "gpu_mem_gb" in m]
        losses = [m["loss"] for m in metrics if "loss" in m]
        # Throughput estável: mediana da 2ª metade (descarta o aquecimento inicial).
        tps_stable = tps[len(tps) // 2 :] or tps
        out["steps_logged"] = len(metrics)
        out["last_step"] = steps[-1] if steps else None
        out["tokens_per_sec_stable_median"] = (
            round(statistics.median(tps_stable), 1) if tps_stable else None
        )
        out["tokens_per_sec_max"] = round(max(tps), 1) if tps else None
        out["vram_peak_gb"] = round(max(vram), 3) if vram else None
        out["loss_first"] = round(losses[0], 4) if losses else None
        out["loss_last"] = round(losses[-1], 4) if losses else None

    return out


def to_markdown(summary: dict[str, Any]) -> str:
    rows = [
        ("model_size", summary.get("model_size")),
        ("n_params", f"{summary['n_params']:,}" if summary.get("n_params") else "?"),
        ("dim", summary.get("dim")),
        ("token_budget", summary.get("token_budget")),
        ("grad_accum_steps", summary.get("grad_accum_steps")),
        ("seed", summary.get("seed")),
        ("steps logados", summary.get("steps_logged")),
        ("tokens/s (mediana estável)", summary.get("tokens_per_sec_stable_median")),
        ("tokens/s (máx)", summary.get("tokens_per_sec_max")),
        ("pico VRAM (GB)", summary.get("vram_peak_gb")),
        ("loss (primeiro→último)", f"{summary.get('loss_first')} → {summary.get('loss_last')}"),
    ]
    lines = ["| métrica | valor |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in rows]
    return "\n".join(lines)


def arm_record(run_dir: str | Path, arm: str, flash_disabled: str) -> dict[str, Any]:
    """Resumo de um arm da W4 (campos planos para a tabela comparativa)."""
    s = summarize(run_dir)
    return {
        "arm": arm,
        "status": "OK",
        "flash_disabled": flash_disabled,
        "model_size": s.get("model_size"),
        "token_budget": s.get("token_budget"),
        "grad_accum_steps": s.get("grad_accum_steps"),
        "deterministic": s.get("deterministic"),
        "tokens_per_sec_stable_median": s.get("tokens_per_sec_stable_median"),
        "vram_peak_gb": s.get("vram_peak_gb"),
        "loss_last": s.get("loss_last"),
    }


def main() -> None:
    import sys

    # Modo arm (W4): --arm <run_dir> <arm> <flash_disabled> -> imprime 1 linha JSON.
    if len(sys.argv) >= 5 and sys.argv[1] == "--arm":
        print(json.dumps(arm_record(sys.argv[2], sys.argv[3], sys.argv[4])))
        return

    if len(sys.argv) < 2:
        print(
            "uso: python -m poc.measure <run_dir> | --arm <run_dir> <arm> <flash>", file=sys.stderr
        )
        raise SystemExit(2)
    summary = summarize(sys.argv[1])
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print()
    print(to_markdown(summary))


if __name__ == "__main__":
    main()
