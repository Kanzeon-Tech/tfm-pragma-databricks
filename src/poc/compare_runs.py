"""Compara as curvas de loss de dois runs do pragmatiq (W5: resume vs contínuo).

Usado para verificar que um treino interrompido+retomado reproduz o contínuo. Em fp32
determinístico o README promete bit-exato; em bf16, ~1e-3. Reporta a diferença máxima
de loss nos steps em comum.

Uso: python -m poc.compare_runs <run_a_dir> <run_b_dir>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def _loss_by_step(run_dir: str | Path) -> dict[int, float]:
    path = Path(run_dir) / "metrics.jsonl"
    out: dict[int, float] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "step" in rec and "loss" in rec:
            out[int(rec["step"])] = float(rec["loss"])
    return out


def compare(run_a: str | Path, run_b: str | Path) -> dict[str, Any]:
    a = _loss_by_step(run_a)
    b = _loss_by_step(run_b)
    common = sorted(set(a) & set(b))
    diffs = {s: abs(a[s] - b[s]) for s in common}
    max_diff = max(diffs.values()) if diffs else None
    return {
        "common_steps": common,
        "max_abs_loss_diff": max_diff,
        "bit_exact": (max_diff == 0.0) if max_diff is not None else None,
        "within_1e-3": (max_diff <= 1e-3) if max_diff is not None else None,
        "loss_a": {s: a[s] for s in common},
        "loss_b": {s: b[s] for s in common},
    }


def main() -> None:
    if len(sys.argv) < 3:
        print("uso: python -m poc.compare_runs <run_a_dir> <run_b_dir>", file=sys.stderr)
        raise SystemExit(2)
    result = compare(sys.argv[1], sys.argv[2])
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
