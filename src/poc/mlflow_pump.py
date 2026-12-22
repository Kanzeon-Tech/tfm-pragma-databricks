"""Espelha o progresso de um treino do pragmatiq para o MLflow, em tempo real.

O pragmatiq grava `runs/<name>/metrics.jsonl` a cada `log_every` steps (step,
loss, mlm_acc, tok/s). Métricas MLflow fazem flush contínuo, então espelhar o
jsonl para o MLflow deixa o progresso visível DURANTE o treino (via scripts/
watch_run.sh), não só no fim quando o chunk de stdout é escrito.

Uso (em background, ao lado do `pragmatiq pretrain`):
    python -m poc.mlflow_pump <metrics_jsonl_path> &
    PUMP=$!
    pragmatiq pretrain ...
    kill $PUMP

Também amostra o pico de VRAM via torch e loga como métrica periódica.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path


def _log_vram(mlflow, step: int) -> None:
    try:
        import torch

        if torch.cuda.is_available():
            peak_gib = torch.cuda.max_memory_allocated() / (1024**3)
            mlflow.log_metric("vram_peak_gib", round(peak_gib, 3), step=step)
    except Exception:  # noqa: BLE001 - best-effort
        pass


def pump(metrics_path: str, poll_s: float = 5.0) -> None:
    """Segue o metrics.jsonl e espelha cada linha nova como métricas MLflow.

    Encerra quando o processo for morto (kill). Tolera o arquivo ainda não existir
    no começo (o pragmatiq cria quando o treino arranca).
    """
    try:
        import mlflow
    except ImportError:
        print("mlflow indisponível; pump desativado", file=sys.stderr)
        return

    path = Path(metrics_path)
    seen = 0
    last_step = 0
    numeric = (int, float)

    while True:
        if path.exists():
            lines = path.read_text().splitlines()
            for line in lines[seen:]:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                step = int(rec.get("step", last_step))
                last_step = step
                for key, value in rec.items():
                    if key != "step" and isinstance(value, numeric):
                        mlflow.log_metric(key, float(value), step=step)
                mlflow.set_tag("poc.progress", f"step={step} loss={rec.get('loss')}")
                _log_vram(mlflow, step)
            seen = len(lines)
        time.sleep(poll_s)


def main() -> None:
    if len(sys.argv) < 2:
        print("uso: python -m poc.mlflow_pump <metrics_jsonl_path> [poll_s]", file=sys.stderr)
        raise SystemExit(2)
    metrics_path = sys.argv[1]
    poll_s = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
    pump(metrics_path, poll_s)


if __name__ == "__main__":
    main()
