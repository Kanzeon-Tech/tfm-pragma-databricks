"""Coleta o ambiente de execução da task de GPU e registra como artefato MLflow.

Resolve itens [VALIDAR] do design: GPU/VRAM, versão de torch/CUDA, se flash-attn
é importável, e a precisão que o pragmatiq vai usar. Roda dentro da task de GPU
(AI Runtime); o run MLflow já existe (criado pelo ai_runtime_task), então usamos
a run ativa em vez de abrir uma nova.
"""

from __future__ import annotations

import json
import platform
from typing import Any


def collect() -> dict[str, Any]:
    """Monta o snapshot de ambiente. Importa torch de forma tardia: se faltar,
    o erro fica no campo em vez de derrubar o import do módulo."""
    report: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
    }

    try:
        import torch

        report["torch"] = torch.__version__
        report["torch_cuda_build"] = torch.version.cuda
        report["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            report["gpu_name"] = props.name
            report["gpu_vram_gb"] = round(props.total_memory / 1e9, 2)
            report["gpu_capability"] = f"{props.major}.{props.minor}"
            # bf16 é suportado a partir de capability 8.0 (Ampere+)
            report["bf16_supported"] = props.major >= 8
    except ImportError as exc:
        report["torch_error"] = f"torch indisponível: {exc}"

    # flash-attn é opcional; só registramos se importa.
    try:
        import flash_attn

        report["flash_attn"] = getattr(flash_attn, "__version__", "importável")
    except ImportError:
        report["flash_attn"] = None

    # pragmatiq: versão instalada (confirma que o extra [train] chegou).
    try:
        from importlib.metadata import version

        report["pragmatiq"] = version("pragmatiq")
    except Exception as exc:  # noqa: BLE001 - só registra, não deve derrubar o report
        report["pragmatiq_error"] = str(exc)

    return report


def main() -> None:
    report = collect()
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)

    # Registra como artefato e params no run MLflow ativo (criado pelo ai_runtime_task).
    try:
        import mlflow

        for key, value in report.items():
            # params do MLflow só aceitam escalares; serializa o resto.
            mlflow.log_param(
                key, value if isinstance(value, (str, int, float, bool)) else json.dumps(value)
            )
        mlflow.log_text(text, "env_report.json")
        print("env_report registrado no MLflow")
    except Exception as exc:  # noqa: BLE001 - logar no MLflow é best-effort
        print(f"AVISO: não consegui registrar no MLflow: {exc}")


if __name__ == "__main__":
    main()
