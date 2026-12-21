#!/usr/bin/env bash
# W0 — hello-world de GPU. Prova que a A10 provisiona e mede o ambiente básico
# (nome/VRAM da GPU, torch, CUDA) que hoje são itens [VALIDAR] no design.
set -euo pipefail

python - <<'PY'
import platform
import torch

print("python:", platform.python_version())
print("torch:", torch.__version__)
print("cuda_available:", torch.cuda.is_available())
print("torch_cuda_build:", torch.version.cuda)

if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print("gpu_name:", props.name)
    print("gpu_vram_gb:", round(props.total_memory / 1e9, 2))
    print("gpu_capability:", f"{props.major}.{props.minor}")
else:
    print("AVISO: nenhuma GPU visivel — verificar provisionamento do AI Runtime")
PY
