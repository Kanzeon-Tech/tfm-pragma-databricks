#!/usr/bin/env bash
# W1 — preparo. Instala pragmatiq, roda `pragmatiq info` e o env_report.py
# (snapshot de ambiente registrado no MLflow). Confirma que pragmatiq[train]
# instala sob a rede restrita do serverless.
set -euo pipefail

echo "=== pragmatiq info ==="
pragmatiq info

echo
echo "=== env report ==="
cd "$CODE_SOURCE_PATH"
python -m poc.env_report
