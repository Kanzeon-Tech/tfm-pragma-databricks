#!/usr/bin/env bash
# W2 — smoke test. Roda o quickstart do pragmatiq (escala mínima) dentro do
# volume UC (output persiste; compute é efêmero). Mede tempo e pico de VRAM.
set -euo pipefail

cd "$CODE_SOURCE_PATH"

# Caminho do volume resolvido em runtime (sem hardcode do prefixo do usuário).
VOL="$(python -m poc.volume_path)"
WORKDIR="$VOL/w2_smoke"
mkdir -p "$WORKDIR"
echo "volume: $VOL"
echo "workdir: $WORKDIR"

# Amostra o pico de VRAM com nvidia-smi em background (a cada 2s) enquanto o
# quickstart roda em subprocesso. A instrumentação é best-effort: se nvidia-smi
# falhar, o smoke test NÃO deve cair por isso (|| true nos pontos frágeis).
PEAK_FILE="$WORKDIR/vram_peak_mib.txt"
echo 0 > "$PEAK_FILE"
(
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    cur=$(cat "$PEAK_FILE" 2>/dev/null || echo 0)
    if [ -n "$used" ] && [ "$used" -eq "$used" ] 2>/dev/null && [ "$used" -gt "${cur:-0}" ]; then
      echo "$used" > "$PEAK_FILE"
    fi
    sleep 2
  done
) &
SAMPLER_PID=$!
trap 'kill $SAMPLER_PID 2>/dev/null || true' EXIT

# O quickstart escreve data/ e runs/ relativo ao cwd -> dentro do volume.
cd "$WORKDIR"
echo "=== pragmatiq quickstart (n-users 2000, max-steps 80) ==="
START=$(date +%s)
pragmatiq quickstart --n-users 2000 --max-steps 80
END=$(date +%s)

kill $SAMPLER_PID 2>/dev/null || true
PEAK=$(cat "$PEAK_FILE" 2>/dev/null || echo "?")

echo
echo "=== smoke summary ==="
echo "wall_clock_s: $((END - START))"
echo "vram_peak_mib: $PEAK"
echo "workdir: $WORKDIR"
echo "runs tree:"
ls -R "$WORKDIR/runs" 2>/dev/null | head -40 || echo "(sem runs/)"
