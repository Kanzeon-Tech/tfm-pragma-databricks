#!/usr/bin/env bash
# W2 — smoke test. Roda o quickstart do pragmatiq (escala mínima) em DISCO LOCAL
# efêmero (o LMDB usado pelo pragmatiq faz mmap, e mmap sobre o FUSE do volume UC
# gera SIGBUS/Bus error — ver docs/waves/w2_smoke.md). Ao fim, copia runs/ e as
# medições para o volume UC, que persiste.
set -euo pipefail

cd "$CODE_SOURCE_PATH"

VOL="$(python -m poc.volume_path)"
DEST="$VOL/w2_smoke"
mkdir -p "$DEST"
echo "volume (persistente): $VOL"

# Disco local real (não-FUSE) para o trabalho do LMDB. Preferir /local_disk0 se existir.
if [ -d /local_disk0 ] && [ -w /local_disk0 ]; then
  LOCAL_BASE=/local_disk0
else
  LOCAL_BASE=/tmp
fi
WORKDIR="$LOCAL_BASE/pragma_w2"
mkdir -p "$WORKDIR"
echo "workdir (local efêmero): $WORKDIR"
echo "=== disco disponível ==="; df -h "$WORKDIR" | tail -1

# Amostra o pico de VRAM com nvidia-smi em background (best-effort; não derruba o run).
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

# Persiste no volume só o que precisa sobreviver (runs/ e o pico de VRAM).
echo "=== copiando artefatos para o volume ==="
if [ -d "$WORKDIR/runs" ]; then cp -r "$WORKDIR/runs" "$DEST/"; fi
cp "$PEAK_FILE" "$DEST/" 2>/dev/null || true
echo "persistido em: $DEST"
ls -R "$DEST/runs" 2>/dev/null | head -40 || echo "(sem runs/)"
