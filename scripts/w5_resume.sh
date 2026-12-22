#!/usr/bin/env bash
# W5 — checkpoint e resume. UMA task, UM compute. Prova que um treino interrompido e
# retomado com --resume auto reproduz o contínuo (bit-exato em fp32 determinístico).
#
# 1) treino CONTÍNUO de referência (100 steps) -> runs/w5_cont
# 2) treino INTERROMPIDO: inicia, mata após o checkpoint existir, retoma com --resume auto
#    -> runs/w5_resume
# 3) compara as curvas de loss nos steps em comum (compare_runs)
#
# FUSE: trabalho em disco local; só artefatos finais copiados ao volume (cp, sem append).
set -euo pipefail

cd "$CODE_SOURCE_PATH"
CODE="$PWD"
VOL="$(python -m poc.volume_path)"
CFG="$CODE/poc/configs/pretrain.w5.yaml"
DEST="$VOL/w5_resume"; mkdir -p "$DEST"

DATA_SRC="$VOL/w3_data/tokenized"
LOCAL_BASE=/local_disk0; [ -d "$LOCAL_BASE" ] && [ -w "$LOCAL_BASE" ] || LOCAL_BASE=/tmp
WORK="$LOCAL_BASE/pragma_w5"
rm -rf "$WORK"; mkdir -p "$WORK"
[ -d "$DATA_SRC" ] || { echo "ERRO: faltam dados em $DATA_SRC (rode w3_baseline)"; exit 2; }
cp -r "$DATA_SRC" "$WORK/tokenized"
cd "$WORK"

# --- 1) run contínuo de referência ---
echo "=== [cont] treino contínuo de referência (100 steps) ==="
pragmatiq pretrain tokenized --name w5_cont --model-size small --config "$CFG"

# --- 2) run interrompido ---
echo "=== [resume] fase 1: inicia e interrompe após o checkpoint ==="
pragmatiq pretrain tokenized --name w5_resume --model-size small --config "$CFG" &
PID=$!
CKPT="runs/w5_resume/checkpoints/last.pt"
# espera o primeiro checkpoint aparecer (ou o processo morrer sozinho)
for _ in $(seq 1 120); do
  if [ -f "$CKPT" ]; then
    # garante que não estamos interrompendo logo no step 0: espera alguns steps logados
    steps=$(wc -l < runs/w5_resume/metrics.jsonl 2>/dev/null || echo 0)
    if [ "$steps" -ge 4 ]; then break; fi
  fi
  if ! kill -0 "$PID" 2>/dev/null; then echo "processo terminou antes de interromper"; break; fi
  sleep 1
done
if kill -0 "$PID" 2>/dev/null; then
  echo "=== [resume] INTERROMPENDO (kill) com checkpoint presente ==="
  kill -9 "$PID" 2>/dev/null || true
  wait "$PID" 2>/dev/null || true
fi
echo "steps antes da interrupção: $(wc -l < runs/w5_resume/metrics.jsonl 2>/dev/null || echo 0)"

echo "=== [resume] fase 2: retoma com --resume auto até 100 ==="
pragmatiq pretrain tokenized --name w5_resume --model-size small --config "$CFG" --resume auto

# --- 3) compara ---
echo "=== [compare] resume vs contínuo ==="
( cd "$CODE" && python -m poc.compare_runs "$WORK/runs/w5_resume" "$WORK/runs/w5_cont" ) \
  | tee "$WORK/compare.json"

# persiste (cp final, sem append/mmap no FUSE)
cp "$WORK/compare.json" "$DEST/compare.json"
cp runs/w5_cont/metrics.jsonl "$DEST/w5_cont_metrics.jsonl" 2>/dev/null || true
cp runs/w5_resume/metrics.jsonl "$DEST/w5_resume_metrics.jsonl" 2>/dev/null || true
echo "persistido em: $DEST"
echo "=== W5 concluída ==="
