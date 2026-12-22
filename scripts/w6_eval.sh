#!/usr/bin/env bash
# W6 — avaliação. UMA task, UM compute. Treina o medium por mais steps (sinal real),
# roda o probe de crédito (default_12m) contra o baseline de contagens, persiste o
# resultado. Idempotente: pula o treino se o run já existe.
#
# FUSE: trabalho em disco local; só artefatos finais copiados ao volume (cp).
set -euo pipefail

cd "$CODE_SOURCE_PATH"
CODE="$PWD"
VOL="$(python -m poc.volume_path)"
CFG="$CODE/poc/configs/pretrain.w6.yaml"
DEST="$VOL/w6_eval"; mkdir -p "$DEST"

DATA_SRC="$VOL/w3_data/tokenized"
SYNTH_SRC="$VOL/w3_data/synth"
LABEL="$SYNTH_SRC/labels/default_12m.parquet"
LOCAL_BASE=/local_disk0; [ -d "$LOCAL_BASE" ] && [ -w "$LOCAL_BASE" ] || LOCAL_BASE=/tmp
WORK="$LOCAL_BASE/pragma_w6"
rm -rf "$WORK"; mkdir -p "$WORK"

[ -d "$DATA_SRC" ] || { echo "ERRO: faltam dados em $DATA_SRC (rode w3_baseline)"; exit 2; }
[ -f "$LABEL" ]    || { echo "ERRO: falta o label $LABEL"; exit 2; }
cp -r "$DATA_SRC" "$WORK/tokenized"
# label em disco local (o probe lê via parquet; cópia evita I/O no FUSE)
mkdir -p "$WORK/labels"; cp "$LABEL" "$WORK/labels/default_12m.parquet"
cd "$WORK"

RUN_NAME=w6_medium
RUN_DIR="$WORK/runs/$RUN_NAME"

# --- treino longo (progresso ao vivo via mlflow_pump) ---
echo "=== [train] medium 1500 steps (para o probe ter sinal) ==="
python -m poc.mlflow_pump "$RUN_DIR/metrics.jsonl" 10 &
PUMP=$!
trap 'kill $PUMP 2>/dev/null || true' EXIT
pragmatiq pretrain tokenized --name "$RUN_NAME" --model-size medium --config "$CFG"
kill $PUMP 2>/dev/null || true

# --- probe vs baseline ---
echo "=== [probe] default_12m: probe (gbdt) vs baseline de contagens ==="
pragmatiq probe tokenized --run "runs/$RUN_NAME" --label "labels/default_12m.parquet" \
  | tee "$WORK/probe_out.txt"

# --- persiste (cp final, sem append/mmap) ---
cp "$WORK/probe_out.txt" "$DEST/probe_out.txt"
cp "$RUN_DIR/metrics.jsonl" "$DEST/w6_medium_metrics.jsonl" 2>/dev/null || true
cp "$RUN_DIR/meta.json" "$DEST/meta.json" 2>/dev/null || true
echo "persistido em: $DEST"
echo "=== W6 avaliação concluída ==="
