#!/usr/bin/env bash
# W3 baseline — UMA task, UM compute. Faz prepare -> small -> medium em sequência,
# reusando a mesma GPU (serverless provisiona 1x por task; usar 1 task evita pagar
# o provisionamento 3x). Idempotente: pula o que já está no volume.
#
# Trabalho pesado (LMDB/mmap) roda em disco local; artefatos vão para o volume UC.
set -euo pipefail

cd "$CODE_SOURCE_PATH"
CODE="$PWD"
VOL="$(python -m poc.volume_path)"

N_USERS="${N_USERS:-10000}"
SEED="${SEED:-0}"

LOCAL_BASE=/local_disk0; [ -d "$LOCAL_BASE" ] && [ -w "$LOCAL_BASE" ] || LOCAL_BASE=/tmp
WORK="$LOCAL_BASE/pragma_w3"
mkdir -p "$WORK"

# --- Etapa 1: preparar dados (idempotente) ---
DATA_DEST="$VOL/w3_data"
if [ -d "$DATA_DEST/tokenized" ]; then
  echo "=== [skip] dados já tokenizados em $DATA_DEST/tokenized ==="
else
  echo "=== [prepare] synth generate ($N_USERS users, seed $SEED) + tokenize ==="
  rm -rf "$WORK/data"; mkdir -p "$WORK/data"
  ( cd "$WORK/data"
    pragmatiq synth generate --out synth --n-users "$N_USERS" --seed "$SEED"
    pragmatiq tokenize synth --out tokenized --n-workers 8
  )
  mkdir -p "$DATA_DEST"
  cp -r "$WORK/data/tokenized" "$DATA_DEST/"
  cp -r "$WORK/data/synth" "$DATA_DEST/"
  echo "=== [prepare] persistido em $DATA_DEST ==="
fi

# Copia o tokenizado para disco local (mmap do LMDB não funciona no FUSE do volume).
rm -rf "$WORK/tokenized"; cp -r "$DATA_DEST/tokenized" "$WORK/tokenized"

# --- função de treino de um preset (idempotente) ---
train_preset() {
  local size="$1" run_name="$2" config="$3"
  local dest="$VOL/$run_name"
  if [ -f "$dest/metrics.jsonl" ]; then
    echo "=== [skip] run $run_name já existe em $dest ==="
    return 0
  fi
  echo "=== [train] $size ($run_name, config $config) ==="
  local run_dir="$WORK/runs/$run_name"

  # progresso ao vivo no MLflow (mlflow_pump segue o metrics.jsonl)
  python -m poc.mlflow_pump "$run_dir/metrics.jsonl" 5 &
  local pump=$!

  local start end rc
  start=$(date +%s)
  # Captura o exit do pretrain explicitamente (OOM etc.) sem abortar via set -e.
  set +e
  ( cd "$WORK" && pragmatiq pretrain tokenized --name "$run_name" \
      --model-size "$size" --config "$CODE/$config" )
  rc=$?
  set -e
  end=$(date +%s)
  kill "$pump" 2>/dev/null || true

  if [ "$rc" -ne 0 ]; then
    echo "=== [train] $run_name FALHOU (exit $rc) — ver log (provável OOM) ==="
    return "$rc"
  fi

  echo "=== [measure] $run_name ==="
  python -m poc.measure "$run_dir" | tee "$run_dir/measure_summary.txt"
  echo "wall_clock_s: $((end - start))" | tee -a "$run_dir/measure_summary.txt"

  mkdir -p "$dest"
  cp -r "$run_dir/." "$dest/"
  echo "=== [train] $run_name persistido em $dest ==="
}

# --- Etapa 2, 3 e 4: small, medium, depois large ---
train_preset small  w3_small  poc/configs/pretrain.small.yaml
train_preset medium w3_medium poc/configs/pretrain.medium.yaml

# large: só tentado porque small/medium couberam com folga. Se der OOM/erro, registramos
# como medição e seguimos — small/medium já estão persistidos e não devem ser perdidos.
echo "=== [train] large (w3_large) — tentativa (pode dar OOM) ==="
if train_preset large w3_large poc/configs/pretrain.large.yaml; then
  echo "=== [train] large coube na A10G ==="
else
  echo "=== [train] large FALHOU (provável OOM) — registrado como medição ==="
  mkdir -p "$VOL/w3_large"
  echo "large: FAILED (ver log da task; provável OOM na A10G ~22 GiB)" > "$VOL/w3_large/FAILED.txt"
fi

echo "=== W3 baseline concluída ==="
