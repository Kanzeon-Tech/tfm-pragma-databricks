#!/usr/bin/env bash
# W4 — alavancas. UMA task, UM compute. Mede, UM fator por vez, o efeito em
# tokens/s e VRAM. Base = preset small, 100 steps, seed 0 (configs/pretrain.w4base.yaml).
# Arms:
#   base         (bf16, flash, token_budget 16384, grad_accum 1)  <- referência
#   fp32         (deterministic: true -> força fp32 no GPU)
#   no_flash     (PRAGMATIQ_DISABLE_FLASH=1 -> SDPA)
#   tb8192       (token_budget 8192)
#   ga4          (grad_accum_steps 4)
# Extra: large_ga8 — tenta o large com grad_accum 8 + token_budget menor (pergunta
# aberta pelo OOM da W3).
set -euo pipefail

cd "$CODE_SOURCE_PATH"
CODE="$PWD"
VOL="$(python -m poc.volume_path)"
BASE_CFG="$CODE/poc/configs/pretrain.w4base.yaml"
DEST="$VOL/w4_levers"
mkdir -p "$DEST"

DATA_SRC="$VOL/w3_data/tokenized"
LOCAL_BASE=/local_disk0; [ -d "$LOCAL_BASE" ] && [ -w "$LOCAL_BASE" ] || LOCAL_BASE=/tmp
WORK="$LOCAL_BASE/pragma_w4"
rm -rf "$WORK"; mkdir -p "$WORK"
# Acumulador em disco local: append direto no volume (FUSE) dá "Illegal seek".
ARMS="$WORK/arms.jsonl"

if [ ! -d "$DATA_SRC" ]; then
  echo "ERRO: dados tokenizados ausentes em $DATA_SRC. Rode w3_baseline antes." >&2
  exit 2
fi
cp -r "$DATA_SRC" "$WORK/tokenized"

# Roda um arm: nome, model_size, flash_disabled(0/1), e overrides de config (key=value...)
run_arm() {
  local arm="$1" size="$2" flash_off="$3"; shift 3
  local cfg="$WORK/cfg_$arm.yaml"
  python -m poc.make_config "$BASE_CFG" "$cfg" "$@"

  echo "=== [arm $arm] size=$size flash_off=$flash_off overrides=$* ==="
  local run_dir="$WORK/runs/$arm"
  local rc
  set +e
  ( cd "$WORK" && PRAGMATIQ_DISABLE_FLASH="$flash_off" \
      pragmatiq pretrain tokenized --name "$arm" --model-size "$size" --config "$cfg" )
  rc=$?
  set -e
  if [ "$rc" -ne 0 ]; then
    echo "=== [arm $arm] FALHOU (exit $rc) — ver log (provável OOM) ==="
    echo "{\"arm\":\"$arm\",\"status\":\"FAILED\",\"exit\":$rc}" >> "$ARMS"
    return 0   # não derruba os outros arms
  fi
  # resumo via measure (modo --arm); escreve em disco local (não no FUSE do volume)
  ( cd "$CODE" && python -m poc.measure --arm "$run_dir" "$arm" "$flash_off" ) >> "$ARMS"
  echo "=== [arm $arm] OK ==="
}

: > "$ARMS"   # zera o acumulador (disco local)

# --- as 4 alavancas, uma por vez, sobre small ---
run_arm base     small 0                       # referência: bf16, flash, tb16384, ga1
run_arm fp32     small 0 deterministic=true    # bf16 -> fp32
run_arm no_flash small 1                       # flash -> SDPA
run_arm tb8192   small 0 token_budget=8192     # batch menor
run_arm ga4      small 0 grad_accum_steps=4    # gradient accumulation

# --- extra: large cabe com grad_accum alto + token_budget menor? (pergunta do OOM/W3) ---
run_arm large_ga8 large 0 token_budget=4096 grad_accum_steps=8

echo "=== resumo W4 (arms.jsonl) ==="
cat "$ARMS"
# Persiste no volume só no fim (cópia, não append — FUSE não suporta seek/append).
cp "$ARMS" "$DEST/arms.jsonl"
echo "persistido em: $DEST/arms.jsonl"
echo "=== W4 concluída ==="
