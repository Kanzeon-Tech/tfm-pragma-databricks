#!/usr/bin/env bash
# Acompanha um run de job do Databricks: estado, tempo decorrido, métricas MLflow
# (se o script logar progresso) e tail do stdout quando disponível.
#
# Observação honesta: o stdout do ai_runtime_task só aparece quando o chunk de log
# é escrito (geralmente perto do fim). Métricas MLflow, se o script as logar
# (ver src/poc/mlflow_pump.py), aparecem continuamente durante o run.
#
# Uso:
#   scripts/watch_run.sh [alvo] [intervalo_s] [profile]
#   alvo pode ser:
#     - nome/chave do job: w2_smoke, w2-smoke, "w2" (substring; _ e - equivalem)
#     - job_id numérico
#     - run_id numérico
#     - omitido: pega o run mais recente entre os jobs do projeto (w0/w1/w2/...)
# Ex.:
#   scripts/watch_run.sh w2_smoke
#   scripts/watch_run.sh            # último run de qualquer job
set -uo pipefail

ALVO="${1:-}"
INTERVAL="${2:-60}"
PROFILE="${3:-dbc-6d2e4aee-3371}"
HOST="https://${PROFILE}.cloud.databricks.com"

die() { echo "erro: $*" >&2; exit 1; }
command -v databricks >/dev/null || die "databricks CLI não encontrado no PATH"

# Normaliza para comparação: minúsculas, _ -> -
norm() { echo "$1" | tr '[:upper:]' '[:lower:]' | tr '_' '-'; }

# Lista "job_id<TAB>nome" de todos os jobs.
jobs_tsv() { databricks jobs list -p "$PROFILE" 2>/dev/null | awk '{id=$1; $1=""; sub(/^ /,""); print id"\t"$0}'; }

# Resolve o job_id a partir de nome/substring. Erro se ambíguo.
job_id_from_name() {
  local want; want=$(norm "$1")
  local matches
  matches=$(jobs_tsv | while IFS=$'\t' read -r id name; do
    [[ "$(norm "$name")" == *"$want"* ]] && echo "$id|$name"
  done)
  local n; n=$(echo "$matches" | grep -c . || true)
  if [ "$n" -eq 1 ]; then echo "$matches" | cut -d'|' -f1
  elif [ "$n" -eq 0 ]; then return 1
  else echo "ambíguo: '$1' casa com:" >&2; echo "$matches" | sed 's/^/   /' >&2; return 2
  fi
}

# run_id mais recente de um job_id.
latest_run_of_job() {
  databricks jobs list-runs --job-id "$1" --limit 1 -p "$PROFILE" 2>/dev/null | awk 'NR==2{print $2}'
}

# run_id mais recente entre TODOS os jobs (por start_time).
latest_run_any() {
  jobs_tsv | cut -f1 | while read -r jid; do
    databricks jobs list-runs --job-id "$jid" --limit 1 -p "$PROFILE" 2>/dev/null \
      | awk -v j="$jid" 'NR==2{print $2}' \
      | while read -r rid; do
          [ -n "$rid" ] || continue
          st=$(databricks jobs get-run "$rid" -p "$PROFILE" 2>/dev/null \
            | python3 -c "import sys,json;print(json.load(sys.stdin).get('start_time',0))" 2>/dev/null || echo 0)
          echo "$st $rid"
        done
  done | sort -rn | head -1 | awk '{print $2}'
}

# --- Resolução do alvo ---
RUN_ID=""
if [ -z "$ALVO" ]; then
  echo "nenhum alvo informado; procurando o run mais recente entre os jobs do projeto..." >&2
  RUN_ID=$(latest_run_any)
  [ -n "$RUN_ID" ] || die "nenhum run encontrado"
elif [[ "$ALVO" =~ ^[0-9]+$ ]]; then
  # numérico: tenta run_id; senão job_id
  if databricks jobs get-run "$ALVO" -p "$PROFILE" >/dev/null 2>&1; then
    RUN_ID="$ALVO"
  else
    RUN_ID=$(latest_run_of_job "$ALVO")
    [ -n "$RUN_ID" ] && echo "aviso: '$ALVO' é job_id; último run: $RUN_ID" >&2
    [ -n "$RUN_ID" ] || die "'$ALVO' não é run_id nem job_id com runs"
  fi
else
  # nome/substring do job
  JID=$(job_id_from_name "$ALVO") || die "nome '$ALVO' não casou com nenhum job (ou é ambíguo)"
  RUN_ID=$(latest_run_of_job "$JID")
  [ -n "$RUN_ID" ] || die "job '$ALVO' (id $JID) ainda não tem runs"
  echo "job '$ALVO' -> id $JID -> último run $RUN_ID" >&2
fi

echo "acompanhando run $RUN_ID (intervalo ${INTERVAL}s, profile $PROFILE)"
echo "host: $HOST"
echo "Ctrl-C para parar."
echo

START_EPOCH=$(date +%s)

fmt_elapsed() { local s=$(( $(date +%s) - START_EPOCH )); printf '%dm%02ds' $(( s / 60 )) $(( s % 60 )); }

while true; do
  TS=$(date +%H:%M:%S); ELAPSED=$(fmt_elapsed)

  RUN_JSON=$(databricks jobs get-run "$RUN_ID" -p "$PROFILE" 2>/dev/null) || {
    echo "[$TS +$ELAPSED] (falha ao consultar o run; tentando de novo)"; sleep "$INTERVAL"; continue
  }

  read -r LIFE RESULT TASK_RID < <(echo "$RUN_JSON" | python3 -c "
import sys, json
d = json.load(sys.stdin)
s = d.get('state', {})
t = (d.get('tasks') or [{}])[0]
print(s.get('life_cycle_state','?'), s.get('result_state','') or '-', t.get('run_id',''))
" 2>/dev/null) || { LIFE='?'; RESULT='-'; TASK_RID=''; }

  case "$LIFE" in
    PENDING|BLOCKED)   PHASE="na fila" ;;
    RUNNING)           PHASE="rodando (provisiona GPU ~40-60min, depois executa)" ;;
    TERMINATING)       PHASE="finalizando" ;;
    TERMINATED)        PHASE="terminou ($RESULT)" ;;
    INTERNAL_ERROR)    PHASE="erro de infraestrutura" ;;
    SKIPPED)           PHASE="pulado" ;;
    *)                 PHASE="$LIFE" ;;
  esac

  echo "[$TS +$ELAPSED] $LIFE${RESULT:+/$RESULT} — $PHASE"

  if [ -n "$TASK_RID" ]; then
    RID=$(databricks jobs get-run-output "$TASK_RID" -p "$PROFILE" 2>/dev/null \
      | python3 -c "import sys,json;print(json.load(sys.stdin).get('ai_runtime_task_output',{}).get('mlflow_run_id',''))" 2>/dev/null || echo "")
    if [ -n "$RID" ]; then
      TOKEN=$(databricks auth token -p "$PROFILE" 2>/dev/null | python3 -c "import sys,json;print(json.load(sys.stdin)['access_token'])" 2>/dev/null || echo "")
      if [ -n "$TOKEN" ]; then
        curl -s -H "Authorization: Bearer $TOKEN" "$HOST/api/2.0/mlflow/runs/get?run_id=$RID" 2>/dev/null \
          | python3 -c "
import sys, json
try:
    d = json.load(sys.stdin)
    data = d.get('run', {}).get('data', {})
    latest = {}
    for m in data.get('metrics', []): latest[m['key']] = m['value']
    keys = [k for k in ('step','loss','mlm_acc','tok_s','tokens_per_s','vram_peak_gib') if k in latest]
    if keys: print('   progresso:', ', '.join(f'{k}={latest[k]}' for k in keys))
    tags = {t['key']: t['value'] for t in data.get('tags', [])}
    if 'poc.progress' in tags: print('   marco:', tags['poc.progress'])
except Exception:
    pass
" 2>/dev/null || true
        LOG=$(curl -s -H "Authorization: Bearer $TOKEN" "$HOST/api/2.0/mlflow/get-artifact?run_uuid=$RID&path=logs/node_0/logs-0.chunk.txt" 2>/dev/null)
        if [ -n "$LOG" ] && ! echo "$LOG" | grep -qi "does not exist\|DOES_NOT_EXIST"; then
          echo "   --- stdout (últimas linhas) ---"
          echo "$LOG" | tail -6 | sed 's/^/   /'
        fi
      fi
    fi
  fi

  case "$LIFE" in
    TERMINATED|INTERNAL_ERROR|SKIPPED)
      echo; echo "run finalizado: $LIFE${RESULT:+/$RESULT} (tempo total $ELAPSED)"
      [ "$RESULT" = "SUCCESS" ] && exit 0 || exit 1 ;;
  esac
  sleep "$INTERVAL"
done
