# Wave 3 — Baseline (small, medium)

> Log operacional. Data de construção: 2025-12-21.
> Gate: `small` e `medium` medidos com seed fixa; maior preset que cabe identificado e justificado.

## O que foi construído

| Arquivo | Papel |
|---------|-------|
| `src/poc/configs/pretrain.small.yaml` / `.medium.yaml` | Configs versionados: `max_steps=150`, `seed=0`, `token_budget=16384`, `log_every=10`. Ficam dentro de `src/` para irem no tarball (`CODE_SOURCE_PATH`). |
| `src/poc/measure.py` | Lê `metrics.jsonl` + `run.yaml` + conta `n_params` do checkpoint (`last.pt`); resume tokens/s (mediana estável), pico VRAM (`gpu_mem_gb`), loss. |
| `tests/test_measure.py` | 3 testes do parsing (schema real do `metrics.jsonl` da W2), sem GPU/torch. |
| `scripts/w3_baseline.sh` | **Orquestrador único**: prepare → small → medium em sequência, no mesmo compute. Idempotente (pula o que já está no volume). Espelha progresso no MLflow via `mlflow_pump`. |
| `resources/w3_baseline.job.yml` | **Um job, uma task** (`ai_runtime_task`), um provisionamento de GPU. |

## Decisões de design

- **1 job, 1 task, 1 compute** (decisão do usuário): serverless provisiona a GPU por task;
  usar uma task só evita pagar o provisionamento (~40-60 min) 3 vezes. O `.sh` roda
  prepare → small → medium em sequência na mesma máquina.
- **Idempotência**: se `w3_data/tokenized` já existe no volume, pula o prepare; se
  `w3_<preset>/metrics.jsonl` já existe, pula aquele treino. Um rerun só refaz o que faltou
  (cobre o risco de falha no meio, já que não há repair por etapa numa task única).
- **10k users, 150 steps, seed 0**: medir throughput/VRAM sem o custo de 50k.
- **Trabalho em disco local, artefatos no volume** (regra FUSE/mmap da W2).
- **n_params do checkpoint**: o pragmatiq não grava a contagem; `measure.py` soma `numel`.
- **VRAM via `gpu_mem_gb` do `metrics.jsonl`** (o pragmatiq já loga).

## Verificações locais (2025-12-21)

- `uvx ruff check src tests` → All checks passed.
- `uvx --with pytest --with pyyaml pytest -q` → 3 passed.
- `databricks bundle validate --target dev` → Validation OK.

## Comandos para VOCÊ rodar

```bash
databricks bundle deploy --target dev
databricks bundle run w3_baseline --target dev   # prepare + small + medium num run só
```

Acompanhar ao vivo (loss/tok/s via mlflow_pump): `scripts/watch_run.sh w3_baseline`

Tempo esperado: ~40-60 min de provisionamento + prepare (~10-15 min) + small + medium.
Se falhar no meio, **rerun** do mesmo job pula o que já foi persistido no volume.

## Incidentes e fixes

- **Run `992983757205534` FALHOU: `FileNotFoundError: .../src/configs/pretrain.small.yaml`.**
  O **prepare funcionou** (synth+tokenize OK, user code 5m34s) — a parte que eu temia passou.
  A falha foi no config: eu referenciava `configs/` na raiz do repo, mas o `artifacts.code`
  empacota só `include: [src]`, e `CODE_SOURCE_PATH` aponta para dentro de `src/`. O `configs/`
  nem foi para o tarball. **Fix**: mover os configs para `src/poc/configs/` (empacotado) e
  referenciar `poc/configs/pretrain.<preset>.yaml` relativo a `CODE_SOURCE_PATH`.
  `validate`/`ruff`/`pytest` OK após o ajuste. Pela idempotência, o rerun pula o prepare
  (já no volume) e vai direto aos treinos.

## Resultado (small + medium — SUCCESS 2025-12-21)

Run `1084855651455566` **SUCCESS**. Idempotência funcionou: prepare pulado (dados do run
anterior). Medições completas em `docs/measurements/w3_baseline.md`.

| | small | medium |
|---|---|---|
| n_params | 3.839.808 | 79.687.680 |
| tokens/s (mediana estável) | 145.254 | 39.389 |
| pico VRAM | 0.94 GB | 7.19 GB |
| loss (150 steps) | 7.14 → 4.78 | 7.21 → 3.80 |
| wall clock | 43 s | 66 s |

- **n_params menores que o nominal do README** (9.1M/94M) porque nosso vocab é **1289**
  (vs ~28k): a embedding table tied escala com `vocab × dim`. Os depths batem com o README.
- **mlflow_pump funcionou**: loss/tok/s ao vivo no MLflow durante o treino.

### large — tentativa adicionada (premissa aprovada)

small e medium couberam com folga (0.94 e 7.19 de ~22 GiB), então adicionei o preset
**large** ao orquestrador (`poc/configs/pretrain.large.yaml`). O script tenta large e, se
der OOM/erro, registra como medição (`w3_large/FAILED.txt`) sem perder small/medium.
Rode `w3_baseline` de novo: a idempotência pula small/medium (já no volume) e roda só large.

```bash
databricks bundle deploy --target dev
databricks bundle run w3_baseline --target dev   # roda só o large (resto pulado)
```

### large — OOM (não cabe). Gate da W3: PASSOU.

Run `354392105769593`: small/medium pulados (idempotência), **large deu CUDA out of memory
no step 0**. Mensagem do pragmatiq: *"CUDA OOM on a 14500-token micro-batch at step 0; lower
token_budget (currently 16384) or raise grad_accum_steps, or use a larger GPU."*

**Conclusão: o maior preset que cabe na A10G (~22 GiB) é o `medium`** (7.19 GB). Justificativa
e alavancas em `docs/measurements/w3_baseline.md`.

**Bug corrigido (meu)**: na 1ª versão, o `train_preset` dentro de um `if` desabilitava o
`set -e` na função inteira, então após o OOM o script rodou `measure` (n_params=null) e
registrou "large coube" — **falso**. Corrigi capturando o exit do `pragmatiq pretrain`
explicitamente (`set +e; ...; rc=$?; set -e`) e retornando erro sem medir/persistir. Também
limpei o `w3_large` falso do volume e gravei um `FAILED.txt` honesto com a mensagem de OOM.

## Itens [VALIDAR] desta wave

- n_params reais por preset — **fechado** (small 3.84M, medium 79.7M; menores por vocab 1289).
- throughput/VRAM de small e medium na A10G — **fechado** (medido).
- large cabe? — **fechado: NÃO** (OOM step 0). Maior preset que cabe = medium.
