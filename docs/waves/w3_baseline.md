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

## Resultado (PREENCHER após os runs)

### w3_data
- [ ] gerou 10k users + tokenizou? tempo? vocab/keys?

### small / medium (por preset)
- [ ] n_params exato (small ~9.1M, medium ~94M esperados)
- [ ] tokens/s (mediana estável) e máx
- [ ] pico VRAM (GB) — comparar com ~22 GiB úteis
- [ ] tempo por step / wall clock
- [ ] loss (primeiro → último)

### Conclusão
- [ ] maior preset que cabe na A10G e por quê (memória: params + optim + ativações; token_budget; seq len)
- [ ] definição explícita de tokens/s usada (= `tokens_per_sec_window` do pragmatiq)

## Itens [VALIDAR] que esta wave fecha

- n_params reais por preset — pendente dos runs.
- throughput/VRAM de small e medium na A10G — pendente.
- large cabe? — avaliado só se small/medium couberem com folga (premissa aprovada).
