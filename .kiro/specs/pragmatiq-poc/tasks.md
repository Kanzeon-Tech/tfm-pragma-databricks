# Tasks — POC pragmatiq + Databricks Free Edition

> Status: **rascunho para aprovação**. Requisitos e design aprovados em 2025-12-21.
> Convenção: `[ ]` pendente · `[~]` em andamento · `[x]` feito. Marcar na hora que terminar (sdd-workflow).
> Cada wave termina como **um commit revisável** (eu deixo o diff pronto; não comito).
> Regra de parada por wave: só avança para a próxima quando o **gate** da wave passa e a medição está registrada em `docs/measurements/`.

---

## Wave 0 — Fundação do bundle + hello-world de GPU (R0)

**Gate**: `databricks bundle deploy` + `run` provisiona a A10 e imprime device/torch/VRAM; `destroy` limpa.

- [x] **T0.1** Criar `.gitignore` (build `*.tgz`, `dist/`, `__pycache__/`, `.env`, `*.pyc`, `.ruff_cache/`, `.pytest_cache/`). _(design §11, §12.4)_
- [x] **T0.1b** Criar `pyproject.toml` com ruff (lint) + `ruff format` + pytest, `line-length=100`, `target-version=py311`; criar `src/poc/__init__.py`. Rodar `ruff check`/`ruff format --check` local para confirmar que passa. _(design §4.1)_ — ruff check/format OK em `src`.
- [x] **T0.2** Criar `databricks.yml` raiz: `bundle.name`, `variables` (catalog/schema/volume/env_version/seed), `artifacts.code` (tgz de `src`), `include: [resources/*.job.yml]`, `targets.dev` com `host` da workspace. _(design §4)_
- [x] **T0.3** Criar `scripts/hello_gpu.sh` (imprime python/torch/cuda_avail/nome+VRAM da GPU). _(design §5)_
- [x] **T0.4** Criar `resources/w0_hello_gpu.job.yml` (`ai_runtime_task`, `GPU_1xA10` count 1, env v6, experiment `tfm-pragma-poc`). _(design §5)_
- [x] **T0.5** `databricks bundle validate --target dev` passa sem erro. _(verificação)_ — **Validation OK!**, CLI v1.32.0.
- [x] **T0.6** Descobrir UC: `databricks catalogs list` → `workspace` (MANAGED_CATALOG), `system`, `samples`. _(design §6)_
- [x] **T0.7** Declarar volume `workspace.pragma_poc.artifacts` como bundle resource em `resources/uc.yml` (schema + volume MANAGED); `validate` OK. Se o deploy barrar no Free Edition, cair para `workspace.default` e anotar. _(design §6, §12.2)_
- [x] **T0.8** `databricks bundle deploy --target dev` + `databricks bundle run w0_hello_gpu --target dev`. **[VALIDAR decisivo]** A10 provisiona e roda? _(gate)_ — **SIM**: SUCCESS, A10G provisionou.
- [x] **T0.9** Registrar em `docs/measurements/w0_hello.md`: saída do run, nome+VRAM da GPU, torch do env v6, link do run MLflow, data. — feito: A10G 23.69GB, torch 2.11.0+cu130.
- [ ] **T0.10** Confirmar teardown: `databricks bundle destroy --target dev` remove o job (dados do volume permanecem). _(iac-and-deployment)_ — **você roda** ao fim da wave.
- [x] **T0.11** Criar `docs/licenses.md` inicial (pragmatiq Apache-2.0 + deps conhecidas: torch, Lightning) com nome/versão/licença/URL/onde conferi. _(RNF1)_
- [x] **T0.12** Escrever `docs/waves/w0_fundacao.md`: log narrativo da wave (o que construí, comandos, resultado do run, incidentes + fixes, IDs/URLs reais, data). _(design §1.2)_ — estrutura pronta; campos de resultado a preencher após o run.

---

## Wave 1 — Preparo + persistência (R1)

**Gate**: ambiente real medido e salvo; `pragmatiq info` roda na A10; install de `pragmatiq[train]` confirmado (ou bloqueio registrado + plano B).

- [x] **T1.1** `src/poc/env_report.py`: coleta GPU (nome/VRAM via `torch.cuda.get_device_properties`), torch, CUDA, flash-attn importável, precisão resolvida; imprime e salva JSON no volume. _(R1.1)_ — registra no MLflow (não no volume; ver decisão no log da W1).
- [x] **T1.2** `scripts/env_snapshot.sh`: roda `pragmatiq info` e depois `python $CODE_SOURCE_PATH/src/poc/env_report.py`. _(R1.1)_
- [x] **T1.3** `resources/w1_preparo.job.yml`: `ai_runtime_task` com `dependencies: ["pragmatiq[train]>=1.1.0,<1.2"]` sobre o AI env (`base_environment`, torch 2.11 já presente). _(design §5.1)_
- [ ] **T1.4** Deploy + run. **[VALIDAR]** `pip install pragmatiq[train]` passa sob a rede restrita? Registrar sucesso ou erro exato. _(R1.2, design §10)_ — **você roda**.
- [ ] **T1.5** Registrar `docs/measurements/w1_env.md` + JSON: GPU, torch, CUDA, flash-attn (sim/não), precisão (bf16-mixed/fp32), limites de sessão/quota observados, data. — preencho com a saída do run.
- [ ] **T1.6** Atualizar `docs/licenses.md` com versões reais resolvidas no env.
- [x] **T1.7** `docs/waves/w1_preparo.md`: log narrativo (ambiente medido, se o install passou, limites observados, incidentes + fixes, data). _(design §1.2)_ — estrutura pronta; resultado a preencher.

---

## Wave 2 — Smoke test (R2)

**Gate**: quickstart rápido roda fim-a-fim; probe completa.

- [ ] **T2.1** `scripts/smoke.sh`: `pragmatiq quickstart --n-users 2000 --max-steps 80`, com `runs/` apontando para o volume. _(R2.1)_
- [ ] **T2.2** `resources/w2_smoke.job.yml` (reusa env `gpu`). _(design §8)_
- [ ] **T2.3** Captura de pico de VRAM (`torch.cuda.max_memory_allocated` no fim do `.sh` ou via `metrics.jsonl`). _(R2.2)_
- [ ] **T2.4** Deploy + run; confirmar que o probe roda do início ao fim. _(gate)_
- [ ] **T2.5** Registrar `docs/measurements/w2_smoke.md`: tempo total, pico VRAM, ROC-AUC/PR-AUC do probe e do baseline, data. Comparar o tempo com a referência A100 do README (311 s) **deixando claro que é hardware diferente**.
- [ ] **T2.6** `docs/waves/w2_smoke.md`: log narrativo da wave. _(design §1.2)_

---

## Wave 3 — Baseline (R3)

**Gate**: `small` e `medium` medidos com seed fixa; maior preset que cabe identificado e justificado.

- [ ] **T3.1** `configs/pretrain.small.yaml` e `pretrain.medium.yaml`: seed=0, `max_steps` curto e fixo, `token_budget` explícito, `checkpoint_every_min` para o volume. _(R3.1, design §9)_
- [ ] **T3.2** `scripts/pretrain.sh` parametrizado por `MODEL_SIZE`/`RUN_NAME`/`DATA_DIR`/`RUNS_DIR` (env vars). _(design §5.1)_
- [ ] **T3.3** `src/poc/measure.py`: lê `runs/<name>/metrics.jsonl` → tabela (tokens/s, pico VRAM, tempo/step, loss final+curva, n_params). _(R3.2, design §7)_
- [ ] **T3.3b** `tests/test_measure.py`: teste unitário do parsing de `metrics.jsonl` (fixture pequena). `pytest -q` passa. _(design §1.3, §4.1)_
- [ ] **T3.4** `resources/w3_baseline.job.yml`: tasks `small` e `medium` (rodadas sequenciais, `max_concurrent_runs: 1`). _(R3.1)_
- [ ] **T3.5** Rodar `small`; registrar medições.
- [ ] **T3.6** Rodar `medium`; registrar medições.
- [ ] **T3.7** `configs/pretrain.large.yaml` + rodar `large` **só se** small/medium couberem com folga. Se OOM, registrar o OOM como medição. _(premissa aprovada)_
- [ ] **T3.8** `docs/measurements/w3_baseline.md`: tabela por preset + conclusão do maior preset que cabe, justificada por memória (params + otimizador + ativações), `token_budget` e comprimento de sequência. Definir explicitamente a unidade de tokens/s. _(R3.3)_
- [ ] **T3.9** `docs/waves/w3_baseline.md`: log narrativo da wave. _(design §1.2)_

---

## Wave 4 — Alavancas (R4)

**Gate**: 4 comparações, um fator por vez, com diferença em tokens/s e VRAM.

- [ ] **T4.1** bf16 vs fp32: dois runs idênticos (seed, preset, steps), fp32 via `deterministic: true`. Registrar Δ tokens/s e Δ VRAM. _(R4.1, design §9)_
- [ ] **T4.2** flash-attn vs SDPA: `PRAGMATIQ_DISABLE_FLASH=1` vs default. **Só se flash-attn instalável** (resultado de T1.5); senão marcar não executável. _(R4.1, premissa aprovada)_
- [ ] **T4.3** `token_budget`: dois valores, demais fixos. Registrar Δ. _(R4.1)_
- [ ] **T4.4** `grad_accum_steps`: dois valores, demais fixos. Registrar Δ e observar que grad_accum=1 é byte-idêntico (README). _(R4.1)_
- [ ] **T4.5** `resources/w4_levers.job.yml` com tasks por arm (env vars/parameters). _(design §8)_
- [ ] **T4.6** `docs/measurements/w4_levers.md`: tabela comparativa, cada linha um fator, baseline fixo citado.
- [ ] **T4.7** `docs/waves/w4_alavancas.md`: log narrativo da wave. _(design §1.2)_

---

## Wave 5 — Checkpoint e resume (R5)

**Gate**: run interrompido retoma do checkpoint; estado e determinismo conforme README.

- [ ] **T5.1** `scripts/resume.sh`: inicia pretrain, interrompe (ex.: cancelar run após N steps com checkpoint no volume), depois `pragmatiq pretrain ... --resume auto`. _(R5.1)_
- [ ] **T5.2** `resources/w5_resume.job.yml` com checkpoints em `/Volumes/.../checkpoints`. _(design §6)_
- [ ] **T5.3** Rodar run contínuo de referência (mesma seed) para comparar a curva de loss/step. _(R5.2)_
- [ ] **T5.4** Comparar contínuo vs retomado; registrar. Explicitar: fp32 determinístico é bit-exato; bf16 é só ~1e-3 (README *Determinism*). _(R5.2)_
- [ ] **T5.5** `docs/measurements/w5_resume.md`: evidência de que o resume preserva estado + nota de determinismo + data.
- [ ] **T5.6** `docs/waves/w5_resume.md`: log narrativo da wave. _(design §1.2)_

---

## Wave 6 — Avaliação + comparação conceitual + relatório (R6, R7, R8)

**Gate**: probe vs baseline registrado; comparação pragma-ffm escrita; relatório final completo.

- [ ] **T6.1** `scripts/probe.sh`: `pragmatiq probe` contra o baseline de contagens (mesmo classificador). _(R6.1)_
- [ ] **T6.2** `resources/w6_eval.job.yml`. _(design §8)_
- [ ] **T6.3** Rodar; registrar ROC-AUC e PR-AUC de probe e baseline. _(R6.1)_
- [ ] **T6.4** `docs/measurements/w6_eval.md`: que sinal o modelo captura em dados sintéticos + **limites** da conclusão (sintético, escala pequena, não generaliza). _(R6.2)_
- [ ] **T6.4b** `docs/waves/w6_avaliacao.md`: log narrativo da wave de avaliação. _(design §1.2)_
- [ ] **T6.5** Ler `sflender/pragma-ffm` (consulta datada) e escrever a comparação conceitual com pragmatiq (arquitetura, tokenização, masking, hiperparâmetros), **sem reproduzir código**, com minhas palavras. _(R7.1)_
- [ ] **T6.6** `docs/report.md` (R8): **relatório descritivo** que consolida os logs de onda (`docs/waves/*`) numa narrativa única — o que funcionou, o que travou, o que aprendi; tabela consolidada de medições; lista de itens [VALIDAR] resolvidos/pendentes; o que mudaria para escalar para mais GPUs **deixando claro que a eficiência DDP do README é A100, não A10**. Separa fato/premissa/medição (com data). _(R8.1, R8.2, design §1.2)_
- [ ] **T6.7** `README.md` vira start-here: o que é a POC, como rodar (aponta `docs/setup-cli.md` + comandos de bundle), onde estão as medições. _(sdd-workflow docs)_

---

## Pós-POC (teardown e revisão)

- [ ] **TF.1** `databricks bundle destroy --target dev` ao fim de cada sessão longa para não acumular jobs/quota. _(iac-and-deployment)_
- [ ] **TF.2** Grep final nos artefatos de build (`dist/*.tgz`) para confirmar que nenhum segredo/PII vazou. _(configuration-and-secrets)_
- [ ] **TF.3** Rodar `ruff check`, `ruff format --check`, `pytest -q` antes de entregar; corrigir o que quebrar. _(design §4.1)_
- [ ] **TF.4** Diff pronto para você revisar e comitar (eu não comito). _(RNF5)_

---

## Rastreamento de requisitos

| Req | Tasks |
|-----|-------|
| R0 | T0.1–T0.11 |
| R1 | T1.1–T1.6 |
| R2 | T2.1–T2.5 |
| R3 | T3.1–T3.8 |
| R4 | T4.1–T4.6 |
| R5 | T5.1–T5.5 |
| R6 | T6.1–T6.4 |
| R7 | T6.5 |
| R8 | T6.6–T6.7 |
| RNF1 (licenças) | T0.11, T1.6 |
| RNF3 (custo/teardown) | T0.10, TF.1 |
| RNF5 (git) | TF.4 |
| RNF6 (reprodutibilidade) | T3.1 (seed/config), T5.3 |
| RNF7 (bundle) | T0.2, T0.4, e todos os `resources/*` |
| Docs por onda (§1.2) | T0.12, T1.7, T2.6, T3.9, T4.7, T5.6, T6.4b, T6.6 |
| MLOps/qualidade (§1.3, §4.1) | T0.1b, T3.3b, TF.3 |

## Itens [VALIDAR] a fechar durante a execução

1. `ai_runtime_task` roda no Free Edition — **T0.8**.
2. Nome/VRAM da A10 — **T0.9**.
3. torch do env v6 ≥ 2.6 — **T0.9 / T1.5**.
4. `pip install pragmatiq[train]` sob rede restrita — **T1.4**.
5. flash-attn instalável — **T1.5** (decide T4.2).
6. large cabe na A10 — **T3.7**.
7. Volume UC declarável via bundle no Free Edition — **T0.7**.
8. Limites de sessão/quota na prática — **T1.5** (observação contínua).
