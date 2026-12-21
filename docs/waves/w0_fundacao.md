# Wave 0 — Fundação do bundle + hello-world de GPU

> Log operacional da wave. Data de construção: 2025-12-21.
> Gate: `ai_runtime_task` provisiona a A10 no Free Edition e roda; `destroy` limpa.

## O que foi construído

| Arquivo | Papel |
|---------|-------|
| `.gitignore` | Ignora build (`dist/`, `*.tgz`, `.databricks/`), caches e segredos (`.env`). |
| `pyproject.toml` | ruff (lint + format, decisão A), pytest, pacote `src/poc`. `line-length=100`, `py311`. |
| `src/poc/__init__.py` | Pacote local (fino de propósito). |
| `tests/.gitkeep` | Reserva o dir; testes reais chegam no W3. |
| `databricks.yml` | Bundle raiz: variáveis (catalog/schema/volume/env_version/experiment), `artifacts.code` (tgz de `src`), `include: resources/*.job.yml`, target `dev` com host da workspace. |
| `scripts/hello_gpu.sh` | Entrypoint: imprime python/torch/CUDA e nome+VRAM+capability da GPU. |
| `resources/w0_hello_gpu.job.yml` | Job `w0_hello_gpu` com `ai_runtime_task` (GPU_1xA10, count 1, env v6, experimento MLflow). |

## Verificações locais (feitas por mim, 2025-12-21)

- `databricks bundle validate --target dev` → **Validation OK!** (user e path resolvidos; host correto). CLI v1.32.0.
- `uvx ruff format --check src` → já formatado.
- `uvx ruff check src` → All checks passed.
- shellcheck: **não instalado** na máquina; checagem do `.sh` pulada (best-effort, não bloqueia).

## Comandos para VOCÊ rodar (tocam a plataforma)

Da raiz do repo (`/Users/guigasque/GitHub/tfm-pragma-databricks`):

```bash
# 1. deploy do bundle (sobe código, cria schema UC + volume + job) — T0.7/T0.8
databricks bundle deploy --target dev

# 2. rodar o hello-world de GPU (provisiona a A10) — T0.8
databricks bundle run w0_hello_gpu --target dev

# 3. quando terminar de validar a wave, teardown — T0.10
databricks bundle destroy --target dev
```

Catálogo já descoberto (T0.6, 2025-12-21): `workspace` (MANAGED_CATALOG). O deploy agora
também cria `workspace.pragma_poc` (schema) e `workspace.pragma_poc.artifacts` (volume).

## Resultado do run (PREENCHIDO 2025-12-21)

Run bem-sucedido: job_run 177880107819949, task `hello` run_id 991180780201810, **SUCCESS**.
mlflow_run 60f4a03bec6c46e49f19d985fa7e299b. Medições completas em `docs/measurements/w0_hello.md`.

- [x] `deploy` concluiu sem erro (criou schema UC, volume e job — ver nota abaixo).
- [x] `run` provisionou a A10G e imprimiu a saída.
- [x] **gpu_name**: `NVIDIA A10G`
- [x] **gpu_vram_gb**: `23.69` (briefing assumia ~24 GB — confere; é a variante A10G)
- [x] **torch**: `2.11.0+cu130` (≥ 2.6 ✓)
- [x] **torch_cuda_build**: `13.0`
- [x] **gpu_capability**: `8.6` (suporta bf16 nativo)
- [x] mlflow_run: `60f4a03bec6c46e49f19d985fa7e299b`, experimento `tfm-pragma-poc`
- [ ] `destroy` — pendente (você roda ao fim da wave)

**Tempo**: user code 8.2s, mas execution_duration ~64 min — o resto é provisionamento da A10G.

## Incidentes e fixes

- `ruff check src tests` falhou com `E902` em `tests` porque o dir não existia; criei `tests/.gitkeep`. Por ora o comando de lint do W0 é `ruff check src` (expande para `src tests` no W3, quando houver testes).
- **`bundle deploy` falhou**: `unable to import src: is a directory`. Causa: declarei o artifact tgz com `files: - source: ./src` (apontando para um diretório). Correção: a doc oficial ([Configure AI Runtime bundle tasks](https://docs.databricks.com/aws/en/machine-learning/ai-runtime/monitor-deploy/configure-bundle-tasks), acesso 2025-12-21) usa os três campos juntos num artifact tgz: `path: .`, `include: [src]` (o que empacotar) e `files: - source: ./dist/code.tgz` (o caminho do tgz **de saída**). O runtime extrai e seta `CODE_SOURCE_PATH=/databricks/code_source/src`. Ajustado; `validate` voltou a OK.
- **Catálogo UC**: `databricks catalogs list` mostrou `workspace` (MANAGED_CATALOG), `system` e `samples`. Usei `workspace` para o schema/volume da POC. Declarei `resources/uc.yml` com schema `pragma_poc` e volume `artifacts` (MANAGED). Se o Free Edition barrar criar schema/volume via bundle no deploy, caio para `workspace.default` e anoto aqui.
- **`run` #696985149817973 FALHOU: `ModuleNotFoundError: No module named 'torch'`** (log obtido via `GET /api/2.0/mlflow/get-artifact?run_uuid=...&path=logs/node_0/logs-0.chunk.txt`). Fatos apurados:
  - A **A10 provisionou e a task executou** → `ai_runtime_task` ESTÁ liberado no Free Edition. Maior risco da POC resolvido.
  - O log dizia "No dependencies to install; skipping dependency setup" → o ambiente subiu **sem torch**.
  - Causa: declarei `environment_version: '6'`, que seleciona o ambiente **Standard**. A doc da v6 ([AI Runtime environment version 6](https://docs.databricks.com/aws/en/release-notes/serverless/environment-version/six-gpu), acesso 2025-12-21) diz: *"torch is not included in the base environment for version 6"*. Só o **Databricks AI environment** traz torch 2.11.0 (CUDA 13, +cu130).
  - Fix: trocar `spec.environment_version` por `spec.base_environment: workspace-base-environments/databricks_ai_v6`, conforme [Configure AI Runtime bundle tasks](https://docs.databricks.com/aws/en/machine-learning/ai-runtime/monitor-deploy/configure-bundle-tasks): *"Use environment_version for a Standard environment. To use a Databricks AI environment, set base_environment instead."* `validate` OK após o ajuste.
  - **Tempo**: o script rodou em 0.2s; os ~43 min do run foram **provisionamento da GPU** (fila/boot da A10), não execução. Relevante para estimar custo/tempo das próximas waves.

### [VALIDAR] resolvido nesta iteração
- `ai_runtime_task` roda no Free Edition → **SIM** (T0.8). A A10 provisiona.
- torch do ambiente: o Standard v6 **não** tem torch; o AI env `databricks_ai_v6` traz **torch 2.11.0** (≥ 2.6 exigido pelo pragmatiq) → usar `base_environment`.

## Itens [VALIDAR] que esta wave fecha

1. `ai_runtime_task` roda no Free Edition — **SIM** (T0.8). A10G provisiona e executa.
2. Nome/VRAM da A10 — **NVIDIA A10G, 23.69 GB** (T0.9).
3. torch do ambiente — **2.11.0+cu130** no AI env; Standard não traz torch (T0.9).
7. Volume UC declarável via bundle — **SIM**: criado `workspace.dev_<user>_pragma_poc.artifacts` (T0.7). O `mode: development` prefixou o schema com `dev_<user>_`.

## Ponto de atenção para W1+

O `mode: development` prefixa nomes de recursos UC: o schema virou `dev_<user>_pragma_poc`, não `pragma_poc`. Logo os scripts **não podem hardcodar** `/Volumes/workspace/pragma_poc/...`. W1 deve resolver o caminho do volume dinamicamente (via variável de ambiente injetada pelo bundle, ex.: referência `${resources.volumes.artifacts.id}` ou o `full_name` resolvido) e repassar aos `.sh` como `DATA_DIR`/`RUNS_DIR`. Caminho atual confirmado: `/Volumes/workspace/dev_<user>_pragma_poc/artifacts` (o `<user>` é derivado da conta pelo Databricks).
