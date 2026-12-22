# Design — POC pragmatiq + Databricks Free Edition (bundle-first)

> Status: **rascunho para aprovação**. Requisitos aprovados em 2025-12-21. Este design implementa `requirements.md`.
> Notação: **[FATO]** (com fonte) · **[PREMISSA]** (a validar) · **[VALIDAR]** (medir em runtime) · **[DÚVIDA]** (decisão sua).

## 1. Visão geral

A POC é um **Databricks Asset Bundle** que orquestra as 8 fases como jobs de GPU (`ai_runtime_task`) sobre uma 1× A10. A lógica pesada é o próprio `pragmatiq` (CLI/`api`), instalado como dependência do ambiente serverless; o nosso código é fino: entrypoints `.sh`, um wrapper Python que coleta métricas de ambiente, e YAML de jobs.

Princípio que guia o design: **o compute é efêmero**. Cada run de GPU provisiona do zero, roda o comando e some. Logo:
- Artefatos que precisam sobreviver entre runs (dados tokenizados, checkpoints, `runs/<name>/`, métricas) vão para um **Unity Catalog volume** persistente.
- Observabilidade (loss, tokens/s, params) é registrada em **MLflow** (cada `ai_runtime_task` grava num experimento nomeado — [FATO] doc de schedule GPU) e espelhada em arquivos de medição em `docs/`.
- Reprodutibilidade vem de seed fixa + config versionado + `environment_version` pinado.

### 1.1 Waves (entrega incremental)

Alinhado à sua regra de waves — cada wave deixa o sistema deployável e é um commit revisável:

| Wave | Entrega | Gate |
|------|---------|------|
| **W0** | Fundação do bundle + hello-world de GPU (R0) | ✅ **concluída** — A10G 23.69GB, torch 2.11, `ai_runtime_task` OK, volume UC criado |
| **W1** | Preparo + persistência (R1): `pragmatiq info`, snapshot de ambiente, volume UC | ✅ **concluída** — pragmatiq 1.1.0 instala (6s), flash-attn 2.8.3, precisão bf16, ~22 GiB úteis |
| **W2** | Smoke test (R2): quickstart rápido | ✅ **concluída** — pipeline fim-a-fim OK (342s, bf16, probe completa); fix FUSE/mmap → disco local |
| **W3** | Baseline (R3): `small`, `medium`, maior preset que cabe | ✅ **concluída** — small 3.84M/145k tok-s/0.94GB · medium 79.7M/39k tok-s/7.19GB · large OOM → maior que cabe = medium |
| **W4** | Alavancas (R4): bf16/fp32, flash/SDPA, token_budget, grad_accum | ✅ **concluída** — bf16 ~2× fp32; ga4 +41% tok/s; tb8192 −47% VRAM; flash economiza VRAM; large não cabe estável |
| **W5** | Checkpoint/resume (R5) | ✅ **concluída** — resume **bit-exato** (max_abs_loss_diff 0.0) em fp32 determinístico |
| **W6** | Avaliação (R6) + comparação conceitual (R7) + relatório (R8) | ✅ **concluída** — probe 0.627 vs baseline 0.476; pragma-ffm + report escritos |

W0 é o gate que valida o maior risco (`ai_runtime_task` no Free Edition) antes de construir o resto. As waves seguintes se apoiam nos números medidos em W1, não em suposições.

### 1.2 Documentação por onda e relatório final (confirmado 2025-12-21)

Cada wave produz **dois** artefatos documentais, não só uma tabela:

1. **Log operacional da wave** (`docs/waves/wN_<nome>.md`): narrativa datada do que foi construído, o comando exato rodado, o que a medição mostrou, **incidentes e como foram resolvidos**, e os IDs/URLs reais (run MLflow, job id, caminho do volume). É o diário de bordo — o valor de aprendizado da POC mora aqui.
2. **Medições cruas** (`docs/measurements/wN_*.md` + JSON): os números, para alimentar as tabelas sem prosa.

No fim (W6), `docs/report.md` **consolida os logs de onda num relatório descritivo** único: o que funcionou, o que travou, o que aprendi, a tabela de medições completa, os [VALIDAR] resolvidos/pendentes, e o que mudaria para escalar. O relatório é descritivo (conta a história da POC), apoiado nas tabelas, não um despejo de números. Separa fato (com fonte) / premissa / medição minha (com data), conforme RNF8.

### 1.3 Práticas de MLOps aplicadas

A POC é de aprendizado, mas segue o básico de MLOps de forma proporcional ao escopo (sem over-engineering):

- **Reprodutibilidade**: seed fixa (0), configs versionados em `configs/`, `environment_version` pinado (v6), dependências pinadas (`pragmatiq[train]>=1.1.0,<1.2` e, se preciso, `torch>=2.6`). Mesmo input + mesmo config → mesma medição (dentro dos limites de determinismo do README: fp32 bit-exato, bf16 ~1e-3).
- **Tracking de experimentos**: MLflow por `ai_runtime_task` (experimento `tfm-pragma-poc`). Cada run carrega preset, seed, config e commit git como tags/params, para rastrear qual código gerou qual número.
- **Versionamento de artefatos**: dados tokenizados, checkpoints e `runs/` num volume UC, separados por wave/run, nunca no disco efêmero.
- **IaC + teardown**: todo recurso via bundle (`deploy`), teardown via `destroy`. Nada de clique no console.
- **Qualidade de código**: lint e formatação automáticos (ver §4.1), tipagem nas funções públicas de `src/`, docstrings no "porquê".
- **Proveniência**: cada medição no relatório cita origem (README / doc / "medido por mim em <data>", com link do run).
- **Separação de segredos/config**: host da workspace em variável do bundle; credenciais só no `~/.databrickscfg` fora do repo; nenhum segredo versionado.

O que **não** vamos fazer (fora de escopo, declarado): CI/CD completo em pipeline externo, registro de modelo em Model Registry para serving, monitoramento em produção, testes de integração contra a plataforma. Em código Python local (`src/`) adicionamos testes unitários simples onde fizer sentido (ex.: parsing de `metrics.jsonl`).

## 2. Fatos de plataforma que fundamentam o design

Fontes (acesso 2025-12-21):
- Schedule GPU workloads — https://docs.databricks.com/aws/en/machine-learning/ai-runtime/monitor-deploy/productionizing-training-workloads
- AI Runtime environment v6 — https://docs.databricks.com/aws/en/release-notes/serverless/environment-version/six-gpu
- Bundles config/variables — https://docs.databricks.com/aws/en/dev-tools/bundles/settings · /variables · /reference
- Free Edition limitations — https://docs.databricks.com/aws/en/getting-started/free-edition-limitations

- **[FATO]** Task de GPU = `ai_runtime_task` com `compute.accelerator_type: GPU_1xA10`, `accelerator_count: 1`, `command_path` para um `.sh`, `experiment` (MLflow), e `environments.spec.environment_version`.
- **[FATO]** Código Python vai via `artifacts.code` (tgz de `src/`) + `code_source_path`; exposto como `$CODE_SOURCE_PATH` no `.sh`.
- **[FATO]** `environment_version: '6'` (AI Runtime v6) já traz torch, mlflow>=3 skinny, nvidia-ml-py pré-instalados; dependências extras entram em `environments.spec.dependencies`.
- **[FATO]** `databricks.yml` referencia outros YAMLs via `include`; suporta variáveis/substituições `${...}`.
- **[FATO]** `databricks bundle validate / deploy / run / destroy` é o ciclo. `destroy` remove job e arquivos subidos; dados no volume permanecem.
- **[FATO]** Free Edition: máx 5 tasks concorrentes/conta, 1 pipeline por tipo, quota que derruba o compute ao exceder, rede de saída do compute restrita a domínios confiáveis.
- **[VALIDAR]** Versão exata de torch no env v6 (pragmatiq exige ≥ 2.6). Medir no R1; se < 2.6, pinar `torch>=2.6` em `dependencies`.
- **[VALIDAR]** Se `pragmatiq[train]` (e deps) instala sob a rede restrita do serverless. Medir no R1.
- **[VALIDAR]** VRAM/nome exatos da A10 do Free Edition. Medir no R1.

## 3. Estrutura do repositório

```
tfm-pragma-databricks/
├── databricks.yml              # bundle raiz: name, variables, artifacts, include, targets
├── resources/
│   ├── w0_hello_gpu.job.yml    # job R0: hello-world de GPU
│   ├── w1_preparo.job.yml      # job R1: pragmatiq info + snapshot de ambiente
│   ├── w2_smoke.job.yml        # job R2: quickstart rápido
│   ├── w3_baseline.job.yml     # jobs R3: pretrain small / medium / (large)
│   ├── w4_levers.job.yml       # jobs R4: arms das alavancas
│   ├── w5_resume.job.yml       # job R5: interrupção + resume
│   └── w6_eval.job.yml         # job R6: probe vs baseline
├── scripts/                    # entrypoints .sh das tasks de GPU
│   ├── hello_gpu.sh
│   ├── env_snapshot.sh
│   ├── smoke.sh
│   ├── pretrain.sh             # parametrizado por model-size/config via env vars
│   ├── resume.sh
│   └── probe.sh
├── src/
│   └── poc/
│       ├── __init__.py
│       ├── env_report.py       # coleta GPU/torch/CUDA/flash-attn/precisão -> JSON
│       └── measure.py          # lê runs/<name>/metrics.jsonl -> tabela de medições
├── tests/
│   └── test_measure.py         # teste unitário do parsing de metrics.jsonl
├── configs/
│   ├── pretrain.small.yaml     # seed=0, max_steps, token_budget explícitos
│   ├── pretrain.medium.yaml
│   └── pretrain.large.yaml
├── pyproject.toml              # ruff (+ ruff format), pytest, metadata do pacote src/poc
├── docs/
│   ├── setup-cli.md            # (existe) instalação/auth do CLI
│   ├── licenses.md             # nome/versão/licença/URL/onde conferi (RNF1)
│   ├── waves/                  # log operacional narrativo por onda (wN_*.md)
│   ├── measurements/           # 1 arquivo por fase: medições datadas (md + json)
│   └── report.md               # relatório descritivo final (W6)
├── .kiro/specs/pragmatiq-poc/  # requirements / design / tasks
├── LICENSE                     # (existe)
└── README.md                   # (existe, placeholder -> vira start-here)
```

**Decisão (confirmada)**: `resources/*.job.yml` separados por wave, incluídos via `include: [resources/*.job.yml]`. Mantém o `databricks.yml` enxuto e cada fase isolada.

### 4.1 Lint e formatação (confirmado 2025-12-21)

**Decisão (confirmada): opção A** — usar **ruff** para lint **e** `ruff format` para formatação. Uma ferramenta só, rápida; o `ruff format` é compatível com o estilo do black. Black não entra (seria redundante com `ruff format`).

O `pyproject.toml` fica assim (esqueleto):

```toml
[tool.ruff]
line-length = 100
target-version = "py311"

[tool.ruff.lint]
select = ["E", "F", "I", "UP", "B"]   # erros, pyflakes, imports, pyupgrade, bugbear

[tool.pytest.ini_options]
testpaths = ["tests"]
```

Lint/format/test rodam **localmente** antes de cada commit (o `src/` é código local; não roda no serverless). Comandos:

```bash
ruff check src tests          # lint
ruff format src tests         # formata (ou: ruff format --check para CI local)
pytest -q                     # testes unitários de src/poc
```

Os `.sh` passam por `shellcheck` quando disponível (best-effort; não bloqueia se não instalado).

## 4bis. O bundle: `databricks.yml`

Esqueleto proposto (host público, sem segredos; email fora):

```yaml
bundle:
  name: tfm-pragma-databricks

variables:
  catalog:   { default: workspace }          # [VALIDAR] no R0
  schema:    { default: pragma_poc }          # criado se não existir
  volume:    { default: artifacts }           # volume UC persistente
  env_version: { default: "6" }               # AI Runtime v6
  seed:      { default: 0 }

artifacts:
  code:
    type: tgz
    path: .
    include: [src]

include:
  - resources/*.job.yml

targets:
  dev:
    mode: development
    default: true
    workspace:
      host: https://dbc-6d2e4aee-3371.cloud.databricks.com
```

- `mode: development` prefixa os nomes dos jobs com seu usuário e marca como dev — isola de qualquer uso "produção". ([FATO] semântica de targets dev nos bundles)
- Sem `prod` target nesta POC (uso pessoal). Adicionável depois.

## 5. Padrão de um job de GPU (template)

Exemplo R0 (`resources/w0_hello_gpu.job.yml`), fiel à sintaxe da doc:

```yaml
resources:
  jobs:
    w0_hello_gpu:
      name: w0-hello-gpu
      max_concurrent_runs: 1
      tasks:
        - task_key: hello
          environment_key: gpu
          ai_runtime_task:
            experiment: tfm-pragma-poc
            deployments:
              - command_path: ${workspace.file_path}/scripts/hello_gpu.sh
                compute:
                  accelerator_type: GPU_1xA10
                  accelerator_count: 1
      environments:
        - environment_key: gpu
          spec:
            environment_version: ${var.env_version}
```

`scripts/hello_gpu.sh`:
```bash
#!/usr/bin/env bash
set -euo pipefail
python - <<'PY'
import torch, platform
print("python", platform.python_version())
print("torch", torch.__version__, "cuda_avail", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("gpu", p.name, "vram_GB", round(p.total_memory/1e9, 2))
PY
```

Isso já responde, medindo, três [VALIDAR]: a GPU provisiona, qual o nome/VRAM, e qual o torch da env v6.

### 5.1 Como o pragmatiq entra (decisão R4 aprovada)

Jobs de W1–W6 adicionam `pragmatiq[train]` em `environments.spec.dependencies` e chamam o CLI no `.sh`:

```yaml
      environments:
        - environment_key: gpu
          spec:
            environment_version: ${var.env_version}
            dependencies:
              - "pragmatiq[train]>=1.1.0,<1.2"   # pin de versão (engineering-standards)
```

```bash
# scripts/pretrain.sh
#!/usr/bin/env bash
set -euo pipefail
: "${MODEL_SIZE:?}"; : "${RUN_NAME:?}"; : "${DATA_DIR:?}"; : "${RUNS_DIR:?}"
pragmatiq info
pragmatiq pretrain "$DATA_DIR" --name "$RUN_NAME" --model-size "$MODEL_SIZE" \
  --config "$CODE_SOURCE_PATH/configs/pretrain.${MODEL_SIZE}.yaml"
```

- **[VALIDAR]** se o `pip install pragmatiq[train]` passa pela rede restrita. Se não passar, o plano B é publicar as deps como uma *base environment* do workspace, ou cair para medição em CPU — decidido em W1 com o erro real em mãos.
- Parâmetros (`MODEL_SIZE`, etc.) passam via `env_vars`/`parameters` da task; onde o volume UC entra, ver §6.

> **Atualização (W3)**: o exemplo acima é ilustrativo. A implementação real consolidou a
> W3 num único `scripts/w3_baseline.sh` (prepare → small → medium, 1 task/compute,
> idempotente). Os configs ficam em `src/poc/configs/` (para irem no tarball) e são
> referenciados relativo a `CODE_SOURCE_PATH`. Ver `docs/waves/w3_baseline.md`.

## 6. Persistência: Unity Catalog volume

O compute é efêmero, então `runs/`, dados tokenizados e checkpoints vivem num volume UC montado como filesystem em `/Volumes/<catalog>/<schema>/<volume>/...`.

> **Restrição descoberta na W2 (2025-12-21): o volume UC é FUSE e não suporta `mmap`.**
> O pragmatiq usa LMDB (mmap) para dados tokenizados e checkpoints; rodar com cwd no
> volume causa `SIGBUS/Bus error`. **Ampliado na W4: o FUSE também não suporta append/seek**
> (`>>` num arquivo do volume dá `OSError: Illegal seek`). **Regra desta POC**: todo I/O
> pesado/mmap E toda escrita incremental rodam em **disco local efêmero** (`/local_disk0`
> ou `/tmp`); o volume recebe só **cópias finais** (`cp`), nunca mmap nem append. Para o
> resume (W5), o checkpoint é copiado para o volume periodicamente, não só no fim.

- **[FATO]** O exemplo oficial de treino usa `/Volumes/<catalog>/<schema>/<volume>/...` para passar dados entre tasks. (schedule GPU workloads)
- **[VALIDAR / R0]** Descobrir o que existe: `databricks catalogs list`, `schemas list`, `volumes list`. Criar schema/volume se faltar (via CLI ou declarando no bundle). Proposto: `workspace.pragma_poc.artifacts` com subpastas `data/`, `runs/`, `checkpoints/`.
- Os `.sh` recebem `DATA_DIR=/Volumes/.../data`, `RUNS_DIR=/Volumes/.../runs` por variável. `checkpoint_every_min` do pragmatiq grava no volume (sobrevive a quota/interrupção — base do R5).

**Decisão (confirmada)**: criar o volume via **bundle resource** (`resources.volumes`) para que a criação seja idempotente e versionada (IaC). Se o Free Edition barrar a declaração de volume no bundle, cair para criação via CLI no R0 e documentar o motivo.

## 7. Observabilidade e medições

- **MLflow**: cada `ai_runtime_task` grava no experimento `tfm-pragma-poc`. Loss/tokens-s por step o pragmatiq já loga em `runs/<name>/metrics.jsonl` no volume.
- **`src/poc/env_report.py`**: imprime e salva JSON com GPU/torch/CUDA/flash-attn/precisão (W1).
- **`src/poc/measure.py`**: lê `metrics.jsonl` e produz a tabela (tokens/s, pico VRAM, tempo/step, loss, n_params) em `docs/measurements/wN_*.md`. VRAM de pico via `torch.cuda.max_memory_allocated()` capturado no fim do `.sh` (ou do `metrics.jsonl` se o pragmatiq expuser).
- **Definição explícita de tokens/s** (R3.2): tokens processados no forward por segundo, exatamente a métrica `tok/s` que o pragmatiq loga — citada como "medição minha, <data>, fonte metrics.jsonl".

### 7.1 Progresso em tempo real (W3+)

O stdout do `ai_runtime_task` só aparece no MLflow quando o chunk de log é escrito (perto
do fim do run) — não há streaming do stdout para o terminal do `bundle run`. Para
acompanhar treinos longos **durante** a execução:

- `src/poc/mlflow_pump.py` segue o `runs/<name>/metrics.jsonl` (step, loss, mlm_acc,
  tok/s) e espelha cada linha como `mlflow.log_metric` + tag `poc.progress`. Métricas
  MLflow fazem flush contínuo, então ficam visíveis durante o treino. Roda em background
  no `.sh`, ao lado do `pragmatiq pretrain`, e é morto ao fim.
- `scripts/watch_run.sh <job_run_id>` faz polling do estado do run e lê essas métricas/tags
  do MLflow, mais o tail do stdout quando disponível. É a janela de acompanhamento ao vivo.

## 8. Mapeamento fase → recurso

| Fase | Job (resource) | Entrypoint | Dependência pragmatiq | Saída |
|------|----------------|-----------|----------------------|-------|
| R0 | `w0_hello_gpu` | `hello_gpu.sh` | — | confirma A10 + env |
| R1 | `w1_preparo` | `env_snapshot.sh` + `env_report.py` | `pragmatiq[train]` (p/ `info`) | `docs/measurements/w1_env.md` + JSON |
| R2 | `w2_smoke` | `smoke.sh` | idem | tempo, VRAM, probe OK |
| R3 | `w3_baseline` (tasks small/medium/large) | `pretrain.sh` | idem | tabela por preset |
| R4 | `w4_levers` (tasks por fator) | `pretrain.sh` + env vars | idem | tabela comparativa |
| R5 | `w5_resume` | `resume.sh` | idem | contínuo vs retomado |
| R6 | `w6_eval` | `probe.sh` | idem | probe vs baseline |
| R7 | — (texto) | — | — | seção em `docs/report.md` |
| R8 | — (texto) | — | — | `docs/report.md` |

Limite de 5 tasks concorrentes: cada wave roda isolada, sequencialmente. R3/R4 têm múltiplas tasks mas rodamos uma de cada vez (`max_concurrent_runs: 1` + runs manuais), bem abaixo do teto.

## 9. Decisões de design e alternativas

- **Bundle-first vs notebooks**: bundle-first (sua decisão). Notebook interativo fica como apoio opcional de debug, não caminho principal.
- **pragmatiq via dependency+CLI vs wrapper Python**: dependency+CLI (R4 aprovado). Menos código nosso, mais fiel à doc do pragmatiq. `src/` só para coleta de métricas.
- **fp32 na Fase 4**: via `deterministic: true` no config de treino — [FATO] README diz que esse flag força fp32 no GPU. É o caminho suportado para o A/B bf16 vs fp32 no *treino* (o `PRAGMATIQ_INFERENCE_PRECISION=fp32` é só inferência).
- **large**: só tentado se small+medium couberem com folga (premissa aprovada). Se tentar e der OOM, o OOM vira medição registrada, não falha da POC.
- **Multi-GPU**: fora do escopo (A10 única). O relatório (R8) discute o que mudaria, deixando claro que a eficiência DDP do README é A100.

## 10. Riscos e mitigações (design-level)

| Risco | Mitigação no design |
|-------|--------------------|
| `ai_runtime_task` não habilitado no Free Edition | W0 é o primeiro teste; falha → registra erro, reavalia (CPU via `notebook_task`) |
| `pip install pragmatiq[train]` barrado pela rede | Medir em W1; plano B: base environment ou CPU |
| torch < 2.6 no env v6 | Pinar `torch>=2.6` em `dependencies` |
| Quota derruba treino | `checkpoint_every_min` no volume; runs curtos; R5 cobre resume |
| Compute efêmero perde artefatos | Tudo persistente no volume UC |
| flash-attn não instalável | Medir só SDPA, marcar comparação não executável (R4 aprovado) |
| OOM em medium/large | Subir preset gradual; `grad_accum` antes de `token_budget` alto |

## 11. Conformidade (RNF)

- **Segredos**: nenhum no repo; auth no `~/.databrickscfg`. `.gitignore` cobre `~/.databrickscfg` não aplicável (fora do repo), mas cobrirá `*.tgz` de build, `__pycache__`, e qualquer `.env`.
- **Licenças** (`docs/licenses.md`): pragmatiq (Apache-2.0), torch, Lightning, etc. — nome/versão/licença/URL/onde conferi. Se copiar arquivo do pragmatiq, manter LICENSE+NOTICE (não planejo copiar; uso como dependência).
- **Git**: nenhum commit/push automático; diff pronto para revisão.
- **Custo**: tudo no Free Edition; `destroy` como teardown; nenhum recurso pago sem confirmação.

## 12. Decisões de design (confirmadas 2025-12-21)

1. **Resources separados por wave**: um `resources/wN_*.job.yml` por fase, incluídos via `include: [resources/*.job.yml]`.
2. **Volume UC via bundle resource** (IaC idempotente); se o Free Edition barrar a declaração no bundle, cair para criação via CLI no R0 e documentar.
3. **Nomes**: experimento MLflow `tfm-pragma-poc`; schema/volume `workspace.pragma_poc.artifacts` com subpastas `data/`, `runs/`, `checkpoints/`.
4. **`.gitignore`** criado no W0, cobrindo build/cache/segredos.
```
