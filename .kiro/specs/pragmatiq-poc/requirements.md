# Requirements — POC de aprendizado: Event Foundation Model (pragmatiq + Databricks Free Edition)

> Status: **rascunho para aprovação**. Não escrever código nem rodar nada antes do seu OK.
> Notação: **[FATO]** tem fonte citada · **[PREMISSA]** é suposição minha a validar · **[VALIDAR]** depende de medição sua ou de fonte que ainda não confirmei · **[DÚVIDA]** preciso da sua decisão.

## 0. Contexto e enquadramento

Objetivo pessoal de aprendizado, sem fins comerciais: treinar um modelo fundacional de eventos estilo PRAGMA (encoder bidirecional, MLM sobre eventos chave-valor-tempo) usando a biblioteca `pragmatiq`, no Databricks Free Edition com serverless GPU, e **medir** o comportamento (throughput, memória, loss, sinal no probe). Não é buscar o melhor modelo.

As 8 fases do seu briefing (Preparo, Smoke test, Baseline, Alavancas, Checkpoint/resume, Avaliação, Comparação conceitual, Relatório) são a espinha dorsal. Cada fase vira um conjunto de requisitos abaixo e, depois, tarefas no `tasks.md`.

## 1. Fatos verificados (com fonte)

Fontes consultadas em **2025-12-21**:
- README do repositório `dynamiq-ai/pragmatiq` — https://github.com/dynamiq-ai/pragmatiq (seções citadas por nome abaixo).
- Databricks AI Runtime (serverless GPU) — https://docs.databricks.com/aws/en/compute/serverless/gpu
- Databricks Free Edition — https://docs.databricks.com/aws/en/getting-started/free-edition
- Databricks Free Edition limitations — https://docs.databricks.com/aws/en/getting-started/free-edition-limitations

### 1.1 pragmatiq (do README, acesso 2025-12-21)

- **[FATO]** `pragmatiq` é implementação aberta, Apache-2.0, inspirada no paper PRAGMA (arXiv:2604.08649). Não afiliada à Revolut. (seção de abertura + seção *License*)
- **[FATO]** Requisitos: Python ≥ 3.11, torch ≥ 2.6. flash-attn ≥ 2.4.1 é opcional e habilita o kernel varlen padding-free. (seção *Quickstart → Requirements*)
- **[FATO]** Instalação de treino: `pip install "pragmatiq[train]"`. O extra `train` traz o Lightning, de que o pré-treino depende. `pip install pragmatiq` puro é só o núcleo de inferência. (seção *Quickstart*)
- **[FATO]** `pragmatiq info` imprime versões, device resolvido (cuda se visível, senão cpu), se flash-attn é importável e quais extras estão instalados. (seção *Quickstart*)
- **[FATO]** `pragmatiq quickstart --n-users 2000 --max-steps 80` é o caminho rápido; o quickstart roda o pipeline fim-a-fim: gera usuários sintéticos + histórico de eventos, ajusta o tokenizer chave-valor-tempo, pré-treina um MLM nano, gera embeddings, roda um probe de risco de crédito com gradient boosting contra um baseline de contagens. (seção *Quickstart*)
- **[FATO]** Presets de tamanho (`--model-size`), com params reais a ~28k vocab: `small` d=192, 3 heads, ~9.1M; `medium` d=512, 8 heads, ~94M; `large` d=1024, 16 heads, ~940M. (seção *Model sizes*)
- **[FATO]** Em CUDA o pré-treino roda em **bf16-mixed** (Lightning Fabric) com DDP em todas as GPUs visíveis; em CPU roda em fp32. (seção *Running on GPU*, tabela)
- **[FATO]** `token_budget` (default 16384) é o knob de memória por-forward; `grad_accum_steps` (default 1) desacopla o batch efetivo da memória: batch efetivo = `token_budget × grad_accum × world_size`. Com `grad_accum=1` a trajetória é byte-idêntica a sem acumulação. (seção *Knobs that matter* + *Scaling hands-off*)
- **[FATO]** `PRAGMATIQ_DISABLE_FLASH=1` força o caminho SDPA em CUDA (útil para medir o que o kernel flash-attn adiciona). `PRAGMATIQ_INFERENCE_PRECISION=fp32` força fp32 na inferência em CUDA para um A/B. (seção *Running on GPU*)
- **[FATO]** flash-attn usa wheels específicos de CUDA; o README recomenda instalar o wheel que casa com seu torch/CUDA, não `pip install flash-attn` da fonte. A imagem que eles validam é runpod/pytorch 2.8 com wheel flash_attn-2.8.3 cu12 / torch 2.8 / cp311. (seção *Running on GPU*)
- **[FATO]** **Resume semantics**: `pragmatiq pretrain ... --resume auto` pega `runs/<name>/checkpoints/last.pt`. O checkpoint captura modelo, ambos os otimizadores, scheduler LR, posição do sampler, estados RNG (torch, numpy, CUDA e o gerador de masking), hash do tokenizer e config resolvida. Um run interrompido e retomado reproduz o batch e o stream de masking exatos de um run não interrompido — testado bit-a-bit. Retomar com tokenizer diferente é recusado. (seção *Resume semantics*)
- **[FATO]** **Determinism**: de uma seed fixa, runs em CPU são byte-idênticos. GPU usa ordem de redução diferente, então CPU e GPU nunca são bit-idênticos entre si. O flag opt-in `deterministic: true` torna o caminho GPU reproduzível em hardware fixo, mas **força fp32** (porque o backward bf16 não tem implementação determinística upstream), com custo de throughput. Com ele ligado: forward/embedding reproduzível run-a-run; treino GPU bit-exato em fp32; treino bf16 continua não bit-exato (estável run-a-run a ~1e-3). (seção *Determinism*)
- **[FATO]** `probe` usa HistGradientBoostingClassifier por default; reporta ROC-AUC e PR-AUC; o baseline de contagens usa o mesmo classificador, então o gap reflete a representação, não a família de modelo. Quando o label tem `eval_ts`, as histórias são truncadas nele antes de embeddar (probe e baseline), então as métricas são forecast, não hindcast. (seção *Evaluate task signal*)
- **[FATO]** Masking PRAGMA: 15% token / 10% event / 10% key, 10% [UNK] (excluído da loss). (seção *Paper fidelity* + knob `p_token/p_event/p_key/p_unk`)
- **[FATO]** `seed` default 0; `nan_skip` default true; `max_consecutive_skips` 50 como guarda de divergência. (seção *Knobs that matter*)
- **[FATO — referência de hardware, NÃO vale para A10]** A tabela *Hardware* foi medida em **8× A100-SXM4-80GB**, torch 2.8.0+cu128, flash-attn 2.8.3, CUDA 12.8, 50k usuários, 300 steps, model small. Números: small 1-GPU 438.370 tokens/s, pico 1.8 GB VRAM; quickstart `--n-users 2000 --max-steps 80` em 311 s; bf16 vs fp32 no embed: 127 vs 74 users/s, probe ROC-AUC 0.613 vs 0.572; flash-attn vs SDPA diff máx 0.00e+00 (tol 1e-2). **A eficiência de DDP dessa tabela é A100 e não transfere para a A10.** (seção *Hardware*)
- **[FATO]** Unidade de throughput do pragmatiq: o próprio treino loga `tokens/s` em `runs/<name>/metrics.jsonl`; o heartbeat (quando `verbose`) imprime step, loss, mlm_acc, tok/s, ETA. (seções *Hardware* e *Knobs that matter*)
- **[FATO]** Tudo é dirigido pela API pública `pragmatiq/api.py`; o CLI é fino e chama essas funções. `from pragmatiq import api; api.quickstart(...)`. Isso permite rodar tudo de dentro de um notebook. (seção *Quickstart*)

### 1.2 Databricks Free Edition + serverless GPU (docs oficiais, acesso 2025-12-21)

- **[FATO]** Serverless GPU existe como "AI Runtime": GPUs **A10 e H100 on-demand**, acessíveis via Databricks CLI, notebooks, jobs e Ray. (https://docs.databricks.com/aws/en/compute/serverless/gpu)
- **[FATO]** Free Edition é **serverless-only, quota-limited**, uso não comercial. (Free Edition + limitations)
- **[FATO — crítico, confirmado por você em 2025-12-21]** Verificação por LinkedIn **feita**: o acesso ao AI Runtime (GPU) está liberado na sua conta Free Edition. O acesso continua "limitado" por quota/tamanho conforme a política de fair usage. (Free Edition limitations → *Unlock more with LinkedIn verification*, confirmado pelo usuário)
- **[FATO]** Se exceder a quota, o compute do workspace é desligado pelo resto do dia (em casos extremos, pelo resto do mês). Dados e settings não são apagados. (Free Edition limitations)
- **[FATO]** Jobs: máx. **5 tasks concorrentes** por conta. Uma pipeline ativa por tipo. (Free Edition limitations → *Compute limitations*)
- **[FATO — crítico para instalação]** *"outbound internet access is restricted to a limited set of trusted domains"* no Free Edition. Isso pode afetar `pip install` de PyPI e, principalmente, download de wheels do flash-attn de URLs externas. (Free Edition limitations)
- **[FATO]** R e Scala não são suportados; sem acesso ao account console/APIs de conta; uma workspace e um metastore por conta. (Free Edition limitations)
- **[FATO]** O agendamento de workloads de GPU é documentado com **Declarative Automation Bundles** (Databricks Asset Bundles). (AI Runtime → *Schedule workloads*)

### 1.3 Databricks Asset Bundles + serverless GPU (docs oficiais, acesso 2025-12-21)

Fontes:
- *What are Declarative Automation Bundles?* — https://docs.databricks.com/aws/en/dev-tools/bundles/index
- *Schedule GPU workloads and compose tasks* — https://docs.databricks.com/aws/en/machine-learning/ai-runtime/monitor-deploy/productionizing-training-workloads

- **[FATO]** Bundle = infraestrutura-como-código: fontes (notebooks/Python) + um `databricks.yml` que descreve recursos (jobs, pipelines, experimentos MLflow) em YAML. Ciclo via Databricks CLI (≥ v0.218.0): `databricks bundle init / validate / deploy / run / destroy`. (bundles/index)
- **[FATO]** Autenticação recomendada: OAuth U2M (`databricks auth login`). O bundle é construído localmente e deployado para a workspace remota; a workspace precisa de "workspace files" habilitado (default em Runtime ≥ 11.3 LTS). (bundles/index)
- **[FATO — sintaxe do job de GPU]** Uma task de GPU usa `ai_runtime_task` dentro de `resources.jobs.<job>.tasks`:
  - `compute: { accelerator_type: GPU_1xA10, accelerator_count: 1 }`
  - `command_path: ${workspace.file_path}/command.sh` (um shell script como entrypoint)
  - `experiment: <nome>` (registra o run num experimento MLflow nomeado)
  - ambiente declarado em `environments: - environment_key: <k> / spec: { environment_version: '6', dependencies: [torch, ...] }`
  - código Python empacotado via `artifacts.code` (tgz de `src/`) + `code_source_path`, exposto como `$CODE_SOURCE_PATH` no script. (schedule GPU workloads)
- **[FATO]** Dá para compor um DAG com `depends_on` e misturar **CPU** (`notebook_task`, serverless CPU) com **GPU** (`ai_runtime_task`) — ex.: preparar dados em CPU e só então treinar em GPU. `max_concurrent_runs: 1` evita runs sobrescreverem o input um do outro. `schedule: { quartz_cron_expression, timezone_id, pause_status: PAUSED|UNPAUSED }`. (schedule GPU workloads)
- **[FATO]** O exemplo oficial usa exatamente **1× A10** (`GPU_1xA10`, count 1), que é o alvo desta POC. `databricks bundle destroy` remove o job e os arquivos subidos; dados no volume permanecem — isso cobre o teardown. (schedule GPU workloads)

## 2. O que eu NÃO confirmei (fontes a buscar ou medir)

- **[VALIDAR]** Qual a **A10 concreta** no Free Edition: 1× A10, 24 GB? O seu briefing assume 24 GB; a doc diz "A10s" sem fixar o nº ou a RAM para o Free Edition. Medir com `nvidia-smi` / `torch.cuda.get_device_properties` na Fase 1.
- **[VALIDAR]** Limite prático de **tempo de sessão** e de **quota diária/mensal** do serverless GPU no Free Edition (a doc fala em quota mas não dá o número). Registrar o que aparecer na prática.
- **[VALIDAR]** Se `pip install "pragmatiq[train]"` e o download de dependências (torch, Lightning, etc.) passam pela restrição de domínios de saída. Possível bloqueio.
- **[VALIDAR]** Se flash-attn é **instalável** no serverless GPU do Free Edition (wheel compatível + rede permitindo o download). Se não for, as medições da Fase 4 com flash-attn ficam marcadas como não executáveis e medimos só o caminho SDPA.
- **[VALIDAR]** Se `large` (~940M) **cabe** na A10 24 GB em bf16 (treino). A tabela do README só mediu `small`; `medium`/`large` não têm VRAM medida lá. Vamos descobrir empiricamente (Fase 3).
- **[VALIDAR — decisivo]** Se `ai_runtime_task` (GPU_1xA10) via bundle **deploya e roda no Free Edition**. A sintaxe do bundle está confirmada na doc, mas a doc de bundle+GPU não trata do Free Edition, e a de limitações diz só "limited access to AI Runtime" após verificação LinkedIn, além de "máx 5 tasks concorrentes" e "1 pipeline por tipo". Pode ser que `ai_runtime_task` não esteja habilitado, ou esteja com quota apertada. Medir: um bundle "hello world" de GPU (R0 abaixo) antes de qualquer coisa pesada.
- **[VALIDAR]** Qual `environment_version` do serverless GPU traz torch ≥ 2.6 (pragmatiq exige). A doc cita `environment_version: '6'`; existe uma página de "environment version" que lista as libs instaladas. Confirmar a versão de torch dessa env e se precisamos declarar `torch>=2.6` em `dependencies`.
- **[VALIDAR]** Se a restrição de domínios de saída do Free Edition deixa o `environments.spec.dependencies` instalar `pragmatiq[train]` (e deps transitivas) de PyPI durante o provisionamento da task.
- **[VALIDAR]** Licença e disponibilidade atual do IBM TabFormer (`transactions.tgz`) na origem, antes de qualquer download (fonte opcional).
- **[VALIDAR]** Licença do PDF do paper PRAGMA antes de versionar qualquer cópia (o briefing já diz: só leitura, conferir licença).

## 3. Requisitos funcionais por fase

> **Decisão sua (2025-12-21): a estrutura nasce deployável via bundle desde o começo.** Todo artefato executável vive dentro de um Databricks Asset Bundle (`databricks.yml` + código em `src/` + entrypoints `.sh`), e cada fase é rodada por `databricks bundle run <job>`. Não há notebook solto como caminho principal; se um notebook interativo ajudar no desenvolvimento, ele é secundário e o bundle é a fonte de verdade.

### R0 — Fundação do bundle + hello-world de GPU (pré-requisito de tudo)
- **R0.1** Inicializar a estrutura de bundle (`databricks.yml`, `src/`, `targets.dev`) e um job mínimo `ai_runtime_task` (GPU_1xA10, count 1, `environment_version` com torch ≥ 2.6) que só imprime device/torch/CUDA — o "hello world" de GPU da doc, adaptado.
- **R0.2** Rodar `databricks bundle validate / deploy / run` e confirmar que o Free Edition **provisiona a A10 e executa**. Este é o gate que decide se a POC roda em GPU. Registrar o resultado (sucesso, ou a mensagem de bloqueio/quota) antes de seguir.
- **R0.3** Confirmar `databricks bundle destroy` como teardown idempotente.

### R1 — Preparo (Fase 1)
- **R1.1** Um job/task de bundle (`ai_runtime_task`) cujo comando roda `pragmatiq info` e registra: GPU (nome, VRAM via `torch.cuda.get_device_properties`), versão torch, versão CUDA, se flash-attn está importável, e a precisão resolvida (bf16-mixed vs fp32).
- **R1.2** Registrar quais limites do serverless aparecem na prática (tempo de sessão, mensagens de quota, falhas de rede no install das dependências do bundle).
- **R1.3** Saída: registro estruturado (markdown + JSON) salvo em `docs/` com data e ambiente. Captura também do run MLflow correspondente.

### R2 — Smoke test (Fase 2)
- **R2.1** Task de bundle que roda `pragmatiq quickstart --n-users 2000 --max-steps 80` (ou `api.quickstart(...)`).
- **R2.2** Medir e registrar: tempo total (wall clock), **pico de VRAM** (`torch.cuda.max_memory_allocated` / `nvidia-smi`), e se o probe roda do início ao fim (ROC-AUC/PR-AUC do probe e do baseline).

### R3 — Baseline (Fase 3)
- **R3.1** Jobs de bundle que rodam `small` e depois `medium`, com **seed fixa** (`seed=0`, o default; explicitar no config).
- **R3.2** Por preset medir: **tokens/s** (unidade = tokens processados no forward por segundo, conforme o `metrics.jsonl` do pragmatiq — definir explicitamente no relatório), **pico de VRAM**, **tempo por step**, **loss** (final e curva), **`n_params` exato**.
- **R3.3** Descobrir o **maior preset que cabe na A10** e explicar o porquê em termos de memória (params + otimizador + ativações), `token_budget` e comprimento de sequência.

### R4 — Alavancas (Fase 4)
- **R4.1** Comparar, **um fator por vez**, reportando diferença em tokens/s e VRAM (cada arm é um run de bundle com os demais fatores fixos):
  - bf16 vs fp32 (fp32 via `deterministic: true` no config de treino — confirmar que é o caminho correto p/ treino);
  - com vs sem flash-attn (`PRAGMATIQ_DISABLE_FLASH=1`), **se flash-attn for instalável no serverless GPU**;
  - tamanho de batch (`token_budget`);
  - gradient accumulation (`grad_accum_steps`).
- **R4.2** Cada comparação com a mesma seed e os demais fatores fixos.

### R5 — Checkpoint e resume (Fase 5)
- **R5.1** Interromper um treino, retomar com `--resume auto` e confirmar que o resume preserva estado e determinismo conforme as seções *Resume semantics* e *Determinism* do README. Os checkpoints precisam viver num **Unity Catalog volume** (persistência entre runs de GPU, já que o compute é efêmero) — **[VALIDAR]** caminho de volume disponível no Free Edition.
- **R5.2** Registrar a comparação (loss/step do run contínuo vs retomado) e a nota sobre bf16 não ser bit-exato (só ~1e-3) vs fp32 determinístico bit-exato.

### R6 — Avaliação (Fase 6)
- **R6.1** Task de bundle que roda o `probe` e compara com o baseline de contagens; registrar ROC-AUC e PR-AUC de ambos.
- **R6.2** Registrar que sinal o modelo captura em dados sintéticos e os **limites** dessa conclusão (dados sintéticos, escala pequena, não generaliza para dados reais).

### R7 — Comparação conceitual com pragma-ffm (Fase 7)
- **R7.1** Texto comparando a abordagem do `sflender/pragma-ffm` com a do `pragmatiq` (arquitetura, tokenização, masking, hiperparâmetros), **sem reproduzir código**. Registrar ideias com minhas palavras e data da consulta.

### R8 — Relatório (Fase 8)
- **R8.1** O que funcionou, o que travou, o que aprendi. Tabela de medições. Lista de itens **[VALIDAR]**.
- **R8.2** O que mudaria para escalar para mais GPUs, deixando claro que a eficiência de DDP do README é de A100 e não vale para A10.

### R9 — Documentação por onda e relatório descritivo (transversal)
- **R9.1** Cada wave produz um **log operacional narrativo** (`docs/waves/wN_*.md`): o que foi construído, comando rodado, resultado, incidentes e respectivos fixes, IDs/URLs reais (run MLflow, job, volume), datado.
- **R9.2** O relatório final (R8) é **descritivo** e consolida os logs de onda numa narrativa única, apoiada nas tabelas de medição — não um despejo de números.

## 4. Requisitos não funcionais / de conformidade

- **RNF1 — Licenças.** Para cada dependência/fonte, registrar nome, versão, licença, URL e onde conferi, num `docs/licenses.md`. Se copiar qualquer arquivo do pragmatiq, manter LICENSE e NOTICE.
- **RNF2 — Dados.** Só sintéticos do pragmatiq ou públicos com licença conferida. Nenhum dado real/de terceiros. TabFormer só após conferir a licença.
- **RNF3 — Custo.** Nada fora do Free Edition. Pedir confirmação antes de qualquer recurso pago. Registrar sinais de quota/sessão.
- **RNF4 — Fontes de fornecedor.** Toda afirmação sobre Databricks/NVIDIA precisa de fonte oficial; sem fonte, marcar **[VALIDAR]**.
- **RNF5 — Git.** Nenhum commit nem push automático. Deixar o diff pronto para revisão.
- **RNF6 — Reprodutibilidade.** Passos determinísticos e re-executáveis (notebooks + configs versionados), seed fixa, ambiente registrado.
- **RNF7 — Deployable via bundles (estrutura base).** O repositório nasce como um Databricks Asset Bundle: `databricks.yml` na raiz, código em `src/`, entrypoints `.sh`, `targets.dev`. Cada fase é um job/task deployável e rodável por `databricks bundle run`, com `databricks bundle destroy` como teardown. Respeitar o limite de 5 tasks concorrentes / 1 pipeline por tipo do Free Edition **[VALIDAR]**. Autenticação por OAuth U2M; nenhum segredo no `databricks.yml`.
- **RNF8 — Formato de reporte.** Separar fato (com fonte) / premissa / recomendação / dúvida. Citar a fonte de cada número (seção do README, doc oficial, ou "medição minha com data"). "Não sei" quando não souber, com proposta de como medir.
- **RNF9 — Qualidade de código e MLOps.** Código Python em `src/` segue lint/formatação com **ruff** (`ruff check` + `ruff format`, decisão A — sem black), com tipagem nas funções públicas e testes unitários onde fizer sentido (ex.: parsing de `metrics.jsonl`). Práticas de MLOps proporcionais ao escopo: seed fixa, configs e dependências pinadas, tracking de experimentos em MLflow com o commit git associado, artefatos versionados em volume UC, proveniência de cada medição. Fora de escopo declarado: CI/CD externo, Model Registry para serving, monitoramento em produção.

## 5. Critérios de aceite da POC

- A estrutura é um bundle válido desde o R0: `databricks bundle validate` passa, e um job mínimo de GPU roda via `databricks bundle run`.
- Cada uma das 8 fases é um job/task do bundle que roda por `databricks bundle run` e produz um artefato registrado em `docs/` (medições + referência ao run MLflow).
- Toda medição numérica tem origem citada (README / doc / "medido por mim em <data>").
- Todo item não confirmado está marcado **[VALIDAR]** com um plano de como resolver.
- Teardown funciona: `databricks bundle destroy` remove os jobs; nenhum recurso pago fica ativo.
- Nenhum dado real, nenhuma dependência de licença não conferida, nenhum segredo no bundle, nenhum commit automático.

## 6. Fora de escopo (nesta POC)

- Buscar o melhor modelo / tuning de hiperparâmetros além das alavancas da Fase 4.
- Serving (Triton/ONNX), AML GNN, variante Nemotron-text, LoRA fine-tuning além do que o quickstart/probe já exercita. (Posso adicionar depois; hoje fora.)
- Dados reais de qualquer natureza.

## 7. Perguntas em aberto (preciso da sua decisão)

1. **[FATO — confirmado 2025-12-21]** Verificação LinkedIn **feita**. CLI **instalado e autenticado**: `databricks --version` = v1.32.0; `databricks current-user me` retorna conta ativa; profile `[dbc-6d2e4aee-3371]` em `~/.databrickscfg` com host `https://dbc-6d2e4aee-3371.cloud.databricks.com` (token fora do repo). Setup documentado em `docs/setup-cli.md`.
2. **[PREMISSA — default assumido, confirmar]** Fase 3: rodar `small` e `medium` sempre; `large` só se as fases anteriores couberem com folga na A10.
3. **[PREMISSA — default assumido, confirmar]** flash-attn: se o download for bloqueado pela rede restrita do serverless, medir só SDPA e marcar a comparação com flash-attn como não executável.
4. **[PREMISSA — default assumido, confirmar]** Invocar pragmatiq via `environments.spec.dependencies` (`pragmatiq[train]`) + CLI no `.sh` de entrypoint. Wrapper Python em `src/` só se precisar de lógica extra.
5. **[PREMISSA — default assumido, confirmar]** TabFormer fora desta POC; só dados sintéticos do pragmatiq.
6. **[PREMISSA — default assumido, confirmar]** Layout do repo: `databricks.yml` (raiz), `src/`, `resources/` (YAMLs de job por fase), `scripts/` (`.sh`), `configs/`, `.kiro/specs/pragmatiq-poc/`, `docs/`.
7. **[PREMISSA — default assumido, confirmar]** Volume UC: o R0 descobre o que existe na conta (`databricks catalogs list` / `schemas list` / `volumes list`) e proponho um nome para persistir dados tokenizados, checkpoints e `runs/`, antes de criar.

## 8. Riscos conhecidos

- **`ai_runtime_task` pode não estar habilitado no Free Edition.** A sintaxe do bundle está confirmada, mas o Free Edition dá "acesso limitado" ao AI Runtime. Mitigação: R0 (hello-world de GPU) é o primeiro teste; se falhar, registramos a mensagem exata e reavaliamos (plano B em CPU via `notebook_task`/serverless CPU, mesmo contrato de saída do pragmatiq).
- **Rede de saída restrita** pode bloquear a instalação de `pragmatiq[train]` e/ou flash-attn no provisionamento da env. Mitigação: testar o install já no R1; registrar bloqueio; cair para SDPA se flash-attn falhar.
- **Quota do Free Edition** pode derrubar o compute no meio de um baseline. Mitigação: runs curtos, checkpoint frequente (`checkpoint_every_min`) num volume UC, medir antes do limite.
- **Compute efêmero.** Cada run de GPU provisiona do zero; `runs/`, tokenização e checkpoints precisam ir para um volume UC persistente, não para o disco local da task.
- **A10 24 GB não medida no README** para `medium`/`large`: risco de OOM. Mitigação: subir preset gradualmente, usar `grad_accum` em vez de `token_budget` alto.
- **Determinismo em GPU** só é bit-exato em fp32; em bf16 é ~1e-3. A Fase 5 precisa deixar isso explícito para não reportar uma falsa não-reprodutibilidade.
- **`environment_version` vs torch ≥ 2.6.** Se a env padrão do serverless GPU trouxer torch < 2.6, pragmatiq quebra. Mitigação: confirmar a versão e, se preciso, pinar `torch>=2.6` em `dependencies`.
