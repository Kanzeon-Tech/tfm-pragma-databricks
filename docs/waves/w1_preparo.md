# Wave 1 — Preparo + persistência

> Log operacional. Data de construção: 2025-12-21.
> Gate: `pragmatiq info` roda na A10G; install de `pragmatiq[train]` confirmado (ou bloqueio + plano B); ambiente real medido e salvo.

## O que foi construído

| Arquivo | Papel |
|---------|-------|
| `src/poc/env_report.py` | Coleta python/torch/CUDA/GPU/VRAM/flash-attn/pragmatiq; imprime JSON no stdout e registra no MLflow (best-effort). |
| `scripts/env_snapshot.sh` | Entrypoint: `pragmatiq info` + `python -m poc.env_report` (a partir de `$CODE_SOURCE_PATH`). |
| `resources/w1_preparo.job.yml` | Job `w1_preparo`: AI env (`base_environment`) + `dependencies: pragmatiq[train]`, `code_source_path: ./dist/code.tgz`. |

## Verificações locais (2025-12-21)

- `uvx ruff check src` → All checks passed.
- `uvx ruff format src` → formatado.
- `databricks bundle validate --target dev` → **Validation OK!**

## Decisões de design desta wave

- **Persistência na W1 = MLflow, não volume ainda.** `pragmatiq info` + env report não geram artefato pesado. O snapshot vai para o run MLflow (artefato `env_report.json`) e para o stdout do log. O volume UC entra na W2, quando houver `runs/` de verdade a persistir — aí resolvo o caminho prefixado (`/Volumes/workspace/dev_<user>_pragma_poc/artifacts`) de forma testada. Evita depender do preview de `environment_variables` agora (YAGNI).
- **pragmatiq via `dependencies`** sobre o AI env (torch 2.11 já presente). Só o pragmatiq é instalado no provisionamento; torch não reinstala.
- **stdout é a fonte garantida** do snapshot: se o `mlflow.log_*` falhar (run não ativo no meu processo), o relatório ainda aparece no log da task, como na W0.

## Comandos para VOCÊ rodar

```bash
databricks bundle deploy --target dev
databricks bundle run w1_preparo --target dev
```

Esperar ~40–60 min (provisionamento da A10G, como na W0). O `pragmatiq[train]` será
baixado no setup do ambiente — é aqui que medimos se a rede restrita deixa instalar.

## Resultado do run (PREENCHIDO 2025-12-21)

Run `w1_preparo` **SUCCESS** (~30 min total; user code 37.3s, setup do ambiente 6.2s).
job_run 427641331374812, task run_id 548333018524351, mlflow cbb3683d250f47b0a48ddf53105d6222.
Medições completas em `docs/measurements/w1_env.md`.

- [x] `deploy` OK.
- [x] `run` **SUCCESS**.
- [x] **`pragmatiq[train]` instalou** — via `uv`, 81 resolvidos, 2 instalados (pragmatiq 1.1.0 + lmdb 3.0.0), 6s. Rede restrita **não** bloqueou.
- [x] `pragmatiq info` imprimiu device/precisão/extras.
- [x] **flash_attn**: **importável, 2.8.3** (já no AI env). attention_backend cuda/bf16 = flash.
- [x] **pragmatiq**: 1.1.0
- [x] precisão resolvida: **bf16** (inference_precision; treino será bf16-mixed).
- [x] env_report registrado no MLflow (confirma run ativo no processo).
- [x] tempo: setup 6.2s vs ~30 min de provisionamento → provisionamento domina.

## Itens [VALIDAR] que esta wave fecha

- `pip install pragmatiq[train]` sob rede restrita → **SIM, instala** (6s via uv).
- flash-attn importável no AI env → **SIM, 2.8.3** → a arm flash vs SDPA da W4 é executável.
- Precisão resolvida pelo pragmatiq na A10G → **bf16**.
- VRAM prática: **~22.1 GiB** disponível ao processo (vs 23.69 GB total) → teto para batch na W3.
- Limites de sessão/quota: run rodou normal; sem mensagem de quota observada nesta execução.
