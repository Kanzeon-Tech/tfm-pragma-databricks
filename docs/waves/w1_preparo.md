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

## Resultado do run (PREENCHER após rodar)

- [ ] `deploy` OK?
- [ ] `run` SUCCESS ou FAILED? (se FAILED, qual erro)
- [ ] **`pragmatiq[train]` instalou?** (sim / não + mensagem) — resolve [VALIDAR] rede restrita
- [ ] `pragmatiq info` imprimiu device/precisão/extras?
- [ ] **flash_attn**: importável? (sim/versão / não)
- [ ] **pragmatiq**: versão instalada
- [ ] precisão resolvida: bf16-mixed (esperado em CUDA) / fp32
- [ ] env_report registrado no MLflow? (ou só no stdout)
- [ ] tempo de setup do ambiente (instalação) vs provisionamento

## Itens [VALIDAR] que esta wave fecha

- `pip install pragmatiq[train]` sob rede restrita — **pendente do run**.
- flash-attn importável no AI env (torch 2.11/cu130) — **pendente do run** (decide a arm de flash-attn na W4).
- Precisão resolvida pelo pragmatiq na A10G — **pendente do run**.
- Limites de sessão/quota observados na prática — observação contínua.
