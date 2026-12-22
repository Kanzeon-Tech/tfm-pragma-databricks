# Medições — W1 preparo (pragmatiq info + env report)

Medido por mim em 2025-12-21. Run `w1_preparo` SUCCESS (~30 min total, user code 37.3s).

- job_run: 427641331374812 · task run_id: 548333018524351
- mlflow_run: cbb3683d250f47b0a48ddf53105d6222 (experimento `tfm-pragma-poc`)

## Instalação do pragmatiq (fonte: log do setup do ambiente)

- `pragmatiq[train]>=1.1.0,<1.2` instalado via **uv** sobre o AI env `databricks_ai_v6`.
- 81 pacotes resolvidos; só **2 instalados**: `pragmatiq==1.1.0` e `lmdb==3.0.0` (o resto já vinha no AI env).
- Tempo de instalação: **6.2s**. Setup total do ambiente: 6.2s.
- **[VALIDAR] fechado**: a rede restrita do Free Edition **não bloqueia** a instalação do pragmatiq. Risco afastado para as próximas ondas.

## `pragmatiq info` (o que o pragmatiq vai usar)

| Campo | Valor |
|-------|-------|
| pragmatiq | 1.1.0 |
| python | 3.12.3 |
| torch | 2.11.0+cu130 |
| device | cuda (NVIDIA A10G) |
| cuda version | 13.0 |
| **inference_precision** | **bf16** |
| **flash_attn** | **importável, 2.8.3** |
| attention_backend cuda/bf16 | **flash** (varlen kernel) |
| attention_backend cpu/fp32 | sdpa |

Extras importáveis: `lightning` (train), `transformers` (text), `lightgbm` (gbdt).
Não importáveis (não instalados): onnxruntime/onnxscript (serve), torch_geometric (aml),
wandb (tracking), streamlit (demo), s3fs/gcsfs/adlfs (cloud fs), tritonclient.

## VRAM: duas medidas (importante para a W3)

| Fonte | Valor | O que é |
|-------|-------|---------|
| `torch.cuda.get_device_properties` | 23.69 GB | memória total do device |
| `pragmatiq info` (`memory_gib`) | 22.1 GiB | memória prática disponível ao processo |

A diferença é GiB vs GB + reserva do driver/contexto CUDA. **Teto prático para planejar
batch/token_budget na W3 ≈ 22 GiB**, não 24.

## env_report.py

- Rodou e **registrou no MLflow** (`env_report.json` + params). Confirma que há run ativo
  no processo da task — bom, a observabilidade via MLflow funciona para as próximas ondas.

## Fatos para as próximas ondas

- **flash-attn 2.8.3 já disponível** → a comparação flash vs SDPA da W4 é executável
  (`PRAGMATIQ_DISABLE_FLASH=1` força SDPA). Não precisa instalar wheel manualmente.
- **bf16 nativo** (capability 8.6) → o treino bf16-mixed do pragmatiq roda sem workaround.
- Instalação do pragmatiq é barata (6s) → cada run de GPU carrega ~30-60 min de
  provisionamento + ~6s de deps; o provisionamento domina.
- O AI env `databricks_ai_v6` cobre quase todas as deps → `dependencies` fica enxuto.
