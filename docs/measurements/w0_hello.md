# Medições — W0 hello-world de GPU

Medido por mim em 2025-12-21, run da task `hello` (SUCCESS).

- job_id: 427678022809787
- job_run: 177880107819949 · task run_id: 991180780201810
- mlflow_run: 60f4a03bec6c46e49f19d985fa7e299b (experimento `tfm-pragma-poc`)

## Ambiente resolvido (fonte: log da task, `databricks-ai` env)

| Campo | Valor |
|-------|-------|
| python | 3.12.3 |
| torch | 2.11.0+cu130 |
| cuda_available | True |
| torch_cuda_build | 13.0 |
| gpu_name | **NVIDIA A10G** |
| gpu_vram_gb | **23.69** |
| gpu_capability | 8.6 |
| base_environment | workspace-base-environments/databricks_ai_v6 |

## Tempo

| Métrica | Valor |
|---------|-------|
| User code (script) | 8.2 s |
| Time in container | 8.2 s |
| Environment setup | 0.0 s (databricks-ai já tinha tudo) |
| execution_duration (task, total) | ~3818 s (~64 min) |

**Observação (premissa→fato):** a diferença entre "user code 8.2s" e "execution_duration ~64min"
é o **provisionamento/fila da A10G**, não execução. O overhead de subir a GPU domina runs curtos.
Já visto no run anterior (~43 min). Implicação para as próximas waves: agrupar trabalho por run,
evitar muitos runs curtos, e contar esse overhead no planejamento de quota/tempo.

## [VALIDAR] fechados

1. `ai_runtime_task` roda no Free Edition → **SIM**.
2. GPU/VRAM → **NVIDIA A10G, 23.69 GB** (o briefing assumia "A10 24 GB"; é a variante **A10G** com ~24 GB).
3. torch do ambiente → **2.11.0** no AI env `databricks_ai_v6` (≥ 2.6 exigido pelo pragmatiq).

## Fatos para o relatório

- O Standard env (v6) **não** traz torch; só o AI env (`base_environment`) traz. (doc v6, 2025-12-21)
- A10G capability 8.6 → suporta bf16 nativo (relevante para o treino bf16-mixed do pragmatiq).
- CUDA 13.0 no ambiente. flash-attn, se instalado, precisa de wheel compatível com torch 2.11 / cu130
  (a validar na W1/W4; o README do pragmatiq valida contra torch 2.8/cu12 — build diferente).
