# tfm-pragma-databricks

POC de aprendizado: treinar um modelo fundacional de eventos estilo PRAGMA (encoder
bidirecional com MLM sobre eventos chave-valor-tempo) usando a biblioteca
[`pragmatiq`](https://github.com/dynamiq-ai/pragmatiq) (Apache-2.0) no **Databricks
Free Edition** com serverless GPU (A10G). Objetivo: **aprender e medir**, não buscar o
melhor modelo. Uso pessoal, sem fins comerciais, só com dados sintéticos.

## Como está organizado

- **Spec-driven**: requisitos, design e plano de tarefas em `.kiro/specs/pragmatiq-poc/`
  (aprovados antes de codar).
- **Bundle-first**: todo recurso é um Databricks Asset Bundle (`databricks.yml` +
  `resources/*`), rodado por `databricks bundle run` e removido por `databricks bundle destroy`.
- **Entrega em ondas**: cada onda é testável sozinha e termina com um log narrativo
  (`docs/waves/`) + medições (`docs/measurements/`).

## Ondas

| Onda | Entrega | Status |
|------|---------|--------|
| W0 | Fundação do bundle + hello-world de GPU | ✅ concluída |
| W1 | Preparo: `pragmatiq info`, snapshot de ambiente, persistência em volume UC | ✅ concluída |
| W2 | Smoke test: pipeline do pragmatiq numa escala mínima | ✅ concluída |
| W3 | Baseline: presets `small`/`medium`, maior preset que cabe na A10G | ✅ concluída |
| W4 | Alavancas: bf16/fp32, flash-attn, batch, gradient accumulation | ✅ concluída |
| W5 | Checkpoint e resume | ✅ concluída |
| W6 | Avaliação (probe vs baseline) + comparação conceitual + relatório | ✅ concluída |

## Ambiente confirmado (W0, 2025-12-21)

- GPU **NVIDIA A10G, 23.69 GB**, capability 8.6 (bf16 nativo).
- torch **2.11.0+cu130** (CUDA 13) no ambiente `databricks_ai_v6`.
- `ai_runtime_task` funciona no Free Edition; volume UC criável via bundle.
- Provisionar a GPU leva ~40–60 min por run (o código em si roda em segundos).

## Como rodar

1. Instalar e autenticar o Databricks CLI — ver [`docs/setup-cli.md`](docs/setup-cli.md).
2. Da raiz do repo:
   ```bash
   databricks bundle validate --target dev
   databricks bundle deploy   --target dev
   databricks bundle run w0_hello_gpu --target dev
   databricks bundle destroy  --target dev   # teardown
   ```

## Onde olhar

- Especificação: `.kiro/specs/pragmatiq-poc/{requirements,design,tasks}.md`
- Log de cada onda: `docs/waves/`
- Medições: `docs/measurements/`
- Licenças e proveniência: `docs/licenses.md`
- Relatório final: `docs/report.md` (gerado na W6)

## Acompanhar um run

```bash
scripts/watch_run.sh w2_smoke     # por nome do job (aceita w2-smoke, "w2", etc.)
scripts/watch_run.sh              # último run entre todos os jobs do projeto
scripts/watch_run.sh <run_id>     # run específico
```
Mostra estado, tempo decorrido e, quando disponíveis, métricas MLflow e o tail do stdout.
O stdout do job só aparece perto do fim; o progresso ao vivo (loss/tok/s) vem via
`src/poc/mlflow_pump.py`, usado nos treinos a partir da W3.

## Escopo e limites

Dados só sintéticos do pragmatiq. Nenhum dado real. Nenhum recurso pago fora do Free
Edition. As referências de throughput do README do pragmatiq foram medidas em A100 e
**não** valem para a A10G — todas as medições aqui são próprias, datadas.
