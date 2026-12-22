# Wave 6 — Avaliação + comparação conceitual + relatório

> Log operacional. Data de construção: 2025-12-21.
> Gate: probe vs baseline registrado; comparação pragma-ffm escrita; relatório final completo.

## O que foi construído (parte de execução, R6)

| Arquivo | Papel |
|---------|-------|
| `src/poc/configs/pretrain.w6.yaml` | medium, **1500 steps** (treino mais longo, para o probe ter sinal real — os anteriores eram curtos só para medir). bf16, seed 0. |
| `scripts/w6_eval.sh` | treina medium 1500 steps + roda `pragmatiq probe` (default_12m) vs baseline; persiste no volume. Idempotente. |
| `resources/w6_eval.job.yml` | um job, uma task. |

Partes de texto (R7, R8) escritas direto: `docs/pragma-ffm-comparacao.md` e `docs/report.md`.

## Decisões de design

- **Treino mais longo (1500 steps)**: o probe só é interpretável se o modelo aprendeu algo.
  Os treinos de W3/W4/W5 foram curtos (100–150 steps) para medir throughput/resume. O README
  do pragmatiq atinge AUC ~0.72 com 50k users / 2000 steps; aqui 10k users / 1500 steps —
  esperamos sinal **acima do baseline**, não o número do paper.
- **medium**: o maior preset que cabe estável (W3). bf16 (mais rápido; determinismo não
  importa para a avaliação).
- **default_12m**: a task de crédito que o quickstart já exercita; labels no volume (W3).
- **FUSE**: treino/probe em disco local; só `probe_out.txt` + metrics copiados ao volume.

## Verificações locais (2025-12-21)

- `uvx ruff check src tests` → All checks passed.
- `bash -n scripts/w6_eval.sh` → OK.
- `databricks bundle validate --target dev` → Validation OK.

## Comando para VOCÊ rodar

```bash
databricks bundle deploy --target dev
databricks bundle run w6_eval --target dev
```

Acompanhar: `scripts/watch_run.sh w6_eval` (treino de 1500 steps — o mlflow_pump mostra
loss/tok/s evoluindo).

## Resultado (SUCCESS 2025-12-21)

Run `67808596401275` **SUCCESS** (~33 min). Treino medium 1500 steps (loss 7.x → **2.92**,
mlm_acc ~0.35) + probe default_12m. Medições completas em `docs/measurements/w6_eval.md`.

| métrica | probe (pragmatiq) | baseline (contagens) |
|---|---|---|
| ROC-AUC | **0.627** | 0.476 |
| PR-AUC | **0.063** | 0.023 |

- [x] treino 1500 steps completou (loss desceu a 2.92 — bem abaixo dos treinos curtos).
- [x] **probe bate o baseline**: ROC-AUC 0.627 vs 0.476; PR-AUC ~2.7×.
- [x] sinal real de crédito captado (vs W2/80 steps que deu ~acaso). Longe do 0.72 do README
  (10k users vs 50k, 1500 vs 2000 steps, vocab menor) — esperado e explicado.

### Gate da W6 (avaliação): PASSOU. Comparação pragma-ffm (R7): escrita. Relatório (R8): escrito.

## Itens [VALIDAR] fechados

- Que sinal o modelo captura em dados sintéticos — **sinal de crédito**, bate o baseline.
- Limites (sintético, escala pequena, single-seed) — registrados em `docs/measurements/w6_eval.md`.
