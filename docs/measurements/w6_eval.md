# Medições — W6 avaliação (probe vs baseline)

Medido por mim em 2025-12-21. Run `w6_eval` **SUCCESS** (~33 min; user code 27m39s — o
treino de 1500 steps + embed + baseline dominam).

- job_run: 67808596401275 · mlflow: (experimento `tfm-pragma-poc`)
- treino: medium, 1500 steps, seed 0, bf16, 10k users. loss 7.x → **2.92**, mlm_acc final ~0.35.
- task: default_12m (risco de crédito, forecast com eval_ts).

## Resultado: probe vs baseline de contagens

| métrica | probe (gbdt) | baseline (contagens) |
|---------|--------------|----------------------|
| **ROC-AUC** | **0.627** | 0.476 |
| **PR-AUC** | **0.063** | 0.023 |
| accuracy | 0.975 | — |

n_test = 2526 · prevalence = 2.47% · ambos usam o mesmo classificador (gbdt), então o gap
reflege a **representação** (embedding do pragmatiq vs contagens cruas), não a família do modelo.

## Leitura (fato + limites)

- **O modelo captura sinal real de crédito.** ROC-AUC 0.627 > baseline 0.476 (o baseline ficou
  abaixo de 0.5 — contagens cruas quase não informam nesta base), e PR-AUC ~2.7× o baseline.
  Com o treino mais longo (1500 steps) o sinal apareceu — contraste com a W2 (80 steps, AUC
  0.516 ≈ acaso). Mais pré-treino → embedding mais útil, como esperado.
- **Está longe do README (AUC ~0.72).** Esperado e explicável: nossos dados são 10k users (vs
  50k), 1500 steps (vs 2000), vocab 1289 (vs ~28k). Não buscamos o número do paper; buscamos
  ver o sinal emergir e medir o gap sobre o baseline. O gap existe e é consistente.
- **Limites da conclusão** (honestos):
  - Dados **sintéticos** do pragmatiq — sinal provavelmente mais "aprendível" que o real.
  - **Escala pequena** (10k users, modelo medium sub-vocab) — não generaliza para produção.
  - PR-AUC baixo em termos absolutos (0.063) porque a prevalência é 2.5% — o headline honesto
    é o **gap relativo** sobre o baseline, não o valor absoluto.
  - Single-run, seed única. Sem intervalo de confiança.

## Itens [VALIDAR] fechados

- Que sinal o modelo captura vs baseline de contagens — **captura sinal de crédito**
  (ROC-AUC 0.627 vs 0.476; PR-AUC 0.063 vs 0.023).
- Limites: sintético, escala pequena, single-seed — registrados acima.
