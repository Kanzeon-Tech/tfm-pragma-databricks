# Medições — W2 smoke test (quickstart)

Medido por mim em 2025-12-21. Run `w2_smoke` **SUCCESS** (2ª tentativa, após o fix do disco local).

- job_run: 1037727443267852 · task run_id: 541858473204303
- mlflow_run: 6e4ce4b8d16740dfa8189427bcd409a0 (experimento `tfm-pragma-poc`)
- comando: `pragmatiq quickstart --n-users 2000 --max-steps 80`
- disco de trabalho: `/tmp` (549G livres); artefatos copiados para o volume UC.

## Tempo e recursos

| Métrica | Valor |
|---------|-------|
| wall clock (quickstart, user code) | **342 s** (~5.7 min) |
| time in container | 6m 36s |
| install pragmatiq | 7.3 s |
| **pico de VRAM** | **571 MiB** (~0.56 GiB) |
| precisão | bfloat16 AMP (confirmado no log: "Using bfloat16 Automatic Mixed Precision") |

Fases: tokenizer fit 36s · tokenização 2000 users 121s (~16.5 user/s) · pré-treino 80 steps ·
embed 1701 batches 71s · baseline features 54s.

## Treino (80 steps, modelo nano)

| step | loss | mlm_acc | tok/s |
|------|------|---------|-------|
| 1 | 7.4250 | 0.001 | 1.730 |
| 40 | 6.8622 | 0.006 | 40.604 |
| 80 | 6.5193 | 0.004 | 59.383 |

tok/s rampa ao longo dos steps (aquecimento: JIT/alloc/cache). O número estável só aparece
em treinos mais longos (W3).

## Probe vs baseline

| | probe (gbdt) | baseline (contagens) |
|---|---|---|
| ROC-AUC | 0.516 | 0.405 |
| PR-AUC | 0.0317 | 0.0261 |
| accuracy | 0.969 | — |

n_test=519, prevalence=0.030 (task default_12m).

## Leitura honesta do resultado

- **Isto NÃO é um resultado de qualidade de modelo.** AUC 0.516 ≈ acaso; o baseline 0.405
  está abaixo de 0.5. Esperado: 80 steps + modelo nano + 2000 users não aprendem sinal.
  O objetivo da W2 é só **provar que o pipeline roda fim-a-fim** — e roda.
- Referência do README do pragmatiq (hardware diferente, 8×A100): quickstart `--n-users 2000
  --max-steps 80` em **311 s**; aqui foi **342 s** numa única A10G. Mesma ordem de grandeza —
  o quickstart nano é CPU/IO-bound (tokenização e embed dominam), não GPU-bound, então a
  diferença de GPU importa pouco aqui.
- A accuracy alta (0.969) é enganosa numa base com prevalência 0.03 (prever sempre "não"
  já dá ~0.97). Por isso PR-AUC é a métrica honesta, e ela mal supera o baseline — coerente
  com um modelo que ainda não aprendeu.

## Persistência (volume UC)

Artefatos copiados para `/Volumes/workspace/dev_<user>_pragma_poc/artifacts/w2_smoke/`:
dados sintéticos (`raw/` com events/profiles/transfers + 7 label tables), run do pragmatiq
(`runs/quickstart/` com `metrics.jsonl`, `meta.json`, `run.yaml`, tokenizer, e
`checkpoints/last.pt`). O checkpoint persistido é a base para o resume da W5.

## Itens [VALIDAR] fechados

- Pipeline completo do pragmatiq roda na A10G → **SIM** (tokenizer→pretrain→embed→probe).
- Rodar em disco local + copiar para o volume → **funciona** (contorna o SIGBUS do FUSE).
- Referência de tempo do quickstart na A10G → 342s (vs 311s em 8×A100; quickstart é IO-bound).
- Pico de VRAM do nano → ~0.56 GiB (piso; a medição relevante de capacidade vem na W3).
