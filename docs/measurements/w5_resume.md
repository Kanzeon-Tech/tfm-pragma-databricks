# Medições — W5 checkpoint e resume

Medido por mim em 2025-12-21. Run `w5_resume` **SUCCESS** (~13 min).

- job_run: 180414069450696
- config: small, max_steps 100, seed 0, **deterministic: true (fp32)**.
- artefatos no volume: `w5_resume/compare.json`, `w5_cont_metrics.jsonl`, `w5_resume_metrics.jsonl`.

## Resultado: resume é bit-exato

```json
{ "max_abs_loss_diff": 0.0, "bit_exact": true, "within_1e-3": true }
```

O treino interrompido e retomado com `--resume auto` reproduz o treino contínuo **dígito a
dígito** (diferença de loss = 0.0 em todos os steps em comum). Confirma empiricamente o que o
README afirma (Resume semantics + Determinism): o checkpoint captura modelo, otimizadores,
scheduler, posição do sampler e estados RNG, então o resume continua a mesma trajetória.

## Evidência da execução

| fase | o que aconteceu |
|------|-----------------|
| contínuo (`w5_cont`) | 100 steps do zero, fp32 determinístico |
| interrompido (`w5_resume`) fase 1 | treinou até ~step 15, **morto por `kill -9`** com checkpoint presente |
| interrompido fase 2 | `--resume auto` carregou o checkpoint e seguiu de ~step 20 até 100 |
| comparação | steps em comum 1..100, **max_abs_loss_diff = 0.0** |

Prova visual (losses idênticas após o resume):
- step 50: contínuo 5.1825 · resume 5.1825
- step 55: contínuo 5.2677 · resume 5.2677

## Nota sobre determinismo (README)

- **fp32 determinístico** (`deterministic: true`): resume **bit-exato** — confirmado aqui.
- **bf16-mixed** (default): seria estável a **~1e-3**, não bit-exato (o backward bf16 não tem
  implementação determinística upstream). Por isso o teste usa fp32: é o único modo em que
  "bit-exato" é uma afirmação verificável. Em produção bf16, a garantia é "mesma trajetória a
  ~1e-3", suficiente para retomar um treino, não para reprodução bit-a-bit.

## Itens [VALIDAR] fechados

- O `--resume` preserva estado (modelo/otimizador/sampler/RNG) — **SIM**, bit-exato.
- Determinismo fp32 bit-exato no resume — **confirmado** (max_abs_loss_diff = 0.0).
