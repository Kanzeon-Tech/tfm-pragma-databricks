# Wave 5 — Checkpoint e resume

> Log operacional. Data de construção: 2025-12-21.
> Gate: run interrompido retoma do checkpoint; estado e determinismo preservados (README: Resume semantics, Determinism).

## O que foi construído

| Arquivo | Papel |
|---------|-------|
| `src/poc/configs/pretrain.w5.yaml` | Config único (max_steps 100, seed 0, **deterministic: true** = fp32), para o resume ser bit-exato. checkpoint_every_min mínimo (grava cedo). |
| `src/poc/compare_runs.py` | Compara as curvas de loss de dois runs por step; reporta max_abs_loss_diff, bit_exact, within_1e-3. Com 3 testes. |
| `scripts/w5_resume.sh` | 1) treino contínuo; 2) treino interrompido (kill após checkpoint) + `--resume auto`; 3) compara. |
| `resources/w5_resume.job.yml` | Um job, uma task. |

## Como o teste funciona

1. **Contínuo** (`w5_cont`): 100 steps do zero, fp32 determinístico.
2. **Interrompido** (`w5_resume`): inicia o pretrain em background; quando `last.pt` existe e
   há ≥4 steps logados, mata o processo (`kill -9`); depois `--resume auto` até 100.
3. **Compara** `w5_resume` vs `w5_cont` nos steps em comum. Em fp32 determinístico, o README
   garante **bit-exato** (max_abs_loss_diff = 0). bf16 seria só ~1e-3 (por isso usamos fp32).

## Decisões de design

- **Mesmo `max_steps` (100) nos dois runs**: o horizonte do cosseno depende de max_steps; se
  o run interrompido usasse um horizonte diferente, o scheduler divergiria e o teste bit-exato
  não valeria. Condição necessária do teste.
- **deterministic: true (fp32)**: único modo em que o resume é bit-exato (README). Custa
  throughput (visto na W4: fp32 ~2× mais lento), aceitável para o teste.
- **Interrupção real por kill**, não max_steps parcial: testa o mecanismo de resume de fato,
  não só "continuar um treino". Risco: se o kill pegar no meio da escrita do checkpoint, o
  last.pt corrompe — mitigado esperando ≥4 steps (há um checkpoint íntegro anterior).
- **FUSE**: trabalho em disco local; só `compare.json` e os metrics copiados ao volume (cp).

## Verificações locais (2025-12-21)

- `uvx ruff check src tests` → All checks passed.
- `uvx --with pytest --with pyyaml pytest -q` → 8 passed (3 novos de compare_runs).
- `bash -n scripts/w5_resume.sh` → OK.
- `databricks bundle validate --target dev` → Validation OK.

## Comando para VOCÊ rodar

```bash
databricks bundle deploy --target dev
databricks bundle run w5_resume --target dev
```

Acompanhar: `scripts/watch_run.sh w5_resume`

## Resultado (SUCCESS 2025-12-21)

Run `180414069450696` **SUCCESS** (~13 min). Resultado: **resume bit-exato**.

- [x] contínuo rodou 100 steps (fp32 determinístico).
- [x] interrompido: morto por `kill -9` após ~step 15, com checkpoint presente.
- [x] `--resume auto` carregou o checkpoint e completou até 100 (retomou ~step 20).
- [x] **max_abs_loss_diff = 0.0** (resume vs contínuo, steps em comum).
- [x] **bit_exact = true** (fp32 determinístico, como o README promete).

Prova visual: step 50 loss 5.1825 (contínuo) = 5.1825 (resume); step 55 5.2677 = 5.2677.
Medições completas em `docs/measurements/w5_resume.md`.

### Gate da W5: PASSOU (resume preserva estado; bit-exato em fp32 determinístico).

## Itens [VALIDAR] fechados

- O `--resume` do pragmatiq preserva estado — **SIM**, bit-exato.
- Determinismo fp32 bit-exato no resume — **confirmado** (diff 0.0). bf16 seria ~1e-3 (README).
