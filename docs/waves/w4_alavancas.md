# Wave 4 — Alavancas

> Log operacional. Data de construção: 2025-12-21.
> Gate: 4 comparações, um fator por vez, com diferença em tokens/s e VRAM.

## O que foi construído

| Arquivo | Papel |
|---------|-------|
| `src/poc/configs/pretrain.w4base.yaml` | Base dos arms: small, 100 steps, seed 0, bf16, flash, tb 16384, ga 1. |
| `src/poc/make_config.py` | Gera o config de cada arm a partir do base + 1 override (DRY). Com 2 testes. |
| `scripts/w4_levers.sh` | Orquestra todos os arms numa task/compute; acumula resultados em `arms.jsonl`. |
| `resources/w4_levers.job.yml` | Um job, uma task. |

## Arms (um fator por vez, base = small)

| arm | fator mudado | vs base |
|-----|--------------|---------|
| `base` | — (referência) | bf16, flash, tb 16384, ga 1 |
| `fp32` | `deterministic: true` | bf16 → fp32 |
| `no_flash` | `PRAGMATIQ_DISABLE_FLASH=1` | flash → SDPA |
| `tb8192` | `token_budget: 8192` | batch menor |
| `ga4` | `grad_accum_steps: 4` | gradient accumulation |
| `large_ga8` (extra) | large + `token_budget 4096` + `grad_accum 8` | responde o OOM da W3 |

Cada arm mede `tokens_per_sec_stable_median` e `vram_peak_gb` (de `metrics.jsonl`), com os
demais fatores fixos. O `large_ga8` testa se o preset que não coube na W3 passa a caber ao
baixar token_budget e subir grad_accum (o que o próprio pragmatiq sugeriu no OOM).

## Decisões de design

- **small como base**: treina em ~40s, então 6 arms cabem em poucos minutos de trabalho +
  1 provisionamento. Medir alavancas não precisa do medium.
- **1 task, 1 compute** (como W3): evita pagar provisionamento por arm.
- **Configs gerados do base + override**: um só lugar define o baseline; cada arm declara só
  sua diferença. Fator explícito no log.
- **fp32 via `deterministic: true`**: é o caminho que o README documenta para forçar fp32
  no treino GPU (o `PRAGMATIQ_INFERENCE_PRECISION` é só inferência).

## Verificações locais (2025-12-21)

- `uvx ruff check src tests` → All checks passed.
- `uvx --with pytest --with pyyaml pytest -q` → 5 passed.
- `bash -n scripts/w4_levers.sh` → OK.
- `databricks bundle validate --target dev` → Validation OK.

## Comando para VOCÊ rodar

```bash
databricks bundle deploy --target dev
databricks bundle run w4_levers --target dev
```

Acompanhar: `scripts/watch_run.sh w4_levers`

## Incidente e fix (2025-12-21)

Dois runs falharam com `OSError: [Errno 29] Illegal seek`, sempre na **coleta do resumo**,
nunca no treino (todos os arms treinaram certo). Diagnóstico em duas camadas:

1. **1ª falha (run 695240557917310)**: heredoc Python (`python - <<'PY'`) lê do stdin, que
   no `ai_runtime_task` ficou não-seekável após o subshell do pretrain. Fix: trocar por
   `python -m poc.measure --arm` (sem stdin).
2. **2ª falha (run 1011070157348139)**: o `Illegal seek` voltou, agora no `print` do measure.
   Causa real: eu fazia `... >> "$DEST/arms.jsonl"` com `$DEST` no **volume UC (FUSE)**, e
   **append/seek sobre FUSE não é suportado** — mesma família do SIGBUS da W2. Fix: acumular
   o `arms.jsonl` em **disco local** (`$WORK`) e copiar para o volume só no fim (cópia, não
   append).

### Regra consolidada (vale para as próximas ondas)

O volume UC (FUSE) não suporta `mmap` (W2) **nem append/seek** (W4). Regra: todo arquivo é
escrito/alterado em **disco local**, e o volume recebe só **cópias finais** (`cp`), nunca
append nem mmap.

### Dados parciais já colhidos (dos runs que falharam)

| arm | tokens/s (window, step 100) | pico VRAM | loss_last |
|-----|------------------------------|-----------|-----------|
| base (bf16, flash) | ~151.119 | 0.94 GB | 5.01 |
| fp32 (`deterministic: true`) | 75.118 | 1.84 GB | 5.02 |

**bf16 vs fp32**: bf16 ~**2× mais rápido**, ~**metade** da VRAM. Ganho do mixed precision,
medido na A10G. (A reconfirmar no run completo pós-fix, com os 6 arms.)

## Resultado completo (SUCCESS — 3ª tentativa, 2025-12-21)

Run `524026772949102` **SUCCESS**. Os 5 arms mediram; `large_ga8` deu OOM (registrado).
Tabela e leitura completas em `docs/measurements/w4_levers.md`. Resumo:

| arm | tokens/s | VRAM (GB) | Δ vs base |
|-----|----------|-----------|-----------|
| base (bf16, flash) | 139.125 | 0.937 | — |
| fp32 | 76.324 | 1.844 | −45% tok/s, +97% VRAM |
| no_flash (SDPA) | 133.321 | 1.130 | −4% tok/s, +21% VRAM |
| tb8192 | 93.623 | 0.499 | −33% tok/s, −47% VRAM |
| ga4 | 196.309 | 0.982 | +41% tok/s, +5% VRAM |
| large_ga8 | OOM step 25 | — | não cabe estável |

Destaques: **bf16 ~2× mais rápido e metade da VRAM** que fp32; **grad_accum 4 dá +41% tok/s**
sem custo de memória; **token_budget 8192 corta 47% da VRAM**; flash economiza VRAM (+21% sem
ele) mais do que acelera neste modelo pequeno. large treina 24 steps com as alavancas no
limite, mas não cabe estável → teto = medium.

### Gate da W4: PASSOU (4 alavancas medidas, um fator por vez, Δ tok/s e Δ VRAM).

## Itens [VALIDAR] fechados

- bf16/fp32, flash/SDPA, token_budget, grad_accum em tok/s e VRAM — **medido**.
- large com ga alto + tb baixo — **quase cabe** (24 steps, OOM step 25); maior estável = medium.
