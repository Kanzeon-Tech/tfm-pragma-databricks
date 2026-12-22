# Medições — W4 alavancas

Medido por mim em 2025-12-21. Run `w4_levers` **SUCCESS** (3ª tentativa; 2 falhas antes por
FUSE — ver `docs/waves/w4_alavancas.md`).

- job_run: 524026772949102
- base de todos os arms: preset **small**, 100 steps, seed 0, 10k users tokenizados (W3).
- tokens/s = `tokens_per_sec_stable_median` (mediana da 2ª metade dos steps, descarta
  aquecimento). VRAM = `max(gpu_mem_gb)` do `metrics.jsonl`. Fonte: medição minha, 2025-12-21.

## Tabela comparativa (um fator por vez vs o arm `base`)

| arm | fator mudado | tokens/s | VRAM (GB) | loss_last | Δ tok/s vs base | Δ VRAM vs base |
|-----|--------------|----------|-----------|-----------|------------------|-----------------|
| **base** | bf16, flash, tb 16384, ga 1 | 139.125 | 0.937 | 5.010 | — | — |
| fp32 | `deterministic: true` (fp32) | 76.324 | 1.844 | 5.015 | **−45%** | **+97%** |
| no_flash | `PRAGMATIQ_DISABLE_FLASH=1` (SDPA) | 133.321 | 1.130 | 5.013 | −4% | +21% |
| tb8192 | `token_budget: 8192` | 93.623 | 0.499 | 5.165 | −33% | **−47%** |
| ga4 | `grad_accum_steps: 4` | 196.309 | 0.982 | 5.036 | **+41%** | +5% |
| large_ga8 | large + tb 4096 + ga 8 | OOM (step 25) | — | — | — | — |

## Leitura por alavanca

**bf16 vs fp32** — o maior ganho isolado. bf16 é ~2× mais rápido (139k vs 76k) e usa metade
da VRAM (0.94 vs 1.84 GB). Confirma por que o pragmatiq usa bf16-mixed por padrão. fp32 só se
justifica para o determinismo bit-exato (README: fp32 determinístico vs bf16 ~1e-3).

**flash vs SDPA** — diferença de velocidade pequena neste modelo pequeno (−4%), mas SDPA usa
+21% de VRAM. O flash-attn varlen economiza memória (sem padding) mais do que acelera aqui; o
ganho de velocidade do flash tende a crescer com sequências/modelos maiores.

**token_budget (16384 → 8192)** — a alavanca de memória: VRAM cai 47% (0.94 → 0.50 GB), ao
custo de −33% tok/s (menos tokens por forward = menos paralelismo). É o que se usa para caber
um modelo maior numa GPU apertada.

**grad_accum (1 → 4)** — +41% tok/s com VRAM praticamente igual (micro-batch do mesmo
tamanho, batch efetivo 4×). O ganho de throughput vem de amortizar o overhead por optimizer
step; a memória não sobe porque o pico é o do micro-batch, não do batch efetivo. Lembrete do
README: grad_accum muda só o tamanho do passo de otimização, não a memória de pico.

## large na A10G — fecha a pergunta da W3

A W3 viu large dar OOM **no step 0** (tb 16384, ga 1). A W4 tentou as alavancas no limite
(tb 4096, ga 8) e o large **treinou 24 steps** (loss 7.25 → 4.69) antes de OOM **no step 25**:
> CUDA OOM on a 7767-token micro-batch at step 25; lower token_budget (currently 4096) or
> raise grad_accum_steps, or use a larger GPU.

**Conclusão**: baixar token_budget + subir grad_accum tira o large do OOM imediato e o põe a
treinar, mas ele **não cabe de forma estável** na A10G (~22 GiB) — estoura ao longo do run,
provável fragmentação (o erro sugere `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, não
testado). O teto prático de treino estável na A10G continua sendo o **medium**.

## Itens [VALIDAR] fechados

- Efeito de bf16/fp32, flash/SDPA, token_budget, grad_accum em tok/s e VRAM — **medido** (tabela).
- large cabe com grad_accum alto + token_budget baixo? — **quase**: treina 24 steps e OOM;
  não cabe estável. Maior preset estável = medium.
