# Medições — W3 baseline (small, medium)

Medido por mim em 2025-12-21. Run `w3_baseline` **SUCCESS** (1 job, 1 task, 1 compute).

- job_run: 1084855651455566 · task run_id: 112878014195124
- mlflow_run: e2177c8638dc44fa87bac79fcad24b11 (experimento `tfm-pragma-poc`)
- dados: 10k users sintéticos, seed 0, tokenizados uma vez (prepare pulado por idempotência).
- treino: 150 steps, seed 0, token_budget 16384, grad_accum 1, bf16-mixed.

## Resultados por preset

| métrica | small | medium |
|---------|-------|--------|
| **n_params (medido)** | 3.839.808 | 79.687.680 |
| dim | 192 | 512 |
| depths (profile/event/history) | 1/5/2 | 3/16/6 |
| vocab_size | 1289 | 1289 |
| **tokens/s** (mediana estável) | **145.254** | **39.389** |
| tokens/s (máx) | ~145k | 40.597 |
| **pico VRAM** | **0.94 GB** | **7.19 GB** |
| loss (150 steps) | 7.14 → 4.78 | 7.21 → 3.80 |
| mlm_acc final | ~0.17 | ~0.29 |
| wall clock (treino) | 43 s | 66 s |

**Definição de tokens/s**: `tokens_per_sec_window` do pragmatiq (tokens processados no
forward por segundo, janela deslizante); reporto a mediana da 2ª metade dos steps para
descartar o aquecimento inicial. Fonte: `metrics.jsonl`, medido por mim 2025-12-21.

## n_params não bate com o README — e por quê (fato, não erro)

O README do pragmatiq nomeia small ~9.1M e medium ~94M **a ~28k de vocab**. Medi 3.84M e
79.7M porque nosso **vocab é 1289** (dados sintéticos de 10k users geram menos valores
distintos que os ~28k do README). A tabela de embeddings é tied (compartilhada com a MLM
head) e escala com `vocab × dim`:
- small: (28000 − 1289) × 192 ≈ 5.1M params a menos → 9.1M − 5.1M ≈ 4.0M ≈ os 3.84M medidos.
- Os **depths batem exatamente** com o README (small 1/5/2, medium 3/16/6), confirmando que
  o preset arquitetural está correto; só o vocab (logo, a embedding table) difere.

## Maior preset que cabe na A10G

A A10G tem ~22 GiB úteis (W1). Medições:
- small: 0.94 GB · medium: 7.19 GB · **large: OOM** (não cabe).

**large deu CUDA out of memory no step 0** (run 354392105769593, 2025-12-21). Mensagem do
próprio pragmatiq:
> CUDA OOM on a 14500-token micro-batch at step 0; lower token_budget (currently 16384) or
> raise grad_accum_steps, or use a larger GPU.

Ou seja: large (dim 1024, ~940M nominais) não cabe na A10G com `token_budget=16384` e
`grad_accum=1`. O estouro no step 0 é alocação de ativações/otimizador do forward inicial.

**Conclusão: o maior preset que cabe na A10G (~22 GiB) é o `medium`** (7.19 GB, com folga).
Por quê: a memória de treino = pesos + gradientes + estados do otimizador (Muon/AdamW) +
ativações do forward packed. medium (~80M params aqui) usa 7.19 GB; large tem ~10× os
params, e só os estados do otimizador + pesos + ativações do primeiro micro-batch já
estouram os 22 GiB.

**A alavanca para tentar encaixar o large** (sem GPU maior) é o que o próprio pragmatiq
sugere: baixar `token_budget` (menos tokens por forward = menos ativações) ou subir
`grad_accum_steps` (mantém o batch efetivo com micro-batches menores). A W4 mede exatamente
essas alavancas — mas mesmo assim o large pode não caber, porque o piso de params+otimizador
independe do batch.

## Observações

- **tokens/s**: small (145k) >> medium (39k). Esperado: medium tem ~20× mais params e
  camadas, então cada forward processa menos tokens/s. Ambos bem acima do que a A10G precisa
  para o nosso batch — não é GPU-bound no limite.
- **loss desce de verdade** (7.1→4.8 small, 7.2→3.8 medium) e mlm_acc sobe (medium chega a
  ~0.45 em alguns steps). Com 150 steps é só sinal de que o treino aprende, não convergência.
- **Progresso ao vivo**: o `mlflow_pump` espelhou os steps para o MLflow durante o treino
  (visível via `watch_run.sh w3_baseline`). Funcionou como desenhado.
- **Idempotência confirmada**: o run reusou o `w3_data/tokenized` do run anterior (que
  falhou no config); o log mostra `[skip] dados já tokenizados`. Prepare não repetiu.

## Itens [VALIDAR] fechados

- n_params reais: small 3.84M, medium 79.7M (menores que o nominal por causa do vocab 1289).
- throughput/VRAM small e medium na A10G: medidos (acima).
- **large cabe? NÃO** — OOM no step 0 (run 354392105769593). O maior preset que cabe é **medium**.
