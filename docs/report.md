# Relatório final — POC Event Foundation Model (pragmatiq + Databricks Free Edition)

Data: 2025-12-21. Autor da POC: pessoal, aprendizado, sem fins comerciais.
Consolida os logs de onda (`docs/waves/`) e as medições (`docs/measurements/`).
Notação: fato (com fonte), premissa, medição minha (com data).

## 1. O que a POC fez

Treinou um modelo fundacional de eventos estilo PRAGMA (encoder bidirecional, MLM sobre
eventos chave-valor-tempo) usando a biblioteca **pragmatiq 1.1.0** (Apache-2.0) no **Databricks
Free Edition** com serverless GPU (**NVIDIA A10G, 23.7 GB**), orquestrado por um **Databricks
Asset Bundle**. Objetivo: aprender e medir, não buscar o melhor modelo. Só dados sintéticos.

Entregue em 7 ondas (W0–W6), cada uma um job do bundle, com log narrativo e medições. Todas
as afirmações de performance são **medições minhas** na A10G; os números do README do pragmatiq
(medidos em 8× A100) servem só de referência e **não** são comparáveis.

## 2. O que funcionou

- **O bundle roda GPU no Free Edition.** `ai_runtime_task` em 1× A10G funciona após verificação
  por LinkedIn. Deploy/run/destroy via CLI. (W0)
- **pragmatiq instala barato** (~6 s via uv) sobre o AI environment v6; **flash-attn 2.8.3** já
  vem; precisão resolvida **bf16**. (W1)
- **Pipeline fim-a-fim** (synth → tokenize → pretrain → embed → probe) roda. (W2)
- **Baseline medido**: small e medium treinam; **medium é o maior preset que cabe** na A10G. (W3)
- **Alavancas medidas**, um fator por vez: bf16 ~2× fp32; grad_accum dá throughput de graça;
  token_budget é a alavanca de memória; flash economiza VRAM. (W4)
- **Resume bit-exato** confirmado empiricamente (fp32 determinístico, diff 0.0). (W5)
- **O modelo capta sinal real de crédito**: probe ROC-AUC 0.627 vs baseline 0.476. (W6)

## 3. O que travou (e como foi resolvido) — o mais valioso

| Incidente | Causa-raiz | Fix |
|-----------|-----------|-----|
| `No module named 'torch'` (W0) | `environment_version: '6'` seleciona o env **Standard**, que não traz torch | usar `base_environment: workspace-base-environments/databricks_ai_v6` (AI env, torch 2.11) |
| `unable to import src: is a directory` (W0) | artifact tgz mal declarado | `path: .` + `include: [src]` + `files: ./dist/code.tgz` |
| `Bus error` no quickstart (W2) | LMDB faz **mmap**; volume UC é **FUSE**, não suporta mmap | rodar em disco local, copiar artefatos ao volume |
| `FileNotFoundError` config (W3) | `configs/` fora de `src/`, não foi no tarball | mover para `src/poc/configs/` |
| `Illegal seek` heredoc (W4) | `python <<'PY'` lê stdin não-seekável na task | trocar por `python -m poc.measure --arm` |
| `Illegal seek` append (W4) | `>>` num arquivo no volume **FUSE** não suporta seek/append | acumular em disco local, `cp` final |
| `large coube` falso (W3) | `set -e` suspenso dentro de `if` deixou medir após OOM | capturar exit do pretrain explicitamente |

**Lição transversal**: o volume UC é FUSE — **sem mmap, sem append**. Regra consolidada: todo
I/O pesado/incremental em disco local; volume recebe só cópias finais. Dois incidentes (W2, W4)
custaram runs até eu generalizar isso — deveria ter feito na W2.

## 4. Tabela de medições (todas na A10G, 2025-12-21)

### Ambiente
| | valor |
|---|---|
| GPU | NVIDIA A10G, 23.69 GB (22.1 GiB úteis) |
| torch / CUDA | 2.11.0+cu130 / 13.0 · bf16 · flash-attn 2.8.3 |
| provisionamento por run | ~40–60 min (domina; o trabalho em si é segundos a minutos) |

### Presets (150 steps, seed 0, 10k users, vocab 1289)
| preset | n_params | tokens/s | pico VRAM | cabe? |
|--------|----------|----------|-----------|-------|
| small | 3.84M | 145.254 | 0.94 GB | sim |
| medium | 79.7M | 39.389 | 7.19 GB | sim |
| large | ~940M | — | — | **não (OOM)** |

n_params < nominal do README (9.1M/94M) porque vocab 1289 vs ~28k (embedding tied escala com vocab).

### Alavancas (base = small)
| arm | tokens/s | VRAM | efeito |
|-----|----------|------|--------|
| base (bf16, flash) | 139.125 | 0.94 GB | referência |
| fp32 | 76.324 | 1.84 GB | −45% tok/s, +97% VRAM |
| SDPA (sem flash) | 133.321 | 1.13 GB | −4% tok/s, +21% VRAM |
| token_budget 8192 | 93.623 | 0.50 GB | −33% tok/s, −47% VRAM |
| grad_accum 4 | 196.309 | 0.98 GB | +41% tok/s, VRAM ~igual |

### Resume (W5) e avaliação (W6)
| | valor |
|---|---|
| resume (fp32 determinístico) | **bit-exato**, max_abs_loss_diff 0.0 |
| probe default_12m (medium, 1500 steps) | ROC-AUC **0.627** vs baseline 0.476; PR-AUC 0.063 vs 0.023 |

## 5. O que aprendi

- **Serverless GPU no Free Edition é usável para POC**, mas o provisionamento (~40–60 min/run)
  domina o tempo; agrupar trabalho por run importa mais que otimizar o treino.
- **A A10G trata bem até ~80M params** (medium); o preset large/1B precisa de GPU maior ou
  multi-GPU — as alavancas (token_budget↓, grad_accum↑) adiam o OOM mas não o resolvem (large
  treinou 24 steps e estourou).
- **bf16 é o default certo**: ~2× o throughput do fp32 e metade da memória. fp32 só para o
  determinismo bit-exato.
- **grad_accum é almoço grátis** de throughput nesta escala (+41%) sem custo de VRAM.
- **O pragmatiq entrega o que promete** no resume (bit-exato) e capta sinal downstream mesmo
  em escala pequena.
- **FUSE é a pegadinha operacional** da plataforma — a maior fonte de incidentes.

## 6. Lista de [VALIDAR] — estado final

Todos os itens decisivos foram fechados por medição:
- ✓ `ai_runtime_task` roda no Free Edition (W0)
- ✓ GPU/VRAM: A10G 23.69 GB (W0)
- ✓ torch ≥ 2.6: 2.11.0 no AI env (W0/W1)
- ✓ `pragmatiq[train]` instala sob rede restrita: sim, 6 s (W1)
- ✓ flash-attn instalável: já vem (2.8.3) (W1)
- ✓ maior preset que cabe: medium; large OOM (W3)
- ✓ volume UC via bundle: sim (W0)
- ✓ resume preserva estado: bit-exato fp32 (W5)

Pendências assumidas (não bloqueiam a POC): limites exatos de quota/sessão do Free Edition
nunca bateram na prática nestes runs curtos; preço/limite oficiais seguem **[validar]** na doc.

## 7. O que mudaria para escalar para mais GPUs

- **A eficiência de DDP do README do pragmatiq foi medida em A100 e NÃO vale para a A10G.**
  Qualquer projeção de multi-GPU a partir daqui precisa de medição na própria GPU-alvo.
- Para treinar o preset **large/1B** (que não coube na A10G): GPU com mais memória (A100 80 GB)
  ou **multi-GPU com FSDP/DDP** — o pragmatiq suporta DDP multi-GPU/multi-nó via Fabric.
- No Free Edition isso não é possível (1 GPU, quota). O caminho de escala real seria fora do
  Free Edition: um host multi-GPU, ou a simulação AWS planejada (`.kiro/specs/aws-sim/`), cuja
  Fase 2 roda em `ml.g5` (A10G) real e cuja opção de produção documentada é SageMaker HyperPod
  (EKS/Slurm, N× GPU) — exatamente para o large/1B.

## 8. Reprodutibilidade e conformidade

- Bundle + configs versionados, seed 0, `environment_version`/deps pinados, MLflow por run.
- Licenças em `docs/licenses.md` (pragmatiq Apache-2.0, torch BSD, flash-attn BSD, lmdb OpenLDAP).
- Só dados sintéticos do pragmatiq. Nenhum dado real. Repo público sem segredos/PII (ver
  `docs/security.md`; matrícula removida do histórico).
- Comparação conceitual com o pragma-ffm em `docs/pragma-ffm-comparacao.md`.
