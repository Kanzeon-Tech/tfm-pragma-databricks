# Wave 2 — Smoke test

> Log operacional. Data de construção: 2025-12-21.
> Gate: `pragmatiq quickstart` roda fim-a-fim; o probe completa.

## O que foi construído

| Arquivo | Papel |
|---------|-------|
| `src/poc/volume_path.py` | Resolve o caminho do volume UC em runtime por convenção (`/Volumes/workspace/*pragma_poc/artifacts`), sem hardcode do prefixo `dev_<user>_`. Override por `POC_VOLUME_PATH`. |
| `scripts/smoke.sh` | Resolve o volume, `cd` para `$VOL/w2_smoke`, roda `quickstart --n-users 2000 --max-steps 80`; amostra pico de VRAM via `nvidia-smi` em background (best-effort). |
| `resources/w2_smoke.job.yml` | Job `w2_smoke`: AI env + `pragmatiq[train]`, entrypoint `smoke.sh`. |

## Decisões de design

- **Output no volume UC.** O quickstart escreve `data/` e `runs/` relativo ao cwd; o
  `.sh` faz `cd` para dentro do volume, então tudo persiste (compute efêmero).
- **Resolução do caminho sem hardcode.** O `mode: development` prefixa o schema com
  `dev_<user>_`. Em vez de fixar o valor (que contém a matrícula), `volume_path.py`
  descobre o diretório por glob. Fallback por `POC_VOLUME_PATH`.
- **Pico de VRAM via nvidia-smi em background.** O quickstart roda em subprocesso, então
  `torch.cuda.max_memory_allocated` do nosso processo não veria a memória dele. Amostramos
  `memory.used` a cada 2s e guardamos o máximo. Instrumentação é best-effort: não derruba
  o quickstart se o nvidia-smi falhar.

## Comandos para VOCÊ rodar

```bash
databricks bundle deploy --target dev
databricks bundle run w2_smoke --target dev
```

## Resultado do run (PREENCHER após rodar)

- [ ] `run` SUCCESS/FAILED?
- [ ] `volume_path.py` resolveu o caminho? (ou precisou de POC_VOLUME_PATH)
- [ ] quickstart rodou fim-a-fim (gerou dados → tokenizer → pré-treino → embeddings → probe)?
- [ ] **wall_clock_s**: `____`
- [ ] **vram_peak_mib**: `____` (comparar com ~22 GiB úteis da W1)
- [ ] probe rodou? ROC-AUC/PR-AUC do probe e do baseline (do stdout do quickstart)
- [ ] `runs/` persistiu no volume?

## Itens [VALIDAR] que esta wave fecha

- Pipeline completo do pragmatiq roda na A10G — **pendente do run**.
- Resolução do volume UC em runtime — **pendente do run** (primeira escrita de verdade no volume).
- Referência de tempo do quickstart na A10G (o README mediu 311s em 8×A100 — hardware diferente).
