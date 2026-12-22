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

- **Trabalho em disco local, artefatos no volume.** O pragmatiq usa LMDB (mmap), e mmap
  sobre o FUSE do volume UC gera SIGBUS. Logo o quickstart/treino roda em disco local
  efêmero (`/local_disk0` ou `/tmp`) e só `runs/` + medições são copiados para o volume.
  (Corrige a decisão inicial, que rodava dentro do volume — ver incidente abaixo.)
- **Resolução do caminho sem hardcode.** `volume_path.py` descobre o volume por glob;
  funcionou no run. Fallback por `POC_VOLUME_PATH`.
- **Pico de VRAM via nvidia-smi em background.** best-effort, não derruba o quickstart.

## Comandos para VOCÊ rodar

```bash
databricks bundle deploy --target dev
databricks bundle run w2_smoke --target dev
```

## Incidente e fix (2025-12-21)

**Run `731901139325400` FALHOU: `Bus error (core dumped)`, exit 135**, após tokenizar
2000 users com sucesso, na hora de gravar/mapear os dados.

- **Causa-raiz**: o pragmatiq usa **LMDB** para os dados tokenizados, e o LMDB faz **mmap**
  do arquivo de banco. O volume UC é um **FUSE mount**, e `mmap` sobre FUSE gera `SIGBUS`
  (bug clássico — confirmado em [bazil/fuse#202](https://github.com/bazil/fuse/issues/202)
  e no sintoma idêntico do log). Minha decisão de rodar o quickstart com `cwd` dentro do
  volume (`cd $VOL/w2_smoke`) foi o gatilho.
- **Fix**: rodar o quickstart em **disco local efêmero** (`/local_disk0` se existir, senão
  `/tmp`) — filesystem real, mmap funciona — e **copiar só runs/ + medições** para o
  volume no fim. O volume guarda o que precisa sobreviver, não o banco LMDB ativo.
- O `volume_path.py` funcionou (resolveu `/Volumes/workspace/dev_<user>_pragma_poc/artifacts`);
  o problema não era resolução de caminho, era o filesystem.

### Aprendizado crítico para W3/W5

Treino e checkpoints do pragmatiq também tocam disco. Regra geral desta POC: **todo I/O
pesado/mmap roda em disco local**, e o volume recebe cópias dos artefatos. Para o **resume
(W5)** sobreviver a uma interrupção, o checkpoint precisa ser **copiado para o volume
periodicamente** (não só no fim), já que o disco local morre com o compute.

## O que deu certo antes da falha

- Install do pragmatiq: 6.9s (consistente com W1).
- Tokenizer fit: 34 batches em 38s; vocab=1642 (1167 bpe), 37 keys.
- Tokenização: 2000 users em 122s (~16 user/s).
- `volume_path.py` resolveu o caminho corretamente.

## Resultado do run corrigido (2ª tentativa — SUCCESS)

Run `1037727443267852` **SUCCESS**. O fix (disco local `/tmp`, 549G) funcionou: o pipeline
completou fim-a-fim. Medições em `docs/measurements/w2_smoke.md`.

- [x] quickstart rodou fim-a-fim: tokenizer → pré-treino nano (80 steps) → embed → probe.
- [x] wall clock: **342s** · pico VRAM: **571 MiB** · precisão bf16 AMP.
- [x] probe AUC **0.516** vs baseline **0.405** — resultado de *pipeline*, não de qualidade
  (80 steps/nano/2000 users não aprendem sinal; é o esperado).
- [x] artefatos (incl. `checkpoints/last.pt`) copiados para o volume UC → base do resume (W5).

### Gate da W2: PASSOU (pipeline roda; probe completa).

## Itens [VALIDAR] que esta wave fecha

- Pipeline completo do pragmatiq roda na A10G — **pendente do run**.
- Resolução do volume UC em runtime — **pendente do run** (primeira escrita de verdade no volume).
- Referência de tempo do quickstart na A10G (o README mediu 311s em 8×A100 — hardware diferente).
