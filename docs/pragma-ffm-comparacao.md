# Comparação conceitual: pragma-ffm vs pragmatiq

Texto com minhas palavras, sem reproduzir código. Fontes consultadas em **2025-12-21**:
- `sflender/pragma-ffm` — https://github.com/sflender/pragma-ffm (README)
- `dynamiq-ai/pragmatiq` — https://github.com/dynamiq-ai/pragmatiq (README)
- Ambos citam o paper PRAGMA (arXiv:2604.08649) como origem conceitual.

## Resumo em uma frase

Os dois são reimplementações abertas da mesma ideia do paper PRAGMA (encoder bidirecional
com MLM sobre eventos chave-valor-tempo), mas com propósitos diferentes: o **pragma-ffm** é
um experimento enxuto de laptop focado em **testar a tese central do paper** num dataset
público (fraude no TabFormer); o **pragmatiq** é uma **biblioteca de stack completo**
(gerador sintético, tokenizer, treino multi-GPU, serving, probes, LoRA, GNN de AML).

## Ponto a ponto

### Arquitetura
- **Semelhante na espinha**: ambos usam encoder de evento (set-transformer sobre os tokens
  de campo do evento + um token agregador) seguido de um encoder de história bidirecional
  com codificação temporal contínua (RoPE sobre o tempo do evento), e cabeças MLM que
  reconstroem tokens mascarados a partir do embedding do registro. Isso segue o paper.
- **pragmatiq** acrescenta um encoder de **perfil** (atributos estáticos + marcos "lifelong")
  além dos de evento e história, e uma cabeça MLM 3-D que combina embedding do evento,
  do evento no contexto da história e do usuário. O pragma-ffm fica no par evento/história.
- **Escala**: pragma-ffm vai de nano ~2.9M a small ~13.7M (análogo ao PRAGMA-S de laptop).
  pragmatiq define small ~9M, medium ~94M, large ~940M (os três tamanhos do paper), mais um
  nano para CI. pragmatiq mira escala de produção; pragma-ffm mira o que roda num M4 Max.

### Tokenização
- **Mesma família** (chave-valor-tempo): cada evento vira um conjunto de tokens (campo,
  valor); valores numéricos são bucketizados por percentil; categóricos de baixa cardinalidade
  ganham vocab; alta cardinalidade é hasheada; features de calendário (hora, dia) derivam do
  timestamp.
- **Diferenças de detalhe**: pragma-ffm usa crc32 para hashear merchant/city/zip e tem ~12.8k
  de vocab de valor sobre 10 campos do TabFormer. pragmatiq usa BPE byte-level para texto
  livre, 64 buckets de percentil para numéricos, vocab-alvo ~28k, e expõe mais knobs
  (calendar_tz, numeric_min_cardinality, max_counter_distinct) porque mira livros reais
  heterogêneos, não um único schema de cartão.
- pragma-ffm estudou **como embutir o numérico** (bucket vs PLE vs Fourier) e achou que o
  bucket duro vence em PR-AUC — o oposto do senso comum de tabular-DL — provavelmente porque
  o alvo MLM do valor é o id do bucket, alinhado com a entrada bucketizada. pragmatiq fixa o
  bucket de percentil como padrão.

### Masking
- **Mesma mistura de granularidades** (token / evento / campo-ou-chave), vinda do paper.
- **pragmatiq** documenta as taxas exatas do paper: 15% token, 10% evento, 10% chave, com 10%
  de substituição por [UNK] excluída da loss. pragma-ffm descreve a mesma mistura de
  granularidades sem fixar as mesmas taxas no README.

### Hiperparâmetros e treino
- **pragma-ffm**: treino em MPS (Apple), single-seed na maioria dos experimentos, guard contra
  NaN no backward do softmax (máscara finita -1e4 + skip de step com gradiente não-finito),
  budgets de 3k (nano/mini) a 6k steps (small, ~2h no M4 Max). Avaliação as-of-date
  (bidirecional numa janela terminando no evento-alvo), fiel ao paper.
- **pragmatiq**: treino em CUDA bf16-mixed (Lightning Fabric), DDP multi-GPU/multi-nó, Muon
  para pesos 2-D + AdamW para embeddings/normas, auto-config que dimensiona batch/schedule
  pela GPU, resume bit-exato (testado), e `deterministic: true` opt-in (fp32) para
  reprodutibilidade. Otimizadores e LRs (Muon 3e-3 / AdamW 3e-4) são escolhas documentadas
  como "paper-silent # GUESS".
- Ambos tratam o nondeterminismo de hardware da mesma forma honesta: pragma-ffm diz que o
  bit-for-bit não é garantido em MPS (reproduz dentro do ruído de seed); pragmatiq garante
  bit-exato só em CPU ou em GPU fp32-determinístico, e ~1e-3 em bf16. (Confirmei o bit-exato
  do pragmatiq empiricamente na W5 desta POC.)

### Dados e tarefa downstream
- **pragma-ffm**: dataset público **IBM TabFormer** (cartão de crédito sintético, Apache-2.0),
  tarefa única de **fraude** (~0.12% de prevalência), probe **linear** sobre embeddings
  congelados vs baseline **LightGBM** com features causais. Resultado-manchete: o backbone
  MLM congelado + probe linear bate o LightGBM em PR-AUC por +74% (nano) a +113% (small), e
  escala com o tamanho — reproduzindo a tese central do paper em escala de laptop.
- **pragmatiq**: **gerador sintético próprio** (simulador agent-based determinístico, com
  fraude/default/AML), probe padrão de **gradient boosting** (não linear) sobre embeddings
  congelados vs baseline de **contagens** (mesma família de classificador, para o gap medir a
  representação). Múltiplas tarefas (default_12m, churn, ltv, fraude, AML) e uma extensão de
  **GNN sobre o grafo de transferências** para AML que o pragma-ffm não tem.

## O que isso me diz (interpretação)

- **A tese é a mesma e os dois a sustentam**: um backbone auto-supervisionado sobre eventos
  chave-valor-tempo produz embeddings úteis para tarefas de risco, competindo com baselines
  de engenharia manual. pragma-ffm mostra isso de forma mais contundente (probe linear batendo
  LightGBM) porque mede num dataset com rótulo real de fraude; pragmatiq reporta um ganho mais
  modesto sobre o baseline de contagens no próprio livro sintético.
- **Propósitos complementares**: para *entender e provar a ideia* num fim de semana, o
  pragma-ffm é mais direto (um dataset, uma tarefa, probe linear, findings de ablação como
  "RoPE é load-bearing", "bucket > PLE"). Para *construir um pipeline operável e escalável*
  (serving, multi-GPU, resume, AML, LoRA), o pragmatiq é a escolha.
- **Caveat honesto de ambos**: dados sintéticos ou com fraude injetada por regra são mais
  "aprendíveis" que o mundo real; os números não transferem para produção sem validação em
  dado real. Esta POC usa só o sintético do pragmatiq e herda exatamente esse limite.
