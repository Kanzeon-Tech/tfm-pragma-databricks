# Postura de segurança do repositório

Repo **público** (portfólio). Este documento registra a análise de exposição e as
regras para não vazar dados sensíveis. Revisado em 2025-12-21.

## O que nunca entra no repo

- Credenciais de qualquer tipo: tokens, OAuth, senhas, chaves. A auth do Databricks CLI
  fica em `~/.databrickscfg`, **fora do repo** (ver `docs/setup-cli.md`).
- Arquivos `.env`, `*.pem`, `id_rsa`, `.databrickscfg` — cobertos pelo `.gitignore`.
- PII: matrícula, email institucional, nomes de terceiros.
- Nada de empregador ou de terceiros; só dados sintéticos do pragmatiq.

## O que é público por natureza (não é segredo)

- **Host da workspace** (`https://dbc-....cloud.databricks.com`): é um endereço, não
  credencial. Sem OAuth/token ninguém acessa. Fica no `databricks.yml` porque o bundle
  precisa dele e o repo é acessado de mais de uma máquina (inclusive PC de trabalho).
- IDs de job/run/experimento MLflow nos logs de onda: identificadores internos sem valor
  de acesso; úteis para rastrear a execução. Mantidos.

## Risco conhecido e mitigação: prefixo `mode: development`

O target `dev` usa `mode: development`, que **prefixa nomes de recursos com o usuário**
(ex.: schema `dev_<user>_pragma_poc`). Esse `<user>` é derivado do email da conta e,
no Free Edition acadêmico, contém a matrícula. 

- **Mitigação aplicada**: nos docs, o prefixo é escrito como `dev_<user>_`, nunca o valor
  real. Antes de versionar qualquer log novo, trocar o identificador real por `<user>`.
- **Comandos CLI** que retornam o nome real (ex.: `databricks schemas list`) não têm a
  saída colada crua nos docs — resume-se com placeholder.

## Varredura feita (2025-12-21)

- `git grep` por token/secret/password/key/bearer no conteúdo e `git log -S` no histórico:
  **nenhuma credencial**.
- Nenhum `.databrickscfg`/`.env`/chave versionado.
- Matrícula removida dos arquivos (HEAD). **Observação**: a matrícula ainda consta no
  histórico do commit inicial; decidimos **não reescrever o histórico** por ora (só 2
  commits, dado de baixa sensibilidade). Se necessário, remover depois com `git filter-repo`
  + force-push (ação destrutiva, feita com coordenação).
- Email do autor está no metadata dos commits (comportamento padrão do git); decisão do dono.

## Checklist antes de cada commit

- [ ] Nenhum identificador real de usuário/matrícula no conteúdo (usar `<user>`).
- [ ] Nenhum token/credencial; `~/.databrickscfg` não versionado.
- [ ] Logs de onda com IDs de run OK, mas sem saída crua de comandos que exponham PII.
- [ ] `git status` não mostra `.env`, `dist/`, caches.
