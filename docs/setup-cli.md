# Setup do Databricks CLI (pré-requisito do bundle)

> Status do ambiente (verificado em 2025-12-21, macOS arm64): **CLI não instalado**, Homebrew presente (`/opt/homebrew`), sem `~/.databrickscfg`. Este doc é o passo a passo para instalar e autenticar antes de qualquer `databricks bundle ...`.
>
> Workspace alvo (host público, não é segredo): `https://dbc-6d2e4aee-3371.cloud.databricks.com`
> O email da conta **não** é versionado — fica fora do repo.

## 1. Instalar o CLI (macOS, Homebrew)

Fonte oficial (acesso 2025-12-21): [Install or update the Databricks CLI](https://docs.databricks.com/aws/en/dev-tools/cli/install) · [Databricks CLI tutorial](https://docs.databricks.com/aws/en/dev-tools/cli/tutorial).

```bash
brew tap databricks/tap
brew trust databricks/tap   # necessário a partir do Homebrew 6.0 (taps de terceiros precisam ser confiados)
brew install databricks
```

Verificar a versão (o bundle precisa de **≥ 0.218.0**):

```bash
databricks --version
```

Se já estava instalado por um tap antigo e você atualizou o Homebrew para 6.0+, rode `brew trust databricks/tap` e `brew upgrade databricks`.

> Não use o pacote PyPI `databricks-cli` (é o CLI legado, incompatível com bundles). O correto é este binário do tap `databricks/tap`.

## 2. Autenticar na workspace (OAuth U2M)

```bash
databricks auth login --host https://dbc-6d2e4aee-3371.cloud.databricks.com
```

- Abre o navegador para você aprovar (OAuth user-to-machine).
- O token fica em `~/.databrickscfg`, **fora do repositório**. Nunca comitar esse arquivo nem colar tokens no `databricks.yml`.
- O comando pede um nome de profile; anote o que usar (ex.: `DEFAULT` ou `free-edition`).

Conferir que autenticou:

```bash
databricks current-user me
```

## 3. Sanidade do bundle

Da raiz do repo, quando o `databricks.yml` existir:

```bash
databricks bundle validate --target dev
```

## Notas

- **Rede de saída restrita no Free Edition**: a restrição vale para o *compute* serverless, não para a sua máquina local. A instalação do CLI e o `auth login` rodam localmente, sem passar por essa restrição.
- **Autenticação do bundle**: o `databricks.yml` referencia a workspace por `workspace.host` (a URL acima). O login é interativo; não embutimos credenciais no YAML.
