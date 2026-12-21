# Licenças de dependências e fontes

Registro de proveniência (RNF1). Para cada item: nome, versão, licença, URL e onde conferi.
Versões reais do ambiente serverless serão preenchidas no W1 (T1.6), após medir o env v6.

| Item | Versão | Licença | URL | Onde conferi | Data |
|------|--------|---------|-----|--------------|------|
| pragmatiq | 1.1.0 (alvo; pin `>=1.1.0,<1.2`) | Apache-2.0 | https://github.com/dynamiq-ai/pragmatiq | README → seção *License* ("Apache-2.0. See LICENSE and NOTICE.") | 2025-12-21 |
| PyTorch (torch) | a confirmar no env v6 (pragmatiq exige ≥ 2.6) | BSD-3-Clause | https://github.com/pytorch/pytorch | A medir no W1 (`hello_gpu.sh` imprime a versão) | pendente |
| PyTorch Lightning | trazido por `pragmatiq[train]` | Apache-2.0 | https://github.com/Lightning-AI/pytorch-lightning | A confirmar no W1 (versão resolvida) | pendente |
| flash-attn (opcional) | ≥ 2.4.1 se instalável | BSD-3-Clause | https://github.com/Dao-AILab/flash-attention | A validar no W1 se instala sob a rede restrita | pendente |

## Notas

- **pragmatiq**: usado como dependência (instalado no env), não copiamos arquivos. Se em algum momento copiarmos qualquer arquivo do repo, manter `LICENSE` e `NOTICE` junto (exigência do briefing).
- **Paper PRAGMA** (arXiv:2604.08649): só leitura, não versionado. Conferir a licença do PDF na origem antes de guardar qualquer cópia.
- **IBM TabFormer**: fora desta POC (decisão). Se entrar depois, conferir a licença na origem antes de baixar.
- Licenças de torch e Lightning são as declaradas nos repositórios oficiais; a versão exata e a confirmação ficam para o W1, quando o ambiente real for medido.
