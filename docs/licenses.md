# Licenças de dependências e fontes

Registro de proveniência (RNF1). Para cada item: nome, versão, licença, URL e onde conferi.
Versões reais do ambiente serverless serão preenchidas no W1 (T1.6), após medir o env v6.

| Item | Versão | Licença | URL | Onde conferi | Data |
|------|--------|---------|-----|--------------|------|
| pragmatiq | 1.1.0 (pin `>=1.1.0,<1.2`) | Apache-2.0 | https://github.com/dynamiq-ai/pragmatiq | README → *License*; instalação confirmada no run W1 (2025-12-21) | 2025-12-21 |
| PyTorch (torch) | **2.11.0+cu130** (AI env) | BSD-3-Clause | https://github.com/pytorch/pytorch | Medido no W1 (`pragmatiq info`) | 2025-12-21 |
| PyTorch Lightning | importável (extra `train`) | Apache-2.0 | https://github.com/Lightning-AI/pytorch-lightning | Confirmado no W1 (`pragmatiq info` extras) | 2025-12-21 |
| flash-attn | **2.8.3** (já no AI env) | BSD-3-Clause | https://github.com/Dao-AILab/flash-attention | Medido no W1 (`pragmatiq info`, importável) | 2025-12-21 |
| lmdb | 3.0.0 (dep do pragmatiq) | OpenLDAP Public License | https://github.com/jnwatson/py-lmdb | py-lmdb usa OpenLDAP PL (setup.py referencia OpenLDAP Foundation); confirmado na origem | 2025-12-21 |

## Notas

- **pragmatiq**: usado como dependência (instalado no env), não copiamos arquivos. Se em algum momento copiarmos qualquer arquivo do repo, manter `LICENSE` e `NOTICE` junto (exigência do briefing).
- **Paper PRAGMA** (arXiv:2604.08649): só leitura, não versionado. Conferir a licença do PDF na origem antes de guardar qualquer cópia.
- **IBM TabFormer**: fora desta POC (decisão). Se entrar depois, conferir a licença na origem antes de baixar.
- Licenças de torch e Lightning são as declaradas nos repositórios oficiais; a versão exata e a confirmação ficam para o W1, quando o ambiente real for medido.
