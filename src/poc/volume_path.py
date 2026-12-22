"""Resolve o caminho do volume UC em runtime, sem hardcode do prefixo do usuário.

O target `dev` usa `mode: development`, que prefixa o schema com `dev_<user>_`
(ex.: `dev_26225585_pragma_poc`). O valor do `<user>` muda por conta e não deve
ser fixado no código. Este módulo descobre o diretório montado em `/Volumes`
procurando pela convenção de nome (schema terminando em `pragma_poc`, volume
`artifacts`), e cai para um caminho explícito via variável de ambiente se precisar.
"""

from __future__ import annotations

import glob
import os

CATALOG = "workspace"
SCHEMA_SUFFIX = "pragma_poc"
VOLUME = "artifacts"


def resolve_volume_path() -> str:
    """Retorna o caminho do volume artifacts em /Volumes.

    Ordem: 1) env var POC_VOLUME_PATH (override explícito); 2) glob por convenção
    em /Volumes/<catalog>/*pragma_poc/artifacts; 3) erro claro se nada bater.
    """
    override = os.environ.get("POC_VOLUME_PATH")
    if override:
        return override

    pattern = f"/Volumes/{CATALOG}/*{SCHEMA_SUFFIX}/{VOLUME}"
    matches = sorted(glob.glob(pattern))
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        # Mais de um schema casando: preferir o do target dev (prefixo dev_).
        dev = [m for m in matches if "/dev_" in m]
        if len(dev) == 1:
            return dev[0]
        raise RuntimeError(f"Múltiplos volumes casam {pattern}: {matches}. Defina POC_VOLUME_PATH.")

    raise RuntimeError(
        f"Nenhum volume encontrado em {pattern}. "
        "Confirme o deploy do bundle (schema/volume criados) ou defina POC_VOLUME_PATH."
    )


if __name__ == "__main__":
    print(resolve_volume_path())
