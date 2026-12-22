"""Gera um config de arm da W4 a partir de um base YAML + overrides key=value.

Mantém os arms DRY: um só base define o ponto de comparação, cada arm declara apenas
o fator que muda. Uso:
    python -m poc.make_config <base.yaml> <out.yaml> key=value [key=value ...]
Valores são convertidos: int, float, true/false, senão string.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any


def _coerce(value: str) -> Any:
    low = value.lower()
    if low in ("true", "false"):
        return low == "true"
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            continue
    return value


def make_config(base_path: str | Path, overrides: dict[str, Any]) -> dict[str, Any]:
    import yaml

    cfg = yaml.safe_load(Path(base_path).read_text()) or {}
    cfg.update(overrides)
    return cfg


def main() -> None:
    if len(sys.argv) < 3:
        print("uso: python -m poc.make_config <base> <out> key=value ...", file=sys.stderr)
        raise SystemExit(2)
    import yaml

    base, out = sys.argv[1], sys.argv[2]
    overrides = {}
    for pair in sys.argv[3:]:
        key, _, raw = pair.partition("=")
        overrides[key] = _coerce(raw)
    cfg = make_config(base, overrides)
    Path(out).write_text(yaml.safe_dump(cfg, sort_keys=True))
    print(f"config gerado: {out} (overrides: {overrides})")


if __name__ == "__main__":
    main()
