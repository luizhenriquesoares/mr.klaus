"""Permite rodar ``python -m mrklaus``."""

from .cli import main

# A proteção é obrigatória: no macOS os processos auxiliares (extração de PDF em
# paralelo) reimportam este arquivo, e sem ela cada um rodaria o programa de novo.
if __name__ == "__main__":
    raise SystemExit(main())
