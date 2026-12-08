"""Roda a análise completa sem o notebook.

Uso, na raiz do repositório:
    uv run --frozen python scripts/rodar_tudo.py --split validacao   # confere o protocolo
    uv run --frozen python scripts/rodar_tudo.py --split teste       # análise final (~2 min em CPU)
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline import configurar_log, rodar  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["validacao", "teste"], default="teste")
    args = ap.parse_args()
    configurar_log(args.split)
    rodar(args.split)
