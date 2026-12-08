"""Define as pastas do projeto e a pasta de resultados de cada experimento."""

from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
MATERIAIS = RAIZ / "01-explicabilidade"
DADOS = MATERIAIS / "dados"
EXPERIMENTOS = RAIZ / "experimentos"


def pasta(nome: str, split: str = "teste") -> Path:
    """Pasta de um experimento, ex.: pasta('02_fidelidade') -> experimentos/02_fidelidade/teste/.

    A validação (usada para conferir o protocolo antes do teste) fica em uma subpasta separada.
    """
    destino = EXPERIMENTOS / nome / split
    destino.mkdir(parents=True, exist_ok=True)
    return destino
