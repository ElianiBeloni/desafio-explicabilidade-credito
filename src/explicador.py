"""Carrega modelo e dados e calcula escore (log-odds) e valores SHAP do CatBoost.

Método: TreeSHAP exato, calculado pelo próprio CatBoost. Para cada solicitação x,

    logit(p(x)) = base + soma_j phi_j(x)

a mesma forma aditiva de um GLM/GAM com ligação logit, mas com contribuições locais.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from catboost import Pool

from .caminhos import DADOS, MATERIAIS
from .config import THREADS

sys.path.insert(0, str(MATERIAIS))
from predizer import carregar_modelo, preparar_features  # noqa: E402  (contrato fornecido)


def logit(p: np.ndarray) -> np.ndarray:
    return np.log(p / (1 - p))


def sigmoide(s: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-s))


class Explicador:
    """Envolve modelo + manifesto: escore em log-odds e valores SHAP."""

    def __init__(self, tipo_shap: str = "Regular") -> None:
        self.modelo, self.manifesto = carregar_modelo()
        self.features = self.manifesto["features"]
        self.cats = self.manifesto["categorical_features"]
        self.tipo_shap = tipo_shap      # "Regular" (exato) ou "Approximate"

    def pool(self, X: pd.DataFrame) -> Pool:
        return Pool(X, cat_features=self.cats)

    def escore(self, X: pd.DataFrame) -> np.ndarray:
        """Saída bruta do modelo = log-odds da inadimplência."""
        return self.modelo.predict(self.pool(X), prediction_type="RawFormulaVal", thread_count=THREADS)

    def shap(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Retorna (phi [n, 19], base [n]), ambos em log-odds."""
        valores = self.modelo.get_feature_importance(
            self.pool(X), type="ShapValues", shap_calc_type=self.tipo_shap, thread_count=THREADS
        )
        return valores[:, :-1], valores[:, -1]


def carregar_split(nome: str, manifesto: dict) -> tuple[pd.DataFrame, pd.Series]:
    """Features (no contrato do predizer.py) e IDs de um split. O rótulo não é retornado."""
    bruto = pd.read_csv(DADOS / f"{nome}.csv")
    X = preparar_features(bruto, manifesto).reset_index(drop=True)
    return X, bruto[manifesto["id"]].reset_index(drop=True)
