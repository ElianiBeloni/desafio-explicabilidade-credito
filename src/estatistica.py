"""Apoio estatístico à crítica (não treina nenhum modelo preditivo).

- VIF (fator de inflação da variância): quanto cada feature numérica é explicada pelas outras.
  Quantifica a correlação entre variáveis, que faz o SHAP dividir ou deslocar o crédito entre elas.
- IC 95% de Wilson para as proporções reportadas na fidelidade e na estabilidade.
"""

from __future__ import annotations

import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.proportion import proportion_confint


def wilson(sucessos: int, n: int) -> tuple[float, float]:
    lo, hi = proportion_confint(sucessos, n, alpha=0.05, method="wilson")
    return float(lo), float(hi)


def vif(X: pd.DataFrame, numericas: list[str]) -> pd.DataFrame:
    Z = sm.add_constant((X[numericas] - X[numericas].mean()) / X[numericas].std())
    valores = [variance_inflation_factor(Z.to_numpy(), i + 1) for i in range(len(numericas))]
    return pd.DataFrame({"feature": numericas, "vif": valores}).sort_values("vif", ascending=False)
