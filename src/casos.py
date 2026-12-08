"""Seleção dos três casos e explicação de cada um em texto."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import QUANTIS_CASOS
from .explicador import logit, sigmoide


def selecionar_casos(p: np.ndarray) -> dict[str, int]:
    """Critério: a linha cuja probabilidade prevista é mais próxima dos quantis 10%, 50% e 90%
    das previsões do próprio split. Usa só a previsão do modelo, nunca o rótulo."""
    return {nome: int(np.argmin(np.abs(p - np.quantile(p, q)))) for nome, q in QUANTIS_CASOS.items()}


def _valor(v):
    return v if isinstance(v, str) else float(v)


def _fmt(nome, v):
    return f"{nome} = {v}" if isinstance(v, str) else f"{nome} = {v:.4g}"


def descrever_caso(nome: str, idx: int, X: pd.DataFrame, ids: pd.Series, p: np.ndarray,
                   phi: np.ndarray, base: np.ndarray, n_top: int = 5) -> dict:
    """Previsão, fatores principais (em log-odds) e uma interpretação curta em texto."""
    features = list(X.columns)
    ordem = np.argsort(-np.abs(phi[idx]))
    fatores = [{
        "feature": features[j],
        "valor": _valor(X.iloc[idx, j]),
        "contribuicao_log_odds": float(phi[idx, j]),
        "direcao": "aumenta o risco" if phi[idx, j] > 0 else "reduz o risco",
    } for j in ordem[:n_top]]
    resto = float(phi[idx, ordem[n_top:]].sum())
    # Cascata: probabilidade acumulada ao somar os fatores em ordem de importância.
    # A soma é em log-odds; a ordem muda os passos intermediários, não o resultado final.
    acumulado, s = [float(sigmoide(base[idx]))], base[idx]
    for f in fatores:
        s += f["contribuicao_log_odds"]
        acumulado.append(float(sigmoide(s)))
    texto = (
        f"O modelo estima {p[idx]:.1%} de chance de inadimplência em 90 dias para {ids.iloc[idx]}. "
        f"A base do modelo (solicitação média do treino) é {sigmoide(base[idx]):.1%}. Principais fatores: "
        + "; ".join(f"{_fmt(f['feature'], f['valor'])} {f['direcao']}" for f in fatores[:3])
        + f". As demais {len(features) - n_top} features somam {resto:+.2f} em log-odds."
    )
    return {
        "caso": nome, "solicitacao_id": ids.iloc[idx], "probabilidade": float(p[idx]),
        "escore_log_odds": float(logit(p[idx])), "base_log_odds": float(base[idx]),
        "base_probabilidade": float(sigmoide(base[idx])), "fatores_top": fatores,
        "soma_demais_log_odds": resto, "probabilidade_acumulada_top": acumulado, "texto": texto,
    }
