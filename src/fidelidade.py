"""Fidelidade por remoção: as features que o SHAP aponta são as que o modelo mais usa?

Para cada linha: troca as k features de maior |phi| pelos valores de linhas reais do treino
(referência) e mede a mudança média do escore. Compara com k features sorteadas.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import K_REMOCAO, N_ALEATORIOS


def efeito_remocao(exp, x: pd.Series, colunas: list[str], ref: pd.DataFrame) -> float:
    """f(x) - média_r f(x com `colunas` trocadas pelos valores da linha r da referência), em log-odds."""
    tipos = ref.dtypes.to_dict()
    lote = pd.DataFrame([x] * len(ref)).reset_index(drop=True)
    lote[colunas] = ref[colunas].to_numpy()
    s_x = exp.escore(x.to_frame().T.astype(tipos))[0]
    return float(s_x - exp.escore(lote.astype(tipos)).mean())


def avaliar(exp, X: pd.DataFrame, phi: np.ndarray, linhas, ref: pd.DataFrame,
            rng: np.random.Generator) -> pd.DataFrame:
    feats, regs = exp.features, []
    for i in linhas:
        x = X.iloc[i]
        top = list(np.argsort(-np.abs(phi[i]))[:K_REMOCAO])
        efeito_top = efeito_remocao(exp, x, [feats[j] for j in top], ref)
        aleatorios = [
            abs(efeito_remocao(exp, x, [feats[j] for j in rng.choice(len(feats), K_REMOCAO, replace=False)], ref))
            for _ in range(N_ALEATORIOS)
        ]
        regs.append({
            "linha": int(i), "soma_phi_top": float(phi[i, top].sum()), "efeito_top": efeito_top,
            "abs_efeito_top": abs(efeito_top), "abs_efeito_aleatorio_medio": float(np.mean(aleatorios)),
        })
    return pd.DataFrame(regs)


def resumir(fid: pd.DataFrame) -> dict:
    return {
        "linhas": len(fid),
        "frac_top_maior_que_aleatorio": float((fid.abs_efeito_top > fid.abs_efeito_aleatorio_medio).mean()),
        "mediana_abs_efeito_top": float(fid.abs_efeito_top.median()),
        "mediana_abs_efeito_aleatorio": float(fid.abs_efeito_aleatorio_medio.median()),
        "correlacao_soma_phi_vs_efeito": float(np.corrcoef(fid.soma_phi_top, fid.efeito_top)[0, 1]),
        "mediana_abs_erro_soma_phi_vs_efeito": float((fid.soma_phi_top - fid.efeito_top).abs().median()),
        "mesmo_sinal": float((np.sign(fid.soma_phi_top) == np.sign(fid.efeito_top)).mean()),
    }
