"""Estabilidade: a explicação muda pouco quando a entrada muda pouco (e de forma válida)?"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DOMINIOS, EPS_PERTURBACAO, N_PERTURBACOES, TOP_ESTAB


def perturbar(x: pd.Series, rng: np.random.Generator, eps: float = EPS_PERTURBACAO) -> pd.Series:
    """Ruído multiplicativo uniforme em [1-eps, 1+eps] nas contínuas; depois aplica os domínios e as
    relações explícitas do dicionário (despesas entre 10% e 85% da receita, dívida ≤ 9x a receita,
    valor solicitado ≤ 4x a receita). Inteiros e categorias ficam fixos."""
    y = x.copy()
    for col, (lo, hi) in DOMINIOS.items():
        v = float(y[col]) * rng.uniform(1 - eps, 1 + eps)
        v = max(v, lo) if lo is not None else v
        v = min(v, hi) if hi is not None else v
        y[col] = v
    r = float(y["receita_mensal"])
    y["despesas_fixas_mensais"] = float(np.clip(y["despesas_fixas_mensais"], 0.10 * r, 0.85 * r))
    y["divida_atual"] = float(min(y["divida_atual"], 9 * r))
    y["valor_solicitado"] = float(min(y["valor_solicitado"], 4 * r))
    return y


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def avaliar(exp, X: pd.DataFrame, linhas, rng: np.random.Generator) -> pd.DataFrame:
    regs, tipos = [], X.dtypes.to_dict()
    for i in linhas:
        x = X.iloc[i].to_frame().T.astype(tipos)
        lote = pd.DataFrame([perturbar(X.iloc[i], rng) for _ in range(N_PERTURBACOES)]).astype(tipos)
        phi0, _ = exp.shap(x)
        phi_p, _ = exp.shap(lote)
        s0, s_p = exp.escore(x)[0], exp.escore(lote)
        top0 = set(np.argsort(-np.abs(phi0[0]))[:TOP_ESTAB])
        for r in range(N_PERTURBACOES):
            topr = set(np.argsort(-np.abs(phi_p[r]))[:TOP_ESTAB])
            regs.append({
                "linha": int(i), "perturbacao": r,
                "spearman_abs_phi": spearman(np.abs(phi0[0]), np.abs(phi_p[r])),
                "jaccard_top": len(top0 & topr) / len(top0 | topr),
                "mesma_top1": int(np.argmax(np.abs(phi0[0])) == np.argmax(np.abs(phi_p[r]))),
                "l1_delta_phi": float(np.abs(phi_p[r] - phi0[0]).sum()),
                "abs_delta_escore": float(abs(s_p[r] - s0)),
            })
    return pd.DataFrame(regs)


def resumir(est: pd.DataFrame, casos: dict[str, int]) -> dict:
    por_linha = est.groupby("linha").agg(
        spearman=("spearman_abs_phi", "median"), jaccard=("jaccard_top", "mean"),
        top1=("mesma_top1", "mean"), l1=("l1_delta_phi", "median"), dscore=("abs_delta_escore", "median"))
    return {
        "linhas": int(len(por_linha)), "comparacoes": int(len(est)),
        "spearman_mediano": float(est.spearman_abs_phi.median()),
        "spearman_p05": float(est.spearman_abs_phi.quantile(0.05)),
        "jaccard_top3_medio": float(est.jaccard_top.mean()),
        "top1_igual": float(est.mesma_top1.mean()),
        "l1_delta_phi_mediano": float(est.l1_delta_phi.median()),
        "abs_delta_escore_mediano": float(est.abs_delta_escore.median()),
        "corr_l1_delta_phi_vs_delta_escore": float(np.corrcoef(est.l1_delta_phi, est.abs_delta_escore)[0, 1]),
        "linhas_top1_instavel": int((por_linha.top1 < 0.8).sum()),
        "casos": {n: por_linha.loc[i].to_dict() for n, i in casos.items()},
    }
