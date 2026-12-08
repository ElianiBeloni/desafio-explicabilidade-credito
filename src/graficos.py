"""Figuras dos experimentos."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

VERMELHO, AZUL = "#c0392b", "#2471a3"   # aumenta / reduz o risco


def casos(descricoes: list[dict], destino: Path) -> Path:
    fig, eixos = plt.subplots(1, 3, figsize=(16, 4.4))
    for ax, c in zip(eixos, descricoes):
        nomes = [f"{f['feature']} = {f['valor']}" if isinstance(f["valor"], str)
                 else f"{f['feature']} = {f['valor']:.4g}" for f in c["fatores_top"]] + ["demais (14 features)"]
        vals = [f["contribuicao_log_odds"] for f in c["fatores_top"]] + [c["soma_demais_log_odds"]]
        ax.barh(nomes[::-1], vals[::-1], color=[VERMELHO if v > 0 else AZUL for v in vals[::-1]])
        ax.axvline(0, color="k", lw=0.8)
        ax.set_title(f"{c['caso']} — {c['solicitacao_id']}\np = {c['probabilidade']:.1%} "
                     f"(base {c['base_probabilidade']:.1%})", fontsize=10)
        ax.set_xlabel("contribuição SHAP (log-odds)")
    fig.tight_layout()
    fig.savefig(destino, dpi=130)
    plt.close(fig)
    return destino


def fidelidade(fid: pd.DataFrame, destino: Path) -> Path:
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    a.scatter(fid.abs_efeito_aleatorio_medio, fid.abs_efeito_top, s=10, alpha=0.6)
    m = max(fid.abs_efeito_top.max(), fid.abs_efeito_aleatorio_medio.max())
    a.plot([0, m], [0, m], "k--", lw=0.8)
    a.set_xlabel("|efeito| ao remover 3 features aleatórias")
    a.set_ylabel("|efeito| ao remover o top-3 do SHAP")
    a.set_title("Acima da diagonal: o SHAP acertou o que importa")
    b.scatter(fid.soma_phi_top, fid.efeito_top, s=10, alpha=0.6)
    lim = [min(fid.soma_phi_top.min(), fid.efeito_top.min()), max(fid.soma_phi_top.max(), fid.efeito_top.max())]
    b.plot(lim, lim, "k--", lw=0.8)
    b.set_xlabel("soma dos phi do top-3 (prevista)")
    b.set_ylabel("mudança observada no escore")
    b.set_title("Quanto o SHAP prevê vs quanto o modelo muda")
    fig.tight_layout()
    fig.savefig(destino, dpi=130)
    plt.close(fig)
    return destino


def estabilidade(est: pd.DataFrame, destino: Path) -> Path:
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    a.hist(est.spearman_abs_phi, bins=40, color=AZUL)
    a.set_xlabel("Spearman entre |phi| original e perturbado")
    a.set_title("Ranking das features após ±2%")
    b.scatter(est.abs_delta_escore, est.l1_delta_phi, s=4, alpha=0.3)
    b.set_xlabel("|mudança da previsão| (log-odds)")
    b.set_ylabel("soma |mudança dos phi|")
    b.set_title("A explicação muda junto com a previsão")
    fig.tight_layout()
    fig.savefig(destino, dpi=130)
    plt.close(fig)
    return destino
