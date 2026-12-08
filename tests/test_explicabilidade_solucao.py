"""Testes rápidos da solução (não rodam os experimentos completos)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.casos import selecionar_casos  # noqa: E402
from src.config import DOMINIOS  # noqa: E402
from src.estabilidade import perturbar  # noqa: E402
from src.explicador import Explicador, carregar_split, sigmoide  # noqa: E402


@pytest.fixture(scope="module")
def dados():
    exp = Explicador()
    X, ids = carregar_split("teste", exp.manifesto)
    return exp, X.head(200), ids.head(200)


def test_shap_reconstroi_o_escore_em_log_odds(dados):
    exp, X, _ = dados
    phi, base = exp.shap(X)
    np.testing.assert_allclose(base + phi.sum(1), exp.escore(X), atol=1e-9)
    p_modelo = exp.modelo.predict_proba(exp.pool(X))[:, 1]
    np.testing.assert_allclose(sigmoide(base + phi.sum(1)), p_modelo, atol=1e-9)


def test_shap_e_deterministico(dados):
    exp, X, _ = dados
    assert np.array_equal(exp.shap(X)[0], exp.shap(X)[0])


def test_selecao_de_casos_usa_quantis_e_ordem_correta():
    p = np.linspace(0.01, 0.9, 101)
    casos = selecionar_casos(p)
    assert p[casos["baixo"]] < p[casos["intermediario"]] < p[casos["alto"]]
    assert casos["intermediario"] == 50


def test_perturbacao_respeita_dicionario(dados):
    _, X, _ = dados
    rng = np.random.default_rng(0)
    inteiros_e_cats = [c for c in X.columns if c not in DOMINIOS]
    for i in range(50):
        x = X.iloc[i]
        y = perturbar(x, rng)
        assert (y[inteiros_e_cats] == x[inteiros_e_cats]).all()
        for col, (lo, hi) in DOMINIOS.items():
            assert lo is None or y[col] >= lo
            assert hi is None or y[col] <= hi
            assert abs(y[col] - x[col]) <= 0.0201 * abs(x[col]) + 1e-9 or col in {
                "despesas_fixas_mensais", "divida_atual", "valor_solicitado"}
        r = y["receita_mensal"]
        assert 0.10 * r - 1e-9 <= y["despesas_fixas_mensais"] <= 0.85 * r + 1e-9
        assert y["divida_atual"] <= 9 * r + 1e-9
        assert y["valor_solicitado"] <= 4 * r + 1e-9
