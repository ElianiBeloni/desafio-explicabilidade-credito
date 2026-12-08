"""Encadeia os experimentos. Cada etapa grava seus arquivos em experimentos/NN_nome/<split>/."""

from __future__ import annotations

import json
import logging
import time

import numpy as np
import pandas as pd

from . import casos as m_casos
from . import config, estabilidade, fidelidade, graficos, tempos
from .caminhos import EXPERIMENTOS, pasta
from .explicador import Explicador, carregar_split, sigmoide

log = logging.getLogger("explicabilidade")


def _salvar_json(obj, caminho):
    caminho.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def preparar(split: str) -> dict:
    """Carrega modelo, split e referência; calcula escore, probabilidade e SHAP de todas as linhas."""
    exp = Explicador("Regular")
    X, ids = carregar_split(split, exp.manifesto)
    treino, _ = carregar_split("treino", exp.manifesto)
    ref = treino.sample(config.N_REFERENCIA, random_state=config.SEMENTE).reset_index(drop=True)
    s = exp.escore(X)
    phi, base = exp.shap(X)
    phi_rep, _ = exp.shap(X)
    estado = {
        "split": split, "exp": exp, "X": X, "ids": ids, "ref": ref, "s": s, "p": sigmoide(s),
        "phi": phi, "base": base, "rng": np.random.default_rng(config.SEMENTE),
        "erro_aditividade_max": float(np.abs(base + phi.sum(1) - s).max()),
        "repeticao_identica": bool(np.array_equal(phi, phi_rep)),
    }
    log.info("split=%s linhas=%d referência=%d linhas do treino", split, len(X), len(ref))
    log.info("aditividade: max |base + soma(phi) - escore| = %.1e", estado["erro_aditividade_max"])
    log.info("repetição idêntica: %s", estado["repeticao_identica"])
    return estado


def exp01_casos(e: dict) -> list[dict]:
    e["casos"] = m_casos.selecionar_casos(e["p"])
    descr = [m_casos.descrever_caso(n, i, e["X"], e["ids"], e["p"], e["phi"], e["base"])
             for n, i in e["casos"].items()]
    destino = pasta("01_casos", e["split"])
    _salvar_json(descr, destino / "casos.json")
    graficos.casos(descr, destino / "casos.png")
    for d in descr:
        log.info("%s: %s", d["caso"], d["texto"])
    e["descr"] = descr
    return descr


def _amostra(e: dict) -> list[int]:
    if "amostra" not in e:
        sorteio = e["rng"].choice(len(e["X"]), config.N_AMOSTRA, replace=False)
        e["amostra"] = sorted(set(int(i) for i in sorteio) | set(e["casos"].values()))
    return e["amostra"]


def exp02_fidelidade(e: dict) -> dict:
    t0 = time.perf_counter()
    fid = fidelidade.avaliar(e["exp"], e["X"], e["phi"], _amostra(e), e["ref"], e["rng"])
    resumo = fidelidade.resumir(fid) | {"segundos": time.perf_counter() - t0}
    destino = pasta("02_fidelidade", e["split"])
    fid.to_csv(destino / "fidelidade.csv", index=False)
    _salvar_json(resumo, destino / "resumo.json")
    graficos.fidelidade(fid, destino / "fidelidade.png")
    log.info("fidelidade: %s", json.dumps(resumo, ensure_ascii=False))
    e["fidelidade"] = resumo
    return resumo


def exp03_estabilidade(e: dict) -> dict:
    t0 = time.perf_counter()
    est = estabilidade.avaliar(e["exp"], e["X"], _amostra(e), e["rng"])
    resumo = estabilidade.resumir(est, e["casos"]) | {"segundos": time.perf_counter() - t0}
    destino = pasta("03_estabilidade", e["split"])
    est.to_csv(destino / "estabilidade.csv", index=False)
    _salvar_json(resumo, destino / "resumo.json")
    graficos.estabilidade(est, destino / "estabilidade.png")
    log.info("estabilidade: %s", json.dumps({k: v for k, v in resumo.items() if k != "casos"}, ensure_ascii=False))
    e["estabilidade"] = resumo
    return resumo


def exp04_tempos(e: dict) -> dict:
    resultado = tempos.medir(e["X"], e["casos"]) | {"ambiente": tempos.ambiente()}
    _salvar_json(resultado, pasta("04_tempos", e["split"]) / "tempos.json")
    log.info("tempo por caso (ms): %s", {t: round(v["explicacao_por_caso_mediana_ms"], 2)
                                        for t, v in resultado["por_tipo"].items()})
    log.info("approximate vs regular: %s", resultado["approximate_vs_regular"])
    e["tempos"] = resultado
    return resultado


def exp05_correlacao(e: dict) -> dict:
    """VIF das features numéricas (treino) e IC 95% de Wilson das proporções da fidelidade e estabilidade."""
    from . import estatistica as est

    man = e["exp"].manifesto
    Xtr, _ = carregar_split("treino", man)
    destino = pasta("05_correlacao", e["split"])
    vif = est.vif(Xtr, man["numeric_features"])
    vif.to_csv(destino / "vif.csv", index=False)
    fid, estab = e["fidelidade"], e["estabilidade"]
    n_fid = fid["linhas"]
    resumo = {
        "vif": vif.to_dict("records"),
        "ic95_wilson": {
            "fidelidade_top_maior_que_aleatorio": est.wilson(round(fid["frac_top_maior_que_aleatorio"] * n_fid), n_fid),
            "estabilidade_linhas_top1_estavel": est.wilson(estab["linhas"] - estab["linhas_top1_instavel"], estab["linhas"]),
        },
    }
    _salvar_json(resumo, destino / "resumo.json")
    log.info("correlação e ICs: %s", json.dumps(resumo, ensure_ascii=False))
    e["correlacao"] = resumo
    return resumo


def salvar_resumo(e: dict) -> dict:
    resumo = {
        "split": e["split"], "parametros": config.como_dict(),
        "erro_aditividade_max": e["erro_aditividade_max"], "repeticao_identica": e["repeticao_identica"],
        "casos": {d["caso"]: {"id": d["solicitacao_id"], "p": d["probabilidade"]} for d in e["descr"]},
        "fidelidade": e["fidelidade"], "estabilidade": e["estabilidade"], "tempos": e["tempos"],
        "correlacao": e["correlacao"],
    }
    _salvar_json(resumo, EXPERIMENTOS / f"resumo_{e['split']}.json")
    return resumo


def rodar(split: str) -> dict:
    e = preparar(split)
    exp01_casos(e)
    exp02_fidelidade(e)
    exp03_estabilidade(e)
    exp04_tempos(e)
    exp05_correlacao(e)
    return salvar_resumo(e)


def configurar_log(split: str) -> None:
    EXPERIMENTOS.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", force=True,
        handlers=[logging.StreamHandler(),
                  logging.FileHandler(EXPERIMENTOS / f"log_{split}.txt", "w", encoding="utf-8")],
    )


__all__ = ["rodar", "preparar", "exp01_casos", "exp02_fidelidade", "exp03_estabilidade",
           "exp04_tempos", "exp05_correlacao", "salvar_resumo", "configurar_log", "pd"]
