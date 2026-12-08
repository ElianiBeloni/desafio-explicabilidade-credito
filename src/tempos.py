"""Tempo de execução: preparação vs explicação por caso, modo exato vs aproximado."""

from __future__ import annotations

import os
import platform
import time

import numpy as np
import pandas as pd

from .config import REPETICOES_TEMPO, THREADS
from .estabilidade import spearman
from .explicador import Explicador


def medir(X: pd.DataFrame, casos: dict[str, int]) -> dict:
    out = {"repeticoes": REPETICOES_TEMPO, "threads": THREADS, "por_tipo": {}}
    for tipo in ["Regular", "Approximate"]:
        prep, por_caso, lote = [], [], []
        for _ in range(REPETICOES_TEMPO):
            t0 = time.perf_counter()
            exp = Explicador(tipo)                 # carrega modelo + manifesto
            exp.shap(X.iloc[[0]])                  # aquecimento: a 1ª chamada é mais lenta
            prep.append(time.perf_counter() - t0)
            for idx in casos.values():
                t0 = time.perf_counter()
                exp.shap(X.iloc[[idx]])
                por_caso.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            exp.shap(X)
            lote.append(time.perf_counter() - t0)
        out["por_tipo"][tipo] = {
            "preparacao_s": prep, "explicacao_por_caso_s": por_caso,
            "preparacao_mediana_ms": 1000 * float(np.median(prep)),
            "explicacao_por_caso_mediana_ms": 1000 * float(np.median(por_caso)),
            "lote_completo_s": lote, "lote_mediana_s": float(np.median(lote)), "linhas_lote": len(X),
        }
    phi_e, _ = Explicador("Regular").shap(X)
    phi_a, _ = Explicador("Approximate").shap(X)
    out["approximate_vs_regular"] = {
        "max_abs_diff": float(np.abs(phi_e - phi_a).max()),
        "spearman_mediano": float(np.median([spearman(np.abs(phi_e[i]), np.abs(phi_a[i])) for i in range(len(X))])),
        "top1_igual": float(np.mean(np.abs(phi_e).argmax(1) == np.abs(phi_a).argmax(1))),
    }
    return out


def ambiente() -> dict:
    import catboost
    import psutil
    return {
        "python": platform.python_version(), "plataforma": platform.platform(),
        "processador": platform.processor(), "cpus_logicas": os.cpu_count(),
        "memoria_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "catboost": catboost.__version__, "numpy": np.__version__, "pandas": pd.__version__,
    }
