"""Métricas de los experimentos (diseño §2bis.4).

Son funciones puras sobre arreglos, para poder probarlas con respuestas conocidas. `agregar.py` las llama con las
tablas de resultados. Las que necesitan plantados o barajados de control (R@5, FPR, AUC…) quedan listas aquí y se
alimentan cuando la oleada O1 agrega el generador de plantados.

Un **intervalo al 95 %** es el rango en que cae el valor verdadero con un 95 % de confianza. Para una proporción
(como R@5 o la FPR) se usa el intervalo binomial exacto de Clopper–Pearson; para el resto, un bootstrap con
semilla fija.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class Metrica:
    valor: float
    ic_bajo: float | None = None
    ic_alto: float | None = None
    n: int = 0


def intervalo_binomial(k: int, n: int, confianza: float = 0.95) -> tuple[float, float]:
    """Intervalo exacto de Clopper–Pearson para una proporción k de n."""
    if n == 0:
        return (float("nan"), float("nan"))
    a = (1 - confianza) / 2
    bajo = 0.0 if k == 0 else float(stats.beta.ppf(a, k, n - k + 1))
    alto = 1.0 if k == n else float(stats.beta.ppf(1 - a, k + 1, n - k))
    return bajo, alto


def proporcion(exitos: np.ndarray) -> Metrica:
    e = np.asarray(exitos, dtype=bool)
    lo, hi = intervalo_binomial(int(e.sum()), len(e))
    return Metrica(float(e.mean()) if len(e) else float("nan"), lo, hi, len(e))


def recall_en_top(puestos: np.ndarray, k: int = 5) -> Metrica:
    """R@k: fracción de ensayos con un plantado entre los k primeros del ranking (puesto 1 = primero)."""
    return proporcion(np.asarray(puestos) <= k)


def mrr(puestos: np.ndarray) -> float:
    """Media del inverso del puesto del primer plantado."""
    p = np.asarray(puestos, dtype=float)
    return float(np.mean(1.0 / p)) if len(p) else float("nan")


def precision_en_top(es_plantado_ordenado: np.ndarray, k: int = 5) -> float:
    """P@k de un ranking: fracción de los k primeros que son plantados (entrada ordenada de mayor a menor puntaje)."""
    x = np.asarray(es_plantado_ordenado, dtype=bool)[:k]
    return float(x.mean()) if len(x) else float("nan")


def precision_promedio(es_plantado_ordenado: np.ndarray) -> float:
    """AP: promedio de la precisión en cada acierto del ranking."""
    x = np.asarray(es_plantado_ordenado, dtype=bool)
    if x.sum() == 0:
        return float("nan")
    acumulado = np.cumsum(x)
    return float(np.sum((acumulado / np.arange(1, len(x) + 1))[x]) / x.sum())


def auc(puntaje_positivos: np.ndarray, puntaje_negativos: np.ndarray) -> float:
    """Área bajo la curva ROC: probabilidad de que un positivo puntúe más que un negativo (los empates cuentan 1/2)."""
    a = np.asarray(puntaje_positivos, dtype=float)
    b = np.asarray(puntaje_negativos, dtype=float)
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    r = stats.rankdata(np.concatenate([a, b]))
    u = r[: len(a)].sum() - len(a) * (len(a) + 1) / 2
    return float(u / (len(a) * len(b)))


def fpr_en_alfa(p_valores: np.ndarray, alfa: float) -> Metrica:
    """Tasa de falsos positivos: fracción de barajados con p ≤ alfa. Debe quedar cerca de alfa."""
    return proporcion(np.asarray(p_valores) <= alfa)


def ks_uniforme(p_valores: np.ndarray) -> float:
    """Estadístico D de Kolmogorov–Smirnov de los p contra la uniforme (0 = perfectamente calibrado)."""
    p = np.asarray(p_valores, dtype=float)
    return float(stats.kstest(p, "uniform").statistic) if len(p) else float("nan")


def bootstrap_ic(valores: np.ndarray, estadistico=np.mean, B: int = 1000, semilla: int = 1) -> tuple[float, float]:
    """Intervalo percentil al 95 % por bootstrap (con semilla fija)."""
    v = np.asarray(valores, dtype=float)
    if len(v) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(semilla)
    est = [estadistico(rng.choice(v, size=len(v), replace=True)) for _ in range(B)]
    return float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """Valores q de Benjamini–Hochberg (control de la tasa de falsos descubrimientos)."""
    p = np.asarray(p, dtype=float)
    n = len(p)
    if n == 0:
        return p
    orden = np.argsort(p, kind="mergesort")
    q = p[orden] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[orden] = np.minimum(q, 1.0)
    return out


def p_maxt(z_real: np.ndarray, max_z_nulos: np.ndarray) -> np.ndarray:
    """p ajustado de Westfall–Young: (1 + #{barajadas con máx z ≥ z real}) / (B + 1) para cada quipu."""
    m = np.sort(np.asarray(max_z_nulos, dtype=float))
    z = np.asarray(z_real, dtype=float)
    mayores = len(m) - np.searchsorted(m, z - 1e-12, side="left")
    return (1 + mayores) / (len(m) + 1)
