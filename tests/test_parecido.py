"""Parecido con el modelo y cuerdas que valen la suma de otras (`quipu_lab/parecido.py`, 28-nov). Con quipus sintéticos."""
import csv

import numpy as np
import pytest

from conftest import RAIZ, VALORES_FICHA, quipu_de
from quipu_lab import parecido


def test_la_ficha_se_parece_al_cien_por_ciento(ficha_q):
    p = parecido.parecido_quipu(ficha_q)
    assert p["evaluable"]
    assert p["bloques_encontrados"] == 6 and p["con_valores_registrados"] == 6 and p["n_bloques"] == 6
    assert p["parecido_pct"] == 100 and p["error_medio_pct"] == 0.0
    # todas las fronteras son de grupo en el quipu sintético; de los 7 bordes (6 inicios y el fin del último), los que caen
    # en los extremos del quipu no cuentan: 5 de 5, como en «Compara tu quipu»
    assert (p["cortes_en_borde_de_grupo"], p["bordes_considerados"]) == (5, 5)


def test_la_ficha_con_una_cuerda_vacia_baja_los_valores_registrados():
    v = list(VALORES_FICHA)
    v[7] = None  # una cuerda del bloque 7–12 (800) sin nudos: el bloque solo cierra si la vacía vale lo justo
    p = parecido.parecido_quipu(quipu_de(v))
    assert p["bloques_encontrados"] == 6 and p["con_valores_registrados"] == 5 and p["parecido_pct"] == 100


def test_un_quipu_al_azar_se_parece_poco():
    rng = np.random.default_rng(2026)
    for _ in range(10):
        q = quipu_de([float(x) for x in rng.integers(1, 40, size=30)])
        p = parecido.parecido_quipu(q)
        assert p["bloques_encontrados"] <= 2 and p["parecido_pct"] <= 33 and p["error_medio_pct"] > 50


def test_definicion_desde_evidencia():
    ev = [{"bloque": 1, "desde": 0, "hasta": 1, "error": 0.0, "encontrado": True, "n_vacios": 0},
          {"bloque": 2, "desde": 2, "hasta": 5, "error": 0.08, "encontrado": True, "n_vacios": 1},
          {"bloque": 3, "desde": 6, "hasta": 8, "error": 0.5, "encontrado": False, "n_vacios": 0}]
    fg = np.array([True, False, True, False, False, False, False, False, False, True])  # n = 9 cuerdas
    p = parecido.parecido_desde_evidencia(ev, fg)
    # 2 encontrados de 6 → 33 %; los 3 bloques que no están en la evidencia valen error 1: 100 × (−puntaje) / 6
    assert p["bloques_encontrados"] == 2 and p["con_valores_registrados"] == 1 and p["parecido_pct"] == 33
    assert p["error_medio_pct"] == pytest.approx(100 * (0 + 0.08 + 0.5 + 3) / 6)
    # lectura directa: inicios 0 (extremo, no cuenta), 2 (sí) y 6 (no); fin del último, 9 (extremo, no cuenta)
    assert (p["cortes_en_borde_de_grupo"], p["bordes_considerados"]) == (1, 2)
    # lectura invertida: los inicios son hasta + 1 (2, 6 y 9) y el fin del último es su desde (6)
    pi = parecido.parecido_desde_evidencia(ev, fg, "invertida")
    assert (pi["cortes_en_borde_de_grupo"], pi["bordes_considerados"]) == (1, 3)
    assert parecido.parecido_desde_evidencia([], None)["parecido_pct"] == 0
    # 5 de 6 se redondea a 83 y 4 de 6 a 67
    enc = [dict(b, encontrado=True, error=0.0) for b in ev]
    assert parecido.parecido_desde_evidencia(enc * 2, fg)["parecido_pct"] == 100
    assert parecido.parecido_desde_evidencia((enc * 2)[:5], fg)["parecido_pct"] == 83
    assert parecido.parecido_desde_evidencia((enc * 2)[:4], fg)["parecido_pct"] == 67


def _fronteras(n, inicios):
    f = np.zeros(n + 1, dtype=bool)
    f[0] = f[n] = True
    f[list(inicios)] = True
    return f


def test_cuerdas_que_valen_la_suma_de_otras():
    # grupos: [10, 20, 30] [45] [5, 40] [7, 0] [None, 3]
    v = np.array([10, 20, 30, 45, 5, 40, 7, 0, np.nan, 3], dtype=float)
    fg = _fronteras(len(v), [3, 4, 6, 8])
    s = parecido.sumas_de_otras(v, fg)
    claves = {(x["cuerda"], x["tipo"], tuple(x["sumandos"])) for x in s}
    assert (2, "mismo_grupo", (0, 1)) in claves          # 30 = 10 + 20 (el resto de su grupo)
    assert (3, "grupo_vecino", (4, 5)) in claves         # 45 = 5 + 40 (grupo vecino de la derecha)
    # 7 = 7 + 0 no es una suma (un solo sumando distinto de 0) y el grupo con una vacía no cuenta
    assert not any(x["cuerda"] in (6, 9) for x in s)
    assert len(s) == 2
    for x in s:
        assert v[x["sumandos"]].sum() == x["valor"] == v[x["cuerda"]]


def test_la_ficha_tiene_un_total_dentro_de_su_grupo_y_ninguno_de_grupo_vecino():
    ruta = RAIZ / "recursos" / "ficha-QU10001-completa.csv"
    if not ruta.exists():
        pytest.skip("falta recursos/ficha-QU10001-completa.csv (no va a git)")
    filas = [f for f in csv.DictReader(ruta.open(encoding="utf-8")) if "." not in f["cuerda"]]
    v = np.array([float(f["valor"]) for f in filas])
    g = [f["grupo_web"] for f in filas]
    fg = _fronteras(len(v), [i for i in range(1, len(g)) if g[i] != g[i - 1]])
    inicios = [i for i in range(1, len(g)) if g[i] != g[i - 1]]
    p = parecido.parecido_quipu(quipu_de([float(x) for x in v], borde_grupo=inicios))
    assert (p["parecido_pct"], p["cortes_en_borde_de_grupo"], p["bordes_considerados"]) == (100, 5, 5)
    s = parecido.sumas_de_otras(v, fg)
    # la cuerda 11 (400) vale 120 + 60 + 120 + 60 + 40, el resto de su grupo (cuerdas 7 a 12, el 800 de la comunidad);
    # con la regla del tablero (grupo vecino completo) la ficha no tiene ninguna
    assert [(x["cuerda"], x["tipo"], x["valor"], x["sumandos"]) for x in s] == [(10, "mismo_grupo", 400.0, [6, 7, 8, 9, 11])]
