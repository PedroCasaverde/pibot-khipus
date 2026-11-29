"""Pruebas de las reglas de la tarea M1 (herramientas/m1_seleccion.py): z, percentil entre 51 z y criterio del top 5."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "herramientas"))

import m1_seleccion as m1  # noqa: E402


def test_z_regla_degenerado_es_cero_inf_es_tope_y_no_evaluable_fuera():
    z = m1.z_regla([np.nan, np.inf, -20.0, 1.5, np.nan], [True, True, True, True, False])
    assert z[0] == 0.0 and z[1] == 8.0 and z[2] == -8.0 and z[3] == 1.5 and np.isnan(z[4])


def test_z_de_vector_igual_que_el_motor():
    nul = np.array([1.0, 2.0, 3.0, 4.0])
    assert np.isclose(m1.z_de_vector(nul, 5.0), (5.0 - 2.5) / np.std(nul, ddof=1))
    assert m1.z_de_vector(np.ones(5), 2.0) == np.inf
    assert np.isnan(m1.z_de_vector(np.ones(5), 1.0))


def test_percentil_vale_uno_solo_si_supera_a_todos_y_los_empates_cuentan_en_contra():
    zs = np.arange(50, dtype=float)                      # 0 … 49
    pct, p_s, margen, ns = m1.percentil(50.0, zs)
    assert pct == 1.0 and np.isclose(p_s, 1 / 51) and margen == 1.0 and ns == 50
    pct, p_s, margen, _ = m1.percentil(49.0, zs)          # empata con el mayor
    assert pct < 1.0 and np.isclose(pct, 50 / 51) and np.isclose(p_s, 2 / 51) and margen == 0.0
    pct, _, _, ns = m1.percentil(-1.0, np.r_[zs[:10], np.nan])
    assert np.isclose(pct, 1 / 11) and ns == 10


def test_criterio_compuerta_relleno_y_componentes():
    n = 8
    t = pd.DataFrame({
        "unidad_id": [f"u{i}" for i in range(n)], "codigo_qu": [f"c{i}" for i in range(n)],
        "p_comb": np.linspace(0.001, 0.8, n), "q_bh": [0.01, 0.1, 0.15, 0.3, 0.4, 0.6, 0.7, 0.9],
        "pct": [1.0, 0.5, 0.2, 0.9, 0.9, 1.0, 1.0, 1.0], "encontrados_N3-01": [0, 6, 3, 6, 6, 6, 6, 6],
        "g": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], "ocupa_puesto": [True] * n})
    top, pob = m1.criterio(t, "pct", "g")
    assert np.isclose(pob.set_index("unidad_id").at["u0", "S"], 1.0)
    assert np.isclose(pob.set_index("unidad_id").at["u7", "G"], 1.0)
    assert list(top["marca"][:3]) == ["", "", ""]                      # 3 pasan la compuerta q < 0,20
    assert list(top["marca"][3:]) == ["sin señal suficiente"] * 2      # se completa con q < 0,50
    assert set(top["unidad_id"][3:]) == {"u3", "u4"}
    assert list(top["puesto_top5"]) == [1, 2, 3, 4, 5]
