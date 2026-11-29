"""Pruebas de la etapa 6: regla de clases del diseño §2 y partes rescatadas de las fichas (N0-20, TE-15)."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "herramientas"))
import consolidar_6 as c6  # noqa: E402


def test_clase_fuerte_pide_todo():
    assert c6.clase_de(0.01, 0.5, 0.9, True, True, 15) == "fuerte"
    assert c6.clase_de(0.5, 0.01, 0.9, True, True, 14) == "fuerte"          # p_maxT < 0,05 basta como señal
    assert c6.clase_de(0.01, 0.5, 0.9, True, True, None) == "moderada"      # sin lista histórica no hay «fuerte»
    assert c6.clase_de(0.01, 0.5, 0.9, True, False, 20) == "moderada"       # no aguanta el papel de 1549


def test_clase_moderada_y_a_revisar():
    assert c6.clase_de(0.15, 0.5, 0.5, True, False, None) == "moderada"
    assert c6.clase_de(0.15, 0.5, 0.49, True, False, None) == "a_revisar"
    assert c6.clase_de(0.01, 0.001, 0.99, False, True, 20) == "a_revisar"   # sin ganar a los señuelos, nunca sube
    assert c6.clase_de(float("nan"), float("nan"), 0.9, True, True, 20) == "a_revisar"


def test_cuerda_de_total():
    assert c6.cuerda_de_total(np.array([100, 200, 300.0])) == 2
    assert c6.cuerda_de_total(np.array([100, 200, 250.0])) is None
    assert c6.cuerda_de_total(np.array([100, np.nan, 100.0])) is None      # con menos de 3 valores no se decide


def test_repeticion_periodica():
    v = np.array([10, 20, 30] * 6, float)
    lag, frac = c6.repeticion_periodica(v)
    assert lag == 3 and frac == 1.0
    lag, frac = c6.repeticion_periodica(np.arange(1, 30, dtype=float))
    assert frac == 0.0


def test_wilson():
    lo, hi = c6.wilson(30, 100)
    assert 0.21 < lo < 0.22 and 0.39 < hi < 0.40
    assert all(math.isnan(x) for x in c6.wilson(0, 0))
