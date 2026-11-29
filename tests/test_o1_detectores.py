"""Pruebas de la O1: N3-01 (cadena con huecos), el modo de tolerancia binario (N0-05), la desviación nula como ruido de
redondeo (N0-11) y la conservación del nulo base (N1-01)."""
import numpy as np
import pytest

from conftest import VALORES_FICHA, quipu_de
from quipu_lab import detectores, nucleo, nulos, plantillas
from quipu_lab.aleatorio import SplitMix64
from test_nucleo import prefijos, quipu_al_azar


def test_modo_binario_numba_igual_a_la_referencia():
    rng = np.random.default_rng(31)
    d = np.empty(8, np.int64)
    h = np.empty(8, np.int64)
    e = np.empty(8)
    for caso in range(500):
        v = quipu_al_azar(rng)
        pmin, pmax, pn = prefijos(v)
        fr = np.ones(len(v) + 1, bool)
        obj, hu = np.array([800.0, 700.0, 500.0]), np.array([0, 0, 12], dtype=np.int64)
        L = int(rng.integers(2, 13))
        umbral = float(rng.choice([0.0001, 0.05, 0.1]))
        rapido = nucleo.mejor_cadena_nb(pmin, pmax, pn, fr, obj, hu, L, 3, umbral, 0.05, False, d, h, e)
        ref = nucleo.mejor_cadena_ref(list(pmin), list(pmax), list(pn), list(fr), list(obj), list(hu), L, 3, umbral, 0.05)
        assert rapido == pytest.approx(ref, abs=1e-12)
        assert rapido == round(rapido)              # binario: el puntaje es un entero (−bloques que no acertaron)


def test_modo_binario_en_la_ficha(ficha_q):
    f = plantillas.ficha_QU10001()
    det = detectores.obtener("cadena_ordenada", {"cadenas": {"estado": [800, 700, {"aparte": 500}]}}, tolerancia="binaria", tolerancia_pct=0.1)
    assert det.puntuar(ficha_q, f).puntaje == 0.0
    vals = list(VALORES_FICHA)
    vals[3] += 10                                  # 710 en vez de 700: dentro del 10 %, cuenta como acierto
    assert det.puntuar(quipu_de(vals), f).puntaje == 0.0
    assert det.puntuar(quipu_de([v * 30 for v in VALORES_FICHA]), f).puntaje <= -2.0   # todo ×30: ninguna cuerda cabe en un bloque


def test_n3_01_encuentra_la_ficha_y_cuerdas_ajenas_entre_bloques(ficha_q):
    f = plantillas.ficha_QU10001()
    det = detectores.obtener("cadena_con_huecos", {})
    assert det.puntuar(ficha_q, f).puntaje == 0.0
    # un 800 y un 700 con DOS cuerdas ajenas en medio: la cadena ordenada pierde un bloque, la de N3-01 no
    q = quipu_de([400, 400, 33, 77, 150, 150, 200, 200, 500])
    c = {"estado": [800, 700, {"aparte": 500}]}
    normal = detectores.obtener("cadena_ordenada", {"cadenas": c}).puntuar(q, f).puntaje
    huecos = detectores.obtener("cadena_con_huecos", {"cadenas": c}).puntuar(q, f).puntaje
    assert normal < -0.05 and huecos == pytest.approx(0.0, abs=1e-12)
    # con hueco_entre_bloques = 0 es exactamente la cadena ordenada
    cero = detectores.obtener("cadena_con_huecos", {"cadenas": c, "hueco_entre_bloques": 0, "max_cuerdas_por_bloque": 12})
    assert cero.puntuar(q, f).puntaje == pytest.approx(normal, abs=1e-12)


def test_n3_01_barajadas_igual_que_puntuar():
    rng = np.random.default_rng(5)
    f = plantillas.ficha_QU10001()
    det = detectores.obtener("cadena_con_huecos", {})
    for _ in range(25):
        q = quipu_de([None if x != x else float(x) for x in quipu_al_azar(rng, 30)])
        sem = np.array([int(rng.integers(0, 2 ** 62)) for _ in range(3)], dtype=np.uint64)
        rapido = det.puntuar_barajadas(q, f, sem)
        lento = np.empty_like(rapido)
        nulo = nulos.obtener("barajar_valores_vacios_fijos")
        for b, s in enumerate(sem):
            qb = nulo.generar(q, SplitMix64(int(s)))
            for c, dire in enumerate(("directa", "invertida")):
                r = det.puntuar(qb, f, dire)
                lento[b, c] = np.nan if r.puntaje is None else r.puntaje
        assert np.allclose(rapido, lento, equal_nan=True)


def test_el_nulo_base_conserva_lo_que_dice_conservar():
    """N1-01: mismo multiconjunto de valores, mismos vacíos (con su rango), mismos colores y grupos, mismo largo."""
    rng = np.random.default_rng(8)
    nulo = nulos.obtener("barajar_valores_vacios_fijos")
    for caso in range(200):
        v = quipu_al_azar(rng, 40, 0.35)
        q = quipu_de([None if x != x else float(x) for x in v], borde_color=[k for k in (3, 7) if k < len(v)], borde_grupo=[k for k in (5,) if k < len(v)])
        b = nulo.generar(q, SplitMix64(caso))
        assert b.n == q.n
        assert sorted(b.valor[~np.isnan(b.valor)]) == sorted(q.valor[~np.isnan(q.valor)])
        assert np.array_equal(np.isnan(b.valor), np.isnan(q.valor))
        assert np.array_equal(b.vmin[np.isnan(b.valor)], q.vmin[np.isnan(q.valor)])
        assert np.array_equal(b.vmax[np.isnan(b.valor)], q.vmax[np.isnan(q.valor)])
        assert np.array_equal(b.frontera_color, q.frontera_color) and np.array_equal(b.frontera_grupo, q.frontera_grupo)


def test_la_busqueda_completa_se_repite_en_cada_barajada():
    """N1-02: el detector y el nulo comparten la misma función: `puntuar_barajadas` da lo mismo que barajar y llamar a
    `puntuar` (con toda la búsqueda), no que reusar los bloques que encontró el quipu real."""
    f = plantillas.ficha_QU10001()
    det = detectores.obtener("cadena_ordenada", {})
    q = quipu_de(VALORES_FICHA)
    sem = np.array([11, 22, 33, 44], dtype=np.uint64)
    m = det.puntuar_barajadas(q, f, sem)
    nulo = nulos.obtener("barajar_valores_vacios_fijos")
    for b, s in enumerate(sem):
        qb = nulo.generar(q, SplitMix64(int(s)))
        assert m[b, 0] == pytest.approx(det.puntuar(qb, f, "directa").puntaje, abs=1e-12)
        assert m[b, 1] == pytest.approx(det.puntuar(qb, f, "invertida").puntaje, abs=1e-12)
    assert m.max() < 0       # la ficha barajada ya no se reconoce entera
