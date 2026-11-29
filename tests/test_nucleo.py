"""El núcleo en numba da lo mismo que la referencia en Python puro (1000 quipus al azar)."""
import numpy as np
import pytest

from quipu_lab import aleatorio, nucleo

RNG = np.random.default_rng(20261127)


def quipu_al_azar(rng, n_max=24, p_vacio=0.3):
    n = int(rng.integers(3, n_max))
    v = rng.choice([10, 20, 40, 60, 120, 150, 200, 240, 400, 500], size=n).astype(float)
    v[rng.random(n) < p_vacio] = np.nan
    return v


def prefijos(v, U=800.0):
    vacio = np.isnan(v)
    xmin = np.where(vacio, 0.0, v)
    xmax = np.where(vacio, U, v)
    return nucleo.prefijos_nb(xmin, xmax, vacio)


def test_cadena_numba_igual_a_la_referencia_en_1000_quipus():
    rng = np.random.default_rng(1)
    d = np.empty(8, np.int64)
    h = np.empty(8, np.int64)
    e = np.empty(8)
    for caso in range(1000):
        v = quipu_al_azar(rng)
        pmin, pmax, pn = prefijos(v)
        n = len(v)
        fr = np.ones(n + 1, bool)
        if caso % 3 == 0:  # con fronteras exigidas
            fr = rng.random(n + 1) < 0.6
        modo = int(rng.integers(0, 3))
        cadena = [([800.0, 700.0, 500.0], [0, 0, 12]), ([800.0, 580.0], [0, 0]), ([2000.0], [0])][caso % 3]
        obj, hu = np.array(cadena[0]), np.array(cadena[1], dtype=np.int64)
        L = int(rng.integers(2, 13))
        rapido = nucleo.mejor_cadena_nb(pmin, pmax, pn, fr, obj, hu, L, modo, 0.05, 0.05, False, d, h, e)
        ref = nucleo.mejor_cadena_ref(list(pmin), list(pmax), list(pn), list(fr), list(obj), list(hu), L, modo, 0.05, 0.05)
        assert rapido == pytest.approx(ref, abs=1e-12), f"caso {caso}"
        # la versión que reconstruye devuelve el mismo puntaje
        con_ev = nucleo.mejor_cadena_nb(pmin, pmax, pn, fr, obj, hu, L, modo, 0.05, 0.05, True, d, h, e)
        assert con_ev == pytest.approx(rapido, abs=1e-12)
        # y la evidencia reproduce el puntaje: suma de los errores de los bloques
        assert -float(e[:len(obj)].sum()) == pytest.approx(con_ev, abs=1e-12)


def test_tramo_numba_igual_a_la_fuerza_bruta_en_1000_quipus():
    rng = np.random.default_rng(2)
    sal = np.empty(2, np.int64)
    for caso in range(1000):
        v = quipu_al_azar(rng, 30)
        pmin, pmax, pn = prefijos(v, 600.0)
        modo = int(rng.integers(0, 3))
        t = float(rng.choice([500.0, 800.0, 2000.0]))
        rapido = nucleo.mejor_tramo_nb(pmin, pmax, pn, t, modo, 0.05, 0.05, False, sal)
        ref = nucleo.mejor_tramo_ref(list(pmin), list(pmax), list(pn), t, modo, 0.05, 0.05)
        assert rapido == pytest.approx(ref, abs=1e-12), f"caso {caso}"


def test_barajado_numba_igual_a_la_referencia_en_1000_quipus():
    rng = np.random.default_rng(3)
    for caso in range(1000):
        v = rng.permutation(int(rng.integers(1, 40))).astype(float)
        semilla = int(rng.integers(0, 2 ** 62))
        w = v.copy()
        aleatorio.barajar_nb(w, semilla)
        assert (w == aleatorio.barajar_ref(v, semilla)).all()
        assert sorted(w) == sorted(v)  # es una permutación


def test_tramos_que_suman_igual_a_la_fuerza_bruta_en_1000_quipus():
    """N0-01: da lo mismo que la fuerza bruta O(n²), y los vacíos cortan el tramo."""
    rng = np.random.default_rng(4)
    for caso in range(1000):
        v = quipu_al_azar(rng, 40, 0.25)
        objetivo = float(rng.choice([500.0, 700.0, 800.0, 580.0]))
        rapido = {(a, b) for a, b, _ in nucleo.tramos_que_suman(v, objetivo)}
        bruto = set()
        for i in range(len(v)):
            for j in range(i, len(v)):
                tr = v[i:j + 1]
                if not np.isnan(tr).any() and tr.sum() == objetivo:
                    bruto.add((i, j))
        assert rapido == bruto, f"caso {caso}"


def test_tramos_con_tolerancia():
    v = np.array([100.0, 99.0, 1.0, 300.0])
    assert {(a, b) for a, b, _ in nucleo.tramos_que_suman(v, 200.0, 0)} == {(0, 2)}
    assert {(a, b) for a, b, _ in nucleo.tramos_que_suman(v, 200.0, 1)} == {(0, 1), (0, 2)}


def test_un_vacio_no_inventa_sumas():
    # 400 [vacío] 400: sin vacío serían 800 en dos cuerdas vecinas; con el vacío en medio, ningún tramo suma 800 sin él
    v = np.array([400.0, np.nan, 400.0])
    assert nucleo.tramos_que_suman(v, 800.0) == []
    # con rangos, el tramo completo sí es compatible con 800: [400, 400 + U, ...]
    pmin, pmax, pn = nucleo.prefijos_nb(np.array([400.0, 0.0, 400.0]), np.array([400.0, 500.0, 400.0]),
                                        np.array([False, True, False]))
    fr = np.ones(4, bool)
    assert nucleo.error_bloque_nb(pmin, pmax, pn, fr, 0, 2, 800.0, 1, 0.0, 0.05) == pytest.approx(0.05)  # compatible, con costo
    assert nucleo.error_bloque_nb(pmin, pmax, pn, fr, 0, 2, 800.0, 0, 0.0, 0.05) == 1.0                  # exacta: no vale
