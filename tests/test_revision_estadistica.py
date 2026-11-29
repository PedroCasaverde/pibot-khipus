"""Pruebas de herramientas/revision_estadistica.py: la regla de nulos constantes, el puesto contra un fondo, Wilson, las
cuentas de especificidad por lista, los pesos al azar, la dominancia y la comprobación del espacio entre lo estatal y lo
local. Con datos sintéticos (no necesitan las salidas), salvo la última, que se salta si no están."""
import sys
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "herramientas"))

import revision_estadistica as rv  # noqa: E402
from quipu_lab.combinar import P_MAX  # noqa: E402

NAN = np.nan


# --- regla de nulos constantes -------------------------------------------------------------------------------------------

def test_regla_corpus_cuenta_el_nulo_constante_y_la_validacion_lo_quita():
    # cadena larga en su piso; la auxiliar 2 tiene nulo constante (p = 1, z vacío)
    P = np.array([[1 / 20001, 0.5, 1.0]])
    Z = np.array([[4.0, 0.0, NAN]])
    p_corpus = rv.p_combinado(P, Z, "corpus")[0]
    p_valid = rv.p_combinado(P, Z, "validacion")[0]
    # con la regla del corpus el p = 1 (acotado a 1 − 1/1001) pesa en contra: el combinado empeora mucho
    assert p_valid < p_corpus
    assert p_valid == pytest.approx(rv.p_combinado(P[:, :2], Z[:, :2], "corpus")[0])
    # tan(−0,499 π) ≈ −318: una prueba sin información le quita media señal a una en su piso
    assert np.tan((0.5 - P_MAX) * np.pi) == pytest.approx(-318.0, abs=1.0)


def test_regla_validacion_saca_al_quipu_si_la_cadena_larga_no_tiene_z():
    P = np.array([[1.0, 0.01, 0.02], [0.3, 0.2, 0.1]])
    Z = np.array([[NAN, 2.0, 2.0], [0.5, 0.8, 1.2]])
    p = rv.p_combinado(P, Z, "validacion")
    assert np.isnan(p[0]) and not np.isnan(p[1])
    assert not np.isnan(rv.p_combinado(P, Z, "corpus")[0])      # con la regla del corpus sigue en la familia


def test_regla_desconocida_falla():
    with pytest.raises(ValueError):
        rv.aplicar_regla(np.ones((1, 3)), np.ones((1, 3)), "otra")


def test_estadistico_orden_desempata_por_z():
    P = np.array([[0.01, 0.01, 0.01], [0.01, 0.01, 0.01]])
    Z = np.array([[1.0, 1.0, 1.0], [3.0, 3.0, 20.0]])          # el 20 se acota a 8
    s = rv.estadistico_orden(P, Z, "corpus")
    assert s[1] > s[0]
    assert s[1] - s[0] == pytest.approx(1e-6 * ((3 + 3 + 8) / 3 - 1))


# --- puesto contra un fondo ------------------------------------------------------------------------------------------------

def test_puesto_quita_al_anfitrion_y_no_hallado():
    fondo = {"A": 5.0, "B": 4.0, "C": 3.0, "D": NAN}
    pu = rv.puestos_contra(np.array([3.5, 3.5, NAN, 6.0]), np.array(["X", "A", "A", "B"]), fondo)
    # 3,5 tiene 2 mayores (A y B): puesto 3; si su anfitrión es A, no cuenta: puesto 2; sin puntaje: 10⁶; 6,0: primero
    assert list(pu) == [3, 2, 10 ** 6, 1]


def test_wilson_conocido():
    lo, hi = rv.wilson(20, 51)
    assert lo == pytest.approx(0.270, abs=0.002) and hi == pytest.approx(0.529, abs=0.002)
    assert rv.wilson(0, 10)[0] == pytest.approx(0.0, abs=1e-12)


# --- especificidad por lista -----------------------------------------------------------------------------------------------

def test_victorias_no_cuenta_empates():
    A = np.array([[3.0, 1.0, 2.0], [1.0, 5.0, 5.0], [0.0, 0.0, 4.0]])
    assert list(rv.victorias(A)) == [1, 0, 1]


def test_percentil_medio_y_lugar():
    A = np.array([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
    pm = rv.percentil_medio(A)
    assert pm == pytest.approx([(0.5 / 3 + 2.5 / 3) / 2, 1.5 / 3, (2.5 / 3 + 0.5 / 3) / 2])
    lugar, p = rv.lugar_entre(np.array([5.0, 7.0, 5.0, 1.0]), 0)
    assert lugar == 3 and p == pytest.approx(3 / 4)            # la empatada cuenta en contra


def test_descomponer_solo_efecto_de_fila():
    rng = np.random.default_rng(1)
    fila = rng.normal(size=(40, 1))
    A = fila + np.zeros((40, 6))
    d = rv.descomponer(A)
    assert d["quipu"] == pytest.approx(1.0) and d["lista"] == pytest.approx(0.0, abs=1e-12)
    B = A + np.array([0, 1, 2, 3, 4, 5.0])
    d2 = rv.descomponer(B)
    assert d2["lista"] > 0 and d2["quipu"] + d2["lista"] + d2["resto"] == pytest.approx(1.0)
    assert d2["resto"] == pytest.approx(0.0, abs=1e-9)


# --- firmeza del criterio --------------------------------------------------------------------------------------------------

def test_pesos_al_azar_una_fila_dominante_siempre_entra():
    X = np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.5, 0.2, 0.1]])
    frec, top = rv.frecuencia_pesos(X, n=500, k=1)
    assert frec[0] == 1.0 and frec[1] == 0.0 and top.shape == (1, 500)


def test_dominancia():
    X = np.array([[1.0, 1.0], [1.0, 0.5], [0.2, 2.0], [1.0, 1.0]])
    d = rv.dominados(X)
    assert (0, 1) in d and (3, 1) in d
    assert (0, 3) not in d and (3, 0) not in d                  # iguales: nadie domina
    assert all(j != 2 for _, j in d)                            # el 2 es el mejor en la segunda columna


# --- comprobación de Rojas -------------------------------------------------------------------------------------------------

def _fronteras(n, cortes):
    f = np.zeros(n + 1, dtype=bool)
    f[0] = f[n] = True
    for k in cortes:
        f[k] = True
    return f


def _bloque(k, desde, hasta, enc=True):
    return {"bloque": k, "desde": desde, "hasta": hasta, "encontrado": enc}


def test_espacio_en_la_ficha_con_los_7_grupos_de_la_web():
    # la ficha: 1–2 | 3–6 | 7–12 | 13–21 | 22–24 | 25 | 26 (0-basado: cortes en 2, 6, 12, 21, 24, 25)
    f = _fronteras(26, [2, 6, 12, 21, 24, 25])
    ev = [_bloque(1, 0, 1), _bloque(2, 2, 5), _bloque(3, 6, 11), _bloque(4, 12, 20)]
    o = rv.espacio_estatal_local(f, ev)
    assert o["espacio_de_grupo"] is True and o["cuerdas_entre"] == 0
    assert o["grupos_tramo_estatal"] == 2 and o["grupos_tramo_local"] == 2


def test_espacio_leido_al_reves_y_sin_cambio_de_grupo():
    # lectura invertida: el tramo estatal está a la derecha del local
    f = _fronteras(20, [3])
    ev = [_bloque(1, 15, 17), _bloque(2, 12, 14), _bloque(3, 8, 10, enc=False), _bloque(4, 5, 7)]
    o = rv.espacio_estatal_local(f, ev, sin_grupo=np.zeros(20, dtype=bool))
    assert o["espacio_de_grupo"] is False and o["cuerdas_entre"] == 1     # la cuerda 11, sin cambio de grupo
    assert o["locales_encontrados"] == 1 and o["grupos_tramo_local"] == 1
    assert o["cuerdas_sin_grupo_en_tramos"] == 0


def test_espacio_sin_tramo_estatal_no_se_puede_decir():
    f = _fronteras(10, [5])
    o = rv.espacio_estatal_local(f, [_bloque(3, 6, 9), _bloque(5, 0, 2)])
    assert o["espacio_de_grupo"] is None and "estatal" in o["nota"]
    assert o["grupos_tramo_local"] == 1


def test_espacio_tramos_que_se_pisan():
    f = _fronteras(10, [5])
    o = rv.espacio_estatal_local(f, [_bloque(1, 0, 4), _bloque(3, 3, 6)])
    assert o["espacio_de_grupo"] is None and "pisan" in o["nota"]


# --- con las salidas reales (se salta si no están) -------------------------------------------------------------------------

RESUMEN = RAIZ / "salidas" / "revision-estadistica" / "resumen.json"


@pytest.mark.skipif(not RESUMEN.exists(), reason="no está salidas/revision-estadistica/resumen.json (no va a git)")
def test_resumen_reproduce_las_comprobaciones():
    import json
    r = json.loads(RESUMEN.read_text(encoding="utf-8"))
    assert all(v for k, v in r["a_r5"]["comprobaciones"].items() if not k.startswith("reales_con"))
    assert r["c_especificidad"]["ficha_gana_igual_que_m1"]
    corpus = next(f for f in r["b_regla_nulos"]["tabla"] if f["regla"] == "corpus")
    assert corpus["candidatos_que_se_mantienen"] == [1, 2, 3, 4, 5] and corpus["pasan_filtro_q<0,20"] == 10
    if "e_conteo_corpus" in r:
        c = r["e_conteo_corpus"]["comprobaciones"]
        assert c["maximos_iguales_a_la_etapa4"] and c["sumas_de_5_iguales_a_la_etapa4"]
