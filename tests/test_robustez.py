"""Pruebas de la etapa 5 (`quipu_lab/robustez.py`): perturbaciones, orden, acuerdo entre listas y lista del multiverso."""
import numpy as np
import pytest

from conftest import VALORES_FICHA, quipu_de
from quipu_lab import plantillas, robustez as R


def ficha():
    return quipu_de(VALORES_FICHA, borde_grupo=[6, 12], borde_color=[3, 6, 12])


def test_sin_cuerda_quita_una_y_funde_las_fronteras():
    q = ficha()
    n = q.n
    q2 = R.sin_cuerda(q, 6)
    assert q2.n == n - 1
    assert len(q2.frontera_grupo) == n and len(q2.frontera_color) == n
    assert np.array_equal(q2.valor, np.delete(q.valor, 6))
    # la frontera entre la cuerda 5 y la 7 existe si existía alguna de las dos (la 6 y la 7 de q)
    assert q2.frontera_grupo[6] == (q.frontera_grupo[6] or q.frontera_grupo[7])
    # el resto de las fronteras no se mueve
    assert np.array_equal(q2.frontera_grupo[:6], q.frontera_grupo[:6])
    assert np.array_equal(q2.frontera_grupo[7:], q.frontera_grupo[8:])
    assert q2.frontera_grupo[0] and q2.frontera_grupo[-1]


def test_sin_cuerda_en_los_extremos():
    q = ficha()
    assert R.sin_cuerda(q, 0).n == q.n - 1 and R.sin_cuerda(q, q.n - 1).n == q.n - 1
    with pytest.raises(IndexError):
        R.sin_cuerda(q, q.n)


def test_ruido_cambia_poco_no_baja_de_uno_y_es_reproducible():
    v = np.tile(np.array([1.0, 5.0, 40.0, 300.0]), 500)
    q = quipu_de(list(v))
    a = R.con_ruido(q, np.random.default_rng(7))
    b = R.con_ruido(q, np.random.default_rng(7))
    assert np.array_equal(a.valor, b.valor, equal_nan=True)
    vac = np.isnan(a.valor)
    cam = (~vac) & (a.valor != q.valor)
    assert 0.03 < vac.mean() < 0.07 and 0.03 < cam.mean() < 0.07          # 5 % y 5 %
    assert np.all(np.abs(a.valor[cam] - q.valor[cam]) == 1)
    assert np.nanmin(a.valor) >= 1
    # una cuerda que pasó a vacío no conserva su valor como rango: va de 0 al tope
    assert np.all(a.vmin[vac] == 0) and np.all(a.vmax[vac] >= 300)


def test_ruido_no_toca_los_vacios_que_ya_estaban():
    v = np.array([10.0, np.nan, 20.0, np.nan] * 100)
    q = quipu_de(list(v))
    a = R.con_ruido(q, np.random.default_rng(3))
    assert np.all(np.isnan(a.valor[1::2]))


def test_puestos_y_orden_por_p_con_desempate_por_z():
    P = np.array([[0.001, 0.5], [0.001, 0.5], [0.2, 0.5], [np.nan, 0.5]])
    Z = np.array([[3.0, 0.0], [5.0, 0.0], [1.0, 0.0], [9.0, 0.0]])
    sc, p = R.puntaje_orden(P, Z, np.array([1.0, 1.0]))
    assert np.isnan(p[3]) and np.isnan(sc[3])            # sin núcleo no hay puesto
    pu = R.puestos(sc)
    assert list(pu[:3]) == [2, 1, 3] and np.isnan(pu[3])  # mismo p: manda el z; p distinto no se reordena
    sz, _ = R.puntaje_orden(P, Z, np.array([1.0, 1.0]), "z")
    assert R.puestos(sz)[2] == 3


def test_el_nucleo_manda_la_evaluabilidad():
    import pandas as pd
    w = pd.DataFrame({"p_N3-01": [np.nan, 0.01], "z_N3-01": [np.nan, 3.0], "p_N0-02": [0.01, 0.01], "z_N0-02": [3.0, 3.0],
                      "p_N1-24": [0.5, 0.5], "z_N1-24": [0.0, 0.0]}, index=["a", "b"])
    assert np.isnan(R.ranking(w)["puesto"].iloc[0]) and R.ranking(w)["puesto"].iloc[1] == 1
    assert R.ranking(w, nucleo="N0-02")["puesto"].notna().all()


def test_jaccard_y_rbo():
    assert R.jaccard("abc", "abc") == 1 and R.jaccard("abc", "def") == 0 and R.jaccard("ab", "bc") == pytest.approx(1 / 3)
    assert R.rbo(list("abcde"), list("abcde")) == pytest.approx(1.0)
    assert R.rbo(list("abcde"), list("vwxyz")) == 0
    # cambiar de lugar los primeros pesa más que cambiar los últimos
    assert R.rbo(list("abcde"), list("bacde")) < R.rbo(list("abcde"), list("abced"))


def test_el_multiverso_esta_fijado_y_sin_repetidos_ocultos():
    m = R.multiverso()
    nombres = [c["nombre"] for c in m]
    assert len(nombres) == len(set(nombres)) == 44 and nombres[0] == "P0-principal"
    assert sum(1 for c in m if c.get("duplicada_de")) == 5
    assert all(n in R.NO_INFORMATIVAS for n in R.NO_INFORMATIVAS) and len(R.NO_INFORMATIVAS) == 2
    # el factorial mínimo de la N6-09: 2 plantillas × 3 tolerancias × 2 nulos
    assert sum(1 for c in m if c["familia"] == "factorial") == 12
    # ninguna configuración principal usa «cero» para las cuerdas sin nudos
    assert m[0]["nudos"] == "vacio" and all(c["nudos"] in ("vacio", "cero", "rango") for c in m)
    # los componentes de la principal son los de la etapa 4: semilla común y nulo base
    comps = R.comps_de(m[0])
    assert [c.entrada for c in comps] == ["N3-01", "N0-02", "N1-24"] and all(c.semilla == 20261128 for c in comps)


def test_las_claves_de_los_componentes_distinguen_lo_que_cambia():
    a = R.Comp("N3-01")
    assert a.clave() == R.Comp("N3-01").clave()
    assert len({a.clave(), R.Comp("N3-01", tol="exacta").clave(), R.Comp("N3-01", semilla=1).clave(),
                R.Comp("N3-01", params=(("hueco_entre_bloques", 1),)).clave(), R.Comp("N3-01", nudos="cero").clave()}) == 5


def test_evaluar_es_reproducible_y_p_tiene_el_piso():
    q = ficha()
    f1 = R.evaluar(q, "QU9999", R.Comp("N3-01"), 100, ("ficha_QU10001",))[0]
    f2 = R.evaluar(q, "QU9999", R.Comp("N3-01"), 100, ("ficha_QU10001",))[0]
    assert f1 == f2 or all(f1[k] == f2[k] or (np.isnan(f1[k]) and np.isnan(f2[k])) for k in f1)
    assert f1["evaluable"] and f1["p"] >= 1 / 101
    # el que es la ficha misma, leída tal cual, gana a sus barajadas
    assert f1["p"] == pytest.approx(1 / 101)


def test_cuerdas_sin_nudos_como_cero_o_rango():
    q = quipu_de([10.0, np.nan, 30.0, np.nan, 50.0])
    masc = np.array([False, True, False, False, False])
    z = R.aplicar_nudos(q, masc, "cero")
    assert z.valor[1] == 0 and np.isnan(z.valor[3]) and z.vmax[1] == 0
    r = R.aplicar_nudos(q, masc, "rango")
    assert np.isnan(r.valor[1]) and r.vmax[1] <= 30 and r.vmin[1] == 0
    assert R.aplicar_nudos(q, masc, "vacio") is q
    with pytest.raises(ValueError):
        R.aplicar_nudos(q, masc, "otro")
