"""Pruebas de la tarea TX-02 (herramientas/tx02_genero.py): la receta que pasa una lista colonial a cadena, la plantilla con
forma de señuelo, el z del bootstrap, la cola binomial y la comparación modelo contra rivales."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "herramientas"))

import m1_seleccion as m1  # noqa: E402
import tx02_genero as tx  # noqa: E402
from quipu_lab.detectores.cadena import cadena_completa  # noqa: E402

D1 = RAIZ / "salidas" / "externos" / "d1_entradas.parquet"


def test_cortes_suma_reparte_en_cuatro_tramos_de_suma_parecida():
    # 8 entradas de 100: los cortes caen en 2, 4 y 6
    assert tx.cortes_suma([100] * 8) == [0, 2, 4, 6, 8]
    # una entrada enorme se queda sola en su tramo y cada tramo tiene al menos una entrada
    c = tx.cortes_suma([1000, 1, 1, 1, 1])
    assert c[0] == 0 and c[-1] == 5 and all(c[i + 1] > c[i] for i in range(4))
    assert c[1] == 1


def test_cortes_suma_empate_va_al_corte_mas_temprano():
    # con 4 entradas cada una es un tramo
    assert tx.cortes_suma([2, 2, 2, 2]) == [0, 1, 2, 3, 4]
    # [3, 2, 3, 4, 4]: 1/4 del total = 4; los acumulados 3 y 5 quedan a 1 → gana el corte más temprano (1)
    assert tx.cortes_suma([3, 2, 3, 4, 4]) == [0, 1, 3, 4, 5]


def test_objetivos_receta_dos_ultimas_aparte_y_cuatro_tramos():
    x = [400, 400, 150, 150, 200, 200, 300, 300, 500, 60]
    obj = tx.objetivos_receta(x, "suma")
    assert obj[4:] == (500, 60)
    assert sum(obj[:4]) == sum(x[:-2])
    assert tx.objetivos_receta(x, "igual_n")[:4] == (800, 300, 400, 600)


def test_objetivos_receta_no_usable_con_pocas_cantidades():
    with pytest.raises(ValueError, match="no usable"):
        tx.objetivos_receta([100, 200, 300, 400, 500])
    with pytest.raises(ValueError, match="no usable"):
        tx.objetivos_receta([100, 200, 0, 400, 500, 600])


def test_plantilla_desde_objetivos_tiene_la_forma_de_los_senuelos():
    p = tx.plantilla_desde_objetivos("prueba", (800, 700, 800, 580, 500, 500))
    assert cadena_completa(p) == [800, 700, 800, 580, {"aparte": 500}, {"aparte": 500}]
    assert p.cadenas == {"estado": [800, 700, {"aparte": 500}], "comunidad": [800, 580, {"aparte": 500}]}
    # con los objetivos del señuelo 0, la misma cadena que el señuelo del módulo
    s = tx.plantillas.senuelo(0)
    q = tx.plantilla_desde_objetivos("x", tx.objetivos_senuelo(0))
    assert cadena_completa(q) == cadena_completa(s) and q.cadenas == s.cadenas


@pytest.mark.skipif(not D1.exists(), reason="d1_entradas.parquet es un dato externo que no está en git")
def test_receta_de_m04_queda_cerca_de_la_ficha_y_todas_las_rivales_son_usables():
    x = tx.plantillas.rival("m_04").secuencia_valores()
    assert tx.objetivos_receta(x, "suma") == (800, 850, 820, 798, 500, 500)
    cat, filas = tx.catalogo()
    assert all(f["usable"] for f in filas)
    assert set(cat) >= {tx.nombre_plantilla(d, r) for d in tx.RIVALES for r in tx.RECETAS}


def test_z_bootstrap_con_la_identidad_repite_el_z_del_motor():
    rng = np.random.default_rng(0)
    nul = rng.normal(size=200)
    idx = np.tile(np.arange(200), (3, 1))
    z = tx.z_bootstrap(nul, 2.5, idx)
    esperado = m1.z_regla([m1.z_de_vector(nul, 2.5)], [True])[0]
    assert np.allclose(z, esperado)
    # nulo constante: real encima = +8, real igual = 0 (las reglas de la M1)
    assert np.all(tx.z_bootstrap(np.ones(200), 2.0, idx) == 8.0)
    assert np.all(tx.z_bootstrap(np.ones(200), 1.0, idx) == 0.0)


def test_cola_binomial():
    assert np.isclose(tx.cola_binomial(0, 5, 0.3), 1.0)
    assert np.isclose(tx.cola_binomial(5, 5, 0.5), 1 / 32)
    assert np.isclose(tx.cola_binomial(4, 5, 0.5), 6 / 32)


def test_comparar_percentil_margen_y_empates_en_contra():
    filas = []
    for u, zm, zr in (("a", 2.0, (1.0, 0.5)), ("b", 1.0, (1.0, 0.0)), ("c", 0.0, (1.0, 2.0))):
        filas.append({"unidad_id": u, "plantilla": "M", "z": zm})
        filas += [{"unidad_id": u, "plantilla": f"r{i}", "z": v} for i, v in enumerate(zr)]
    c = tx.comparar(pd.DataFrame(filas), "M", ["r0", "r1"], "z").set_index("unidad_id")
    assert c.at["a", "pct"] == 1.0 and c.at["a", "margen"] == 1.0 and c.at["a", "gana_a_todas"]
    assert np.isclose(c.at["b", "pct"], 2 / 3) and not c.at["b", "gana_a_todas"] and not c.at["b", "prefiere_r0"]
    assert np.isclose(c.at["c", "pct"], 1 / 3) and c.at["c", "d_r1"] == -2.0
    t = tx.tasas(c.reset_index(), ["r0", "r1"])
    assert np.isclose(t["pi_todas"], 1 / 3) and np.isclose(t["pi_r0"], 1 / 3) and np.isclose(t["pi_r1"], 2 / 3)
    f = tx.fila_candidato(c.reset_index(), "a", ["r0", "r1"])
    assert f["gana_a_todas"] and np.isclose(f["rango_margen_en_familia"], 2 / 3) and not f["destaca"]


def test_z_comb_bootstrap_promedia_las_entradas_y_deja_fuera_las_no_evaluables():
    rng = np.random.default_rng(1)
    nul_a, nul_b = rng.normal(size=200), rng.normal(size=200)
    idx = np.tile(np.arange(200), (2, 1))
    out = {("M", "N3-01"): (2.0, nul_a), ("M", "N0-02"): (1.0, nul_b), ("M", "N1-24"): None}
    z = tx.z_comb_bootstrap(out, "M", idx)
    za = m1.z_regla([m1.z_de_vector(nul_a, 2.0)], [True])[0]
    zb = m1.z_regla([m1.z_de_vector(nul_b, 1.0)], [True])[0]
    assert np.allclose(z, (za + zb) / 2)
    assert np.all(np.isnan(tx.z_comb_bootstrap({}, "M", idx)))


def test_cola_poisson_binomial_igual_a_la_binomial_con_p_iguales():
    for k in range(6):
        assert np.isclose(tx.cola_poisson_binomial(k, [0.3] * 5), tx.cola_binomial(k, 5, 0.3))
    assert np.isclose(tx.cola_poisson_binomial(2, [1.0, 1.0, 0.0]), 1.0)
    assert np.isclose(tx.cola_poisson_binomial(3, [1.0, 1.0, 0.0]), 0.0)


def test_tasa_vecinos_excluye_el_top10_y_toma_las_mas_cercanas():
    comp = pd.DataFrame({"unidad_id": ["c", "t", "v1", "v2", "lejos"], "z_modelo": [1.0, 1.0, 1.1, 0.8, 5.0],
                         "gana_a_todas": [True, True, True, False, True]})
    assert np.isclose(tx.tasa_vecinos(comp, "c", {"c", "t"}, k=2), 0.5)
    assert np.isclose(tx.tasa_vecinos(comp, "c", {"c", "t"}, k=3), 2 / 3)


def test_percentil_con_una_rival_vacia_cuenta_solo_las_presentes():
    filas = [{"unidad_id": "a", "plantilla": "M", "z": 1.0}, {"unidad_id": "a", "plantilla": "r0", "z": 0.0},
             {"unidad_id": "a", "plantilla": "r1", "z": np.nan}]
    c = tx.comparar(pd.DataFrame(filas), "M", ["r0", "r1"], "z").iloc[0]
    assert c["pct"] == 1.0 and c["n_rivales"] == 1 and not c["prefiere_r1"]


def test_copia_quipu_encuentra_su_propia_cadena():
    x = [400, 400, 150, 150, 200, 200, 120, 60, 400, 220, 300, 280, 500, 500]
    q = tx.copia_quipu(x)
    assert q.n == len(x) and not np.isnan(q.valor).any()
    pl = tx.plantilla_desde_objetivos("propia", tx.objetivos_receta(x, "suma"))
    det = tx.ejecutar._construir_detector(tx.cfgmod.cargar(tx.m1.CFG["N3-01"]).d)
    assert det.puntuar(q, pl, "directa").puntaje == pytest.approx(0.0)
