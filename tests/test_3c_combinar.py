"""Pruebas de la etapa 3C: combinadores, partición sin anfitriones compartidos, puestos y la variante de 7 grupos."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "herramientas"))

from quipu_lab import combinar as cb  # noqa: E402
from quipu_lab import plantillas  # noqa: E402


def test_cauchy_un_solo_p_devuelve_el_mismo():
    P = np.array([[0.01], [0.3], [0.9]])
    assert np.allclose(cb.cauchy_p(P, np.ones(1)), P[:, 0])


def test_cauchy_dos_p_iguales_devuelve_el_mismo():
    # T = tan((0,5 − p)π) para los dos, el promedio es el mismo T: p combinado = p
    P = np.array([[0.02, 0.02], [0.4, 0.4]])
    assert np.allclose(cb.cauchy_p(P, np.ones(2)), [0.02, 0.4])


def test_cauchy_vacio_no_aporta():
    P = np.array([[0.02, np.nan]])
    assert np.allclose(cb.cauchy_p(P, np.array([1.0, 3.0])), 0.02)


def test_cauchy_uniforme_bajo_independencia():
    rng = np.random.default_rng(0)
    P = rng.uniform(size=(20000, 3))
    p = cb.cauchy_p(P, np.ones(3))
    assert abs(np.mean(p <= 0.05) - 0.05) < 0.01


def test_suma_z_vacio_auxiliar_neutro_y_nucleo_vacio_no_evaluable():
    c = cb.Combinacion("suma_z", ("A", "B"), (2.0,))
    Z = np.array([[1.0, np.nan], [np.nan, 3.0], [1.0, 1.0]])
    s = cb.puntuar(c, Z, np.full_like(Z, 0.5))
    assert s[0] == 1.0 and np.isnan(s[1]) and s[2] == 3.0


def test_tope_de_z():
    c = cb.Combinacion("sola", ("A",))
    s = cb.puntuar(c, np.array([[np.inf], [-50.0]]), np.ones((2, 1)))
    assert list(s) == [cb.TOPE_Z, -cb.TOPE_Z]


def test_regla_y_baja_a_los_que_fallan():
    c = cb.Combinacion("regla_y", ("A", "B"), umbral=1.0)
    Z = np.array([[3.0, 0.5], [2.0, 1.5], [1.0, np.nan]])
    s = cb.puntuar(c, Z, np.ones_like(Z))
    assert s[1] > s[2] > s[0]


def test_rangos_contra_referencia():
    c = cb.Combinacion("rangos", ("A", "B"), (1.0,))
    ref = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    s = cb.puntuar(c, np.array([[2.5, np.nan]]), np.ones((1, 2)), Zref=ref)
    assert s[0] == pytest.approx(0.75 + 0.5)


def test_apilamiento_separa_lo_que_debe():
    rng = np.random.default_rng(1)
    pos = np.column_stack([rng.normal(3, 1, 300), rng.normal(1, 1, 300)])
    neg = np.column_stack([rng.normal(0, 1, 300), rng.normal(0, 1, 300)])
    c = cb.entrenar_apilamiento(("A", "B"), pos, neg)
    sp = cb.puntuar(c, pos, np.ones_like(pos))
    sn = cb.puntuar(c, neg, np.ones_like(neg))
    assert np.mean(sp) > np.mean(sn) and c.coef[1] > 0


def test_p_suma_z_con_covarianza():
    rng = np.random.default_rng(2)
    a = rng.normal(size=20000)
    Z = np.column_stack([a, 0.8 * a + 0.6 * rng.normal(size=20000)])   # z correlacionados (ρ = 0,8)
    c = cb.Combinacion("suma_z", ("A", "B"), (1.0,))
    p_ind = cb.p_combinado(c, Z, np.ones_like(Z))
    p_cov = cb.p_combinado(c, Z, np.ones_like(Z), cb.cov_nula_z(Z))
    assert np.mean(p_ind <= 0.05) > 0.07          # suponer independencia da falsas alarmas de más
    assert abs(np.mean(p_cov <= 0.05) - 0.05) < 0.01


def test_particion_sin_anfitriones_compartidos():
    import combinar_3c as c3
    ens = pd.DataFrame({"anfitrion": [f"Q{i}" for i in range(300)]})
    p = c3.particion(ens)
    assert not set(p["anfitriones_entrenamiento"]) & set(p["anfitriones_validacion"])
    assert len(p["anfitriones_entrenamiento"]) + len(p["anfitriones_validacion"]) == 300
    assert 0.6 < len(p["anfitriones_entrenamiento"]) / 300 < 0.8
    assert not set(p["controles_entrenamiento"]) & set(p["controles_validacion"])
    assert p == c3.particion(ens)                 # fija: misma semilla, misma partición


def test_puestos_quita_al_anfitrion_y_escala():
    import combinar_3c as c3
    c = cb.Combinacion("sola", ("A",))
    t = c3.PLANTILLAS[0]
    fondo = pd.DataFrame({"unidad_id": ["F-h1", "F-h2", "F-h3"], "plantilla": t, "z_A": [5.0, 1.0, 0.0], "p_A": 0.5})
    plant = pd.DataFrame({"id_ensayo": [1, 2], "plantilla": t, "tipo": "homologo", "nivel_ruido": 0.2,
                          "anfitrion": ["h1", "h2"], "z_A": [2.0, 2.0], "p_A": 0.5})
    pu = c3.puestos(c, plant, fondo, 1.0, quitar_anfitrion=True)
    assert list(pu["puesto"]) == [1, 2]           # el primero no cuenta a su anfitrión (z = 5)
    pu2 = c3.puestos(c, plant, fondo, 10.0, quitar_anfitrion=False)
    assert list(pu2["puesto"]) == [11, 11]


def test_grupos_web_7():
    assert [plantillas.grupo_web_7(n) for n in ("1", "2", "3", "6", "7", "12", "13", "21", "22", "24", "25", "26")] == \
        [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7]
    assert plantillas.grupo_web_7("3.1") == 2


def test_copia_web_7_cambia_solo_los_grupos():
    from quipu_lab import plantados
    pl = plantillas.obtener("ficha_QU10001")
    a = plantados._tramo_copia(pl)
    b = plantados._tramo_copia(pl, "web_7")
    assert [x["valor"] for x in a] == [x["valor"] for x in b]
    assert len({x["grupo_fisico"] for x in b}) == 7
    assert {x["grupo_fisico"] for x in a} == {1, 2, None}


def test_ensayos_fijos_no_cambian_de_huella():
    """La variante de 7 grupos entra en la huella solo si se pide: la carpeta de los ensayos fijos sigue igual."""
    from quipu_lab import config, plantados
    cfg = config.cargar(RAIZ / "configs" / "E2-N3-01-cadena-con-huecos-v1-calibracion.yaml")
    assert plantados.ruta_ensayos(cfg["plantados"]).name == "ensayos-592f8c7e7a"
    cfg7 = config.cargar(RAIZ / "configs" / "E3C-N3-01-cadena-con-huecos-v1-calibracion-web7grupos.yaml")
    assert plantados.ruta_ensayos(cfg7["plantados"]).name != "ensayos-592f8c7e7a"
