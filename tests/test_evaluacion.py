"""Pruebas de la evaluación de nivel A (`evaluacion.py`) con tablas hechas a mano, de respuesta conocida."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from quipu_lab import evaluacion, metricas


def _nulos(filas: list[dict]) -> pd.DataFrame:
    base = {"direccion": "mejor", "b_hechas": 1000, "p_valor": 0.5, "id_ensayo": 0}
    return pd.DataFrame([{**base, **f} for f in filas])


def _ensayos(plantados: list[dict]) -> pd.DataFrame:
    base = {"tipo": "homologo", "plantilla": "ficha_QU10001", "nivel_ruido": 0.2, "escala": 1.0, "variante": "",
            "bloques_verdad_json": "[]", "numero": 0}
    return pd.DataFrame([{**base, **p} for p in plantados])


def _fondo(z: list[float], plantilla="ficha_QU10001") -> list[dict]:
    return [{"unidad_id": f"F-H{i}", "clase_unidad": "fondo", "plantilla": plantilla, "z": v} for i, v in enumerate(z)]


def test_intervalo_binomial_de_la_fpr():
    lo, hi = evaluacion.intervalo_fpr(0.05, 445)          # lo dice el diseño: «entre 0,025 y 0,079»
    assert lo == pytest.approx(0.025, abs=0.003) and hi == pytest.approx(0.079, abs=0.003)


def test_puesto_del_plantado_con_respuesta_conocida():
    fondo = _fondo([float(i) for i in range(100)])        # z = 0, 1, …, 99
    nulos = _nulos(fondo + [
        {"unidad_id": "P-1-0", "clase_unidad": "plantado", "plantilla": "ficha_QU10001", "z": 99.5},   # nadie arriba
        {"unidad_id": "P-2-0", "clase_unidad": "plantado", "plantilla": "ficha_QU10001", "z": 94.5},   # 5 arriba
        {"unidad_id": "P-3-0", "clase_unidad": "plantado", "plantilla": "ficha_QU10001", "z": 94.5},   # igual, pero su anfitrión (z = 97) ya no está
        {"unidad_id": "P-4-0", "clase_unidad": "plantado", "plantilla": "ficha_QU10001", "z": np.nan},  # no evaluable
    ])
    ens = _ensayos([{"unidad_id": "P-1-0", "id_ensayo": 1, "anfitrion": "H0"},
                    {"unidad_id": "P-2-0", "id_ensayo": 2, "anfitrion": "H0"},
                    {"unidad_id": "P-3-0", "id_ensayo": 3, "anfitrion": "H97"},
                    {"unidad_id": "P-4-0", "id_ensayo": 4, "anfitrion": "H0"}])
    pl = evaluacion.puestos_plantados(nulos, ens).set_index("unidad_id")
    assert pl.loc["P-1-0", "puesto"] == 1
    assert pl.loc["P-2-0", "puesto"] == 6                 # 95, 96, 97, 98 y 99 están arriba: 5 + 1
    assert pl.loc["P-3-0", "puesto"] == 5                 # el anfitrión (97) no cuenta
    assert pl.loc["P-4-0", "puesto"] == evaluacion.NO_HALLADO
    r5 = metricas.recall_en_top(pl["puesto"].to_numpy(), 5)
    assert r5.valor == 0.5


def test_el_plantado_con_un_senuelo_no_entra_al_ranking():
    nulos = _nulos(_fondo([0.0, 1.0, 2.0]) + [
        {"unidad_id": "P-1-0", "clase_unidad": "plantado", "plantilla": "ficha_QU10001", "z": 5.0},
        {"unidad_id": "P-1-0", "clase_unidad": "plantado", "plantilla": "senuelo_0", "z": 9.0}])
    pl = evaluacion.puestos_plantados(nulos, _ensayos([{"unidad_id": "P-1-0", "id_ensayo": 1, "anfitrion": "H0"}]))
    assert len(pl) == 1 and pl.iloc[0]["plantilla_puntaje"] == "ficha_QU10001"


def test_p_en_5_y_ap_con_cinco_plantados():
    fondo = _fondo([float(i) for i in range(50)])
    zs = [100.0, 90.0, 80.0, 70.0, 60.0]                  # los cinco plantados quedan en los puestos 1 a 5
    filas = [{"unidad_id": f"P-{k}-0", "clase_unidad": "plantado", "plantilla": "ficha_QU10001", "z": z}
             for k, z in enumerate(zs, 1)]
    nulos = _nulos(fondo + filas)
    ens = _ensayos([{"unidad_id": f"P-{k}-0", "id_ensayo": k, "anfitrion": f"H{k}", "numero": k} for k in range(1, 6)])
    df = evaluacion.puestos_plantados(nulos, ens)
    p5, ap, n = evaluacion.grupos_de_cinco(df, nulos)
    assert (p5, ap, n) == (1.0, 1.0, 1)
    # si dos plantados quedan debajo de 20 fondos, P@5 baja a 3/5 y AP a (1 + 1 + 1 + 4/24 + 5/25 … ) / 5 no perfecto
    zs2 = [100.0, 90.0, 80.0, 20.5, 10.5]
    filas2 = [{"unidad_id": f"P-{k}-0", "clase_unidad": "plantado", "plantilla": "ficha_QU10001", "z": z}
              for k, z in enumerate(zs2, 1)]
    nulos2 = _nulos(fondo + filas2)
    df2 = evaluacion.puestos_plantados(nulos2, ens)
    p5, ap, _ = evaluacion.grupos_de_cinco(df2, nulos2)
    assert p5 == pytest.approx(3 / 5) and ap < 0.7


def test_bloques_acertados():
    verdad = json.dumps([{"bloque": "a", "desde": 10, "hasta": 14}, {"bloque": "b", "desde": 15, "hasta": 20}])
    ev = json.dumps([{"desde": 10, "hasta": 14, "encontrado": True}, {"desde": 30, "hasta": 35, "encontrado": True},
                     {"desde": 15, "hasta": 20, "encontrado": False}])
    assert evaluacion.bloques_acertados(ev, verdad) == (1, 2)      # el segundo no cuenta: no estaba «encontrado»
    assert evaluacion.bloques_acertados("[]", verdad) == (0, 2)


def _tablas_sinteticas(n_ctrl=800, r5=0.9, p_uniforme=True, semilla=1):
    rng = np.random.default_rng(semilla)
    fondo = _fondo(list(rng.normal(size=400)))
    ctrl = [{"unidad_id": f"B-0-{k}", "clase_unidad": "barajado", "plantilla": "ficha_QU10001",
             "p_valor": float(rng.uniform()) if p_uniforme else float(rng.uniform() ** 2), "z": float(rng.normal())}
            for k in range(n_ctrl)]
    pl, ens = [], []
    for k in range(1, 101):
        z = 50.0 if rng.uniform() < r5 else 0.0                    # acierta con probabilidad r5
        pl.append({"unidad_id": f"P-{k}-0", "clase_unidad": "plantado", "plantilla": "ficha_QU10001", "z": z})
        ens.append({"unidad_id": f"P-{k}-0", "id_ensayo": k, "anfitrion": f"H{k % 300}", "numero": k})
    return _nulos(fondo + ctrl + pl), _ensayos(ens)


def test_compuerta_principal_aprueba_y_reprueba():
    nulos, ens = _tablas_sinteticas(r5=0.95)
    base_nulos = nulos.copy()
    base_nulos["z"] = base_nulos["z"].where(base_nulos["clase_unidad"] != "plantado", 0.0)   # línea base que nunca acierta
    base = evaluacion.puestos_plantados(base_nulos, ens)
    filas, _ = evaluacion.calcular("X", pd.DataFrame(columns=["clase_unidad", "direccion", "evidencia_json", "unidad_id", "plantilla"]),
                                   nulos, ens, "principal", base)
    v, razon = evaluacion.veredicto(filas)
    assert v == "aprobada", razon
    gates = {f["metrica"] for f in filas if f.get("aprobado") is not None}
    assert {"R@5", "FPR@0.01", "FPR@0.05", "FPR@0.10", "KS_D", "delta_R@5_base"} <= gates
    # con R@5 bajo, reprueba por R@5
    nulos2, ens2 = _tablas_sinteticas(r5=0.5)
    filas2, _ = evaluacion.calcular("X", pd.DataFrame(columns=["clase_unidad", "direccion", "evidencia_json", "unidad_id", "plantilla"]),
                                    nulos2, ens2, "principal", None)
    v2, razon2 = evaluacion.veredicto(filas2)
    assert v2 == "no aprobada" and "R@5" in razon2
    # con valores p mal calibrados (demasiado chicos), reprueba por KS y FPR
    nulos3, ens3 = _tablas_sinteticas(r5=0.95, p_uniforme=False)
    filas3, _ = evaluacion.calcular("X", pd.DataFrame(columns=["clase_unidad", "direccion", "evidencia_json", "unidad_id", "plantilla"]),
                                    nulos3, ens3, "principal", base)
    malas = {f["metrica"] for f in filas3 if f.get("aprobado") is False}
    assert "KS_D" in malas and any(m.startswith("FPR") for m in malas)


def test_el_auxiliar_exige_auc():
    nulos, ens = _tablas_sinteticas(r5=0.95)
    filas, _ = evaluacion.calcular("X", pd.DataFrame(columns=["clase_unidad", "direccion", "evidencia_json", "unidad_id", "plantilla"]),
                                   nulos, ens, "auxiliar", None)
    auc = [f for f in filas if f["metrica"] == "AUC" and f["subconjunto"].startswith("compuerta")][0]
    assert auc["aprobado"] is True and auc["valor"] > 0.9


def test_especificidad_y_senuelos():
    nulos = _nulos(_fondo([float(i) for i in range(20)]) + [
        {"unidad_id": f"P-{k}-0", "clase_unidad": "plantado", "plantilla": "ficha_QU10001", "z": 30.0} for k in range(1, 21)]
        + [{"unidad_id": f"P-{k}-0", "clase_unidad": "plantado", "plantilla": f"senuelo_{j}", "z": 8.0 + j}
           for k in range(1, 21) for j in range(3)]
        + [{"unidad_id": f"S-{k}-0", "clase_unidad": "senuelo", "plantilla": "ficha_QU10001", "z": 1.0} for k in range(21, 31)])
    ens = _ensayos([{"unidad_id": f"P-{k}-0", "id_ensayo": k, "anfitrion": f"H{k}", "numero": k} for k in range(1, 21)]
                   + [{"unidad_id": f"S-{k}-0", "id_ensayo": k, "anfitrion": f"H{k}", "plantilla": "senuelo_3", "numero": k}
                      for k in range(21, 31)])
    filas, _ = evaluacion.calcular("X", pd.DataFrame(columns=["clase_unidad", "direccion", "evidencia_json", "unidad_id", "plantilla"]),
                                   nulos, ens, "ninguna", None)
    esp = [f for f in filas if f["metrica"] == "especificidad"][0]
    assert esp["valor"] == 1.0 and esp["ic_bajo"] > 0.8
    razon = [f for f in filas if f["metrica"] == "especificidad_razon"][0]
    assert razon["valor"] == pytest.approx(30 / 10)
    sen = [f for f in filas if f["metrica"] == "R@5_senuelo"][0]
    assert sen["valor"] == 0.0 and sen["n"] == 10
    assert evaluacion.veredicto_senuelos(filas)[0] == "aprobada"
