"""Tarea M1: herramientas para elegir el top 5 del Nivel 2 (sigue `especificaciones/preregistro.yaml`, sección m1_seleccion_top5).

Uso:  python -I herramientas/m1_seleccion.py [--sin-kcat | --solo-cb01]

`--solo-cb01` (repositorio público, que solo lleva el método final) es lo mismo que `--sin-kcat`: salta la variante
exploratoria con K-CAT (punto 3), cuyo código no va en esa copia. El criterio del top 5 no la usa, así que el top 5 y la
compuerta salen iguales. Las barajadas se reparten en `PROCESOS` procesos (4 si no se dice).

1. Especificidad bien medida: percentil del z de Huánuco entre los 51 z (Huánuco y los 50 señuelos), p_senuelos y margen
   z_H − max z_s, para CB-01 (media de los z) y para cada entrada. El z de Huánuco se recalcula sobre las MISMAS 200 barajadas
   de las corridas -senuelos (b = 0..199; se comprueba contra distribucion_nula y contra un señuelo). Sensibilidad: z de las
   corridas fijas (B = 2000).
2. Tabla de evidencia (30 primeras de CB-01 y las fichas con 6 de 6 bloques).
3. Variante exploratoria CB-01 + K-CAT ventanas (Cauchy de 4 p, Besag–Clifford): q, cambios en el top 10, especificidad.
4. Criterio del top 5 (compuerta q < 0,20; P = (S + E + K + G) / 4) y sus sensibilidades.

Escribe en salidas/m1/ (fuera de git: los resultados son privados).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "herramientas"))

import analizar_4 as an  # noqa: E402
import top10_4 as t4  # noqa: E402
from quipu_lab import config as cfgmod  # noqa: E402
from quipu_lab import datos, ejecutar, nulos as nulosmod, plantillas  # noqa: E402
from quipu_lab.combinar import P_MAX, TOPE_Z  # noqa: E402

SAL = an.SAL
DEST = SAL / "m1"
FICHA = "ficha_QU10001"
B_S = 200
SEMILLA = 20261128
ENTRADAS = ("N3-01", "N0-02", "N1-24")
KCAT = "TV-10"
CFG = {e: RAIZ / "configs" / f"E4-{e}-{an.ENTRADAS[e]}-corpus-fijas.yaml" for e in ENTRADAS}
CFG[KCAT] = RAIZ / "configs" / "E4-M1-kcat-ventanas-corpus-bc.yaml"
SENUELOS = {e: f"E4-{e}-{an.ENTRADAS[e]}-corpus-senuelos-completa" for e in ENTRADAS}
SENUELOS[KCAT] = "E4-M1-kcat-ventanas-corpus-senuelos-completa"
DIRECCION = {e: "mejor" for e in ENTRADAS} | {KCAT: "directa"}
COLOR = {"N1-23": "E4-N1-23-bordes-color-corpus-fijas-completa", "N3-04": "E4-N3-04-bordes-bloque-color-corpus-fijas-completa",
         "N1-24": "E4-N1-24-bordes-grupo-corpus-fijas-completa"}


# ---------------------------------------------------------------------------------------------------------
# Reglas del z (preregistro m1_seleccion_top5.especificidad_bien_medida.reglas_del_z)
# ---------------------------------------------------------------------------------------------------------

def z_regla(z, evaluable) -> np.ndarray:
    """±8; NaN de un nulo degenerado con el real igual o por debajo = 0; +inf = +8; no evaluable = NaN (fuera)."""
    z = np.asarray(z, dtype=float).copy()
    ev = np.asarray(evaluable, dtype=bool)
    z[ev & np.isnan(z)] = 0.0
    z = np.clip(z, -TOPE_Z, TOPE_Z)
    z[~ev] = np.nan
    return z


def z_de_vector(nul: np.ndarray, real: float) -> float:
    """Mismo z que el motor (ejecutar.procesar_unidad): (real − media) / desv(ddof = 1); desv 0 → inf o NaN."""
    media = float(np.mean(nul))
    desv = float(np.std(nul, ddof=1))
    if desv < ejecutar.DESV_MIN:
        desv = 0.0
    if desv > 0:
        return (real - media) / desv
    return float("inf") if real > media + 1e-9 else float("nan")


# ---------------------------------------------------------------------------------------------------------
# z pareado de Huánuco (200 barajadas comunes con los señuelos)
# ---------------------------------------------------------------------------------------------------------

_Q: dict = {}
_DET: dict = {}


def _iniciar():
    global _Q
    _Q = {q.unidad_id: q for q in datos.cargar_quipus("oficial")}


def _trabajo(args):
    unidad, clave, cfgs, B = args
    q = _Q[unidad]
    sem = nulosmod.semillas_barajadas(SEMILLA, clave, 0, B)
    pl = plantillas.obtener(FICHA)
    out = {}
    for idea, d in cfgs.items():
        det = _DET.get(idea)
        if det is None:
            det = ejecutar._construir_detector(d)
            _DET[idea] = det
        if not det.puntuar(q, pl, "directa").evaluable:
            out[idea] = None
            continue
        m = ejecutar._barajadas(det, q, pl, sem, d["nulo"]["nombre"])
        if DIRECCION[idea] == "mejor":
            reales = [det.puntuar(q, pl, s).puntaje for s in ("directa", "invertida")]
            reales = [r for r in reales if r is not None]
            real = max(reales) if reales else None
            nul = np.nanmax(m, axis=1)
        else:
            real = det.puntuar(q, pl, "directa").puntaje
            nul = m[:, 0]
        out[idea] = None if real is None else (float(real), nul.astype(float))
    return unidad, out


def barajadas_pareadas(unidades: list[str], ideas: tuple[str, ...], procesos: int = 4) -> dict:
    corpus = datos.cargar_quipus("oficial")
    multi = {c for c, n in ejecutar._contar_fichas(corpus).items() if n > 1}
    por_id = {q.unidad_id: q for q in corpus}
    cfgs = {}
    for e in ideas:
        c = cfgmod.cargar(CFG[e])
        assert c["semilla"] == SEMILLA
        cfgs[e] = c.d
    tareas = [(u, ejecutar.clave_semilla(por_id[u], multi), cfgs, B_S) for u in unidades]
    res = {}
    with ProcessPoolExecutor(max_workers=procesos, initializer=_iniciar) as ex:
        for u, out in ex.map(_trabajo, tareas, chunksize=4):
            res[u] = out
    return res


def verificar_pareadas(mats: dict) -> dict:
    """(a) Las 200 barajadas recalculadas = las b = 0..199 de distribucion_nula (20 primeras, ficha, entradas de CB-01)."""
    d = pd.read_parquet(SAL / "distribucion_nula" / "E4-CB-01-oficial-completa")
    d = d[(d["plantilla"] == FICHA) & (d["b"] < B_S)]
    n, malas = 0, []
    for (u, idea), g in d.groupby(["unidad_id", "idea_id"]):
        if u not in mats or idea not in mats[u] or mats[u][idea] is None:
            continue
        guard = g.sort_values("b")["puntaje"].to_numpy(float)
        mio = mats[u][idea][1]
        n += 1
        if not np.allclose(guard, mio, equal_nan=True, rtol=0, atol=1e-12):
            malas.append((u, idea))
    return {"comparadas": n, "distintas": len(malas), "ejemplos": malas[:3]}


def verificar_reales(mats: dict, ideas) -> dict:
    """(c) El puntaje real recalculado = el de la tabla puntajes del motor (fijas de CB-01; Besag–Clifford de K-CAT)."""
    out = {}
    for e in ideas:
        ide = (f"E4-{e}-{an.ENTRADAS[e]}-corpus-fijas-completa" if e in ENTRADAS else "E4-M1-kcat-ventanas-corpus-bc-completa")
        p = an.leer_puntajes_mejor(ide)
        p = p[(p["direccion"] == DIRECCION[e]) & (p["clase_unidad"] == "real") & (p["plantilla"] == FICHA)].set_index("unidad_id")
        n = ok = 0
        for u, o in mats.items():
            if o.get(e) is None or u not in p.index or pd.isna(p.at[u, "puntaje"]):
                continue
            n += 1
            ok += int(abs(o[e][0] - float(p.at[u, "puntaje"])) <= 1e-12)
        out[e] = {"comparadas": n, "iguales": ok}
    return out


def verificar_z2000(unidades: list[str]) -> dict:
    """(d) Prueba directa: con B = 2000 y el mismo camino, el z recalculado = el z de las corridas fijas del motor."""
    corpus = datos.cargar_quipus("oficial")
    multi = {c for c, n in ejecutar._contar_fichas(corpus).items() if n > 1}
    por_id = {q.unidad_id: q for q in corpus}
    pl = plantillas.obtener(FICHA)
    out = {}
    for e in ENTRADAS:
        d = cfgmod.cargar(CFG[e]).d
        det = ejecutar._construir_detector(d)
        tab = an.leer_nulos(f"E4-{e}-{an.ENTRADAS[e]}-corpus-fijas-completa")
        tab = tab[(tab["direccion"] == "mejor") & (tab["plantilla"] == FICHA)].set_index("unidad_id")
        n = ok = desv_pos = 0
        for u in unidades:
            q = por_id[u]
            if u not in tab.index or not tab.at[u, "b_hechas"] > 0:
                continue
            sem = nulosmod.semillas_barajadas(SEMILLA, ejecutar.clave_semilla(q, multi), 0, 2000)
            m = ejecutar._barajadas(det, q, pl, sem, d["nulo"]["nombre"])
            nul = np.nanmax(m, axis=1)
            real = max(r for r in (det.puntuar(q, pl, s).puntaje for s in ("directa", "invertida")) if r is not None)
            z, zt = z_de_vector(nul, real), tab.at[u, "z"]
            n += 1
            desv_pos += int(np.std(nul, ddof=1) > ejecutar.DESV_MIN)
            ok += int((pd.isna(zt) and np.isnan(z)) or (not pd.isna(zt) and np.isclose(z, float(zt), rtol=1e-9, atol=1e-9)))
        out[e] = {"comparadas": n, "iguales": ok, "con_desv_positiva": desv_pos}
    return out


def verificar_senuelo(ideas: tuple[str, ...], unidades: list[str]) -> dict:
    """(b) Con las mismas semillas y dos plantillas señuelo: media, desviación y b_mayor_igual = las de la tabla nulos de
    -senuelos. Se cuenta cuántas comparaciones tienen desviación > 0 (las de nulo constante no prueban las semillas)."""
    corpus = datos.cargar_quipus("oficial")
    multi = {c for c, n in ejecutar._contar_fichas(corpus).items() if n > 1}
    por_id = {q.unidad_id: q for q in corpus}
    out = {}
    for e in ideas:
        d = cfgmod.cargar(CFG[e]).d
        det = ejecutar._construir_detector(d)
        tab0 = an.leer_nulos(SENUELOS[e])
        n = ok = desv_pos = 0
        for nombre in ("senuelo_0", "senuelo_17"):
            pl = plantillas.obtener(nombre)
            tab = tab0[(tab0["direccion"] == DIRECCION[e]) & (tab0["plantilla"] == nombre)].set_index("unidad_id")
            for u in unidades:
                q = por_id[u]
                if u not in tab.index or not tab.at[u, "b_hechas"] > 0:
                    continue
                sem = nulosmod.semillas_barajadas(SEMILLA, ejecutar.clave_semilla(q, multi), 0, B_S)
                m = ejecutar._barajadas(det, q, pl, sem, d["nulo"]["nombre"])
                nul = np.nanmax(m, axis=1) if DIRECCION[e] == "mejor" else m[:, 0]
                if DIRECCION[e] == "mejor":
                    real = max([r for r in (det.puntuar(q, pl, s).puntaje for s in ("directa", "invertida")) if r is not None])
                else:
                    real = det.puntuar(q, pl, "directa").puntaje
                desv = float(np.std(nul, ddof=1))
                n += 1
                desv_pos += int(desv > ejecutar.DESV_MIN)
                ok += int(np.isclose(np.mean(nul), tab.at[u, "media_nula"], rtol=0, atol=1e-9)
                          and np.isclose(desv, tab.at[u, "desv_nula"], rtol=1e-9, atol=1e-12)
                          and int(np.sum(nul >= real - 1e-12)) == int(tab.at[u, "b_mayor_igual"]))
        out[e] = {"plantillas": ["senuelo_0", "senuelo_17"], "comparadas": n, "iguales": ok, "con_desv_positiva": desv_pos}
    return out


# ---------------------------------------------------------------------------------------------------------
# Especificidad
# ---------------------------------------------------------------------------------------------------------

def z_senuelos(ideas) -> pd.DataFrame:
    """Una fila por (unidad_id, plantilla señuelo) con el z de cada idea según las reglas."""
    res = None
    for e in ideas:
        n = an.leer_nulos(SENUELOS[e])
        n = n[(n["direccion"] == DIRECCION[e]) & (n["clase_unidad"] == "real")][["unidad_id", "plantilla", "z", "b_hechas"]].copy()
        n[f"z__{e}"] = z_regla(n["z"], n["b_hechas"] > 0)
        n = n[["unidad_id", "plantilla", f"z__{e}"]]
        res = n if res is None else res.merge(n, on=["unidad_id", "plantilla"], how="outer")
    return res


def percentil(zh: float, zs: np.ndarray) -> tuple[float, float, float, int]:
    zs = zs[~np.isnan(zs)]
    if np.isnan(zh) or len(zs) == 0:
        return np.nan, np.nan, np.nan, len(zs)
    menores = int(np.sum(zs < zh - 1e-12))
    ns = len(zs)
    pct = (1 + menores) / (1 + ns)
    p_s = (1 + int(np.sum(zs >= zh - 1e-12))) / (1 + ns)
    return pct, p_s, float(zh - zs.max()), ns


def especificidad(zh: pd.DataFrame, zs: pd.DataFrame, ideas, sufijo: str, comb_nombre: str) -> pd.DataFrame:
    """zh: unidad_id + z__<idea> de Huánuco (ya con reglas). Devuelve percentil, p_senuelos y margen por idea y combinación."""
    zs = zs.copy()
    zs["zc"] = zs[[f"z__{e}" for e in ideas]].mean(axis=1, skipna=True)
    zh = zh.set_index("unidad_id")
    zhc = zh[[f"z__{e}" for e in ideas]].mean(axis=1, skipna=True)
    filas = []
    for u, g in zs.groupby("unidad_id"):
        if u not in zh.index:
            continue
        f = {"unidad_id": u}
        for e in list(ideas) + [comb_nombre]:
            col_s = "zc" if e == comb_nombre else f"z__{e}"
            v = zhc.at[u] if e == comb_nombre else zh.at[u, f"z__{e}"]
            pct, p_s, mg, ns = percentil(float(v), g[col_s].to_numpy(float))
            f[f"z{sufijo}_{e}"] = float(v)
            f[f"pct{sufijo}_{e}"], f[f"psen{sufijo}_{e}"], f[f"margen{sufijo}_{e}"] = pct, p_s, mg
            if e == comb_nombre:
                f[f"n_sen_m1{sufijo}"] = ns
        filas.append(f)
    return pd.DataFrame(filas)


def z_huanuco_pareado(mats: dict, ideas) -> pd.DataFrame:
    filas = []
    for u, out in mats.items():
        f = {"unidad_id": u}
        for e in ideas:
            o = out.get(e)
            if o is None:
                f[f"z__{e}"] = np.nan
                f[f"ev__{e}"] = False
            else:
                f[f"z__{e}"] = z_de_vector(o[1], o[0])
                f[f"ev__{e}"] = True
        filas.append(f)
    d = pd.DataFrame(filas)
    for e in ideas:
        d[f"z__{e}"] = z_regla(d[f"z__{e}"], d[f"ev__{e}"])
    return d[["unidad_id"] + [f"z__{e}" for e in ideas]]


def z_fijas(id_exp: str, direccion: str = "mejor") -> pd.DataFrame:
    n = an.leer_nulos(id_exp)
    n = n[(n["direccion"] == direccion) & (n["clase_unidad"] == "real") & (n["plantilla"] == FICHA)]
    return pd.DataFrame({"unidad_id": n["unidad_id"].to_numpy(), "z": z_regla(n["z"], n["b_hechas"] > 0)})


# ---------------------------------------------------------------------------------------------------------
# Criterio del top 5
# ---------------------------------------------------------------------------------------------------------

def criterio(t: pd.DataFrame, col_E: str, col_G: str, componentes=("S", "E", "K", "G"), solo_ocupan: bool = True):
    """Devuelve (top 5, población ordenada por P). E o K vacíos valen 0; S usa el puesto por p_comb con empates al mínimo.
    `componentes` y `solo_ocupan` solo cambian en las sensibilidades declaradas después (quitar un componente; TD-06)."""
    t = t.copy()
    m = len(t)
    rk = t["p_comb"].rank(method="min")
    t["S"] = 1 - (rk - 1) / (m - 1)
    t["E"] = t[col_E].fillna(0.0)
    t["K"] = t["encontrados_N3-01"].fillna(0) / 6
    g = t[col_G].fillna(0.0).to_numpy(float)
    t["G"] = [(g <= x + 1e-12).mean() for x in g]
    t["P"] = (t[list(componentes)].sum(axis=1) / len(componentes)).round(12)
    pob = t[t["ocupa_puesto"]].copy() if solo_ocupan else t.copy()
    pob["pasa_compuerta"] = pob["q_bh"] < 0.20
    pob = pob.sort_values(["P", "p_comb"], ascending=[False, True], kind="mergesort")
    top = pob[pob["pasa_compuerta"]].head(5).copy()
    top["marca"] = ""
    if len(top) < 5:
        extra = pob[(~pob["pasa_compuerta"]) & (pob["q_bh"] < 0.50)].head(5 - len(top)).copy()
        extra["marca"] = "sin señal suficiente"
        top = pd.concat([top, extra])
    top["puesto_top5"] = np.arange(1, len(top) + 1)
    return top, pob


# ---------------------------------------------------------------------------------------------------------
# Principal
# ---------------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sin-kcat", action="store_true")
    ap.add_argument("--solo-cb01", action="store_true", help="igual que --sin-kcat (repositorio público)")
    a = ap.parse_args(argv)
    if a.solo_cb01 and not a.sin_kcat:
        a.sin_kcat = True
        print("AVISO (modo solo CB-01): se salta la variante exploratoria con K-CAT (no va en el repositorio público; "
              "el criterio del top 5 no la usa)", flush=True)
    if not a.sin_kcat and not (SAL / "agregado" / "nulos-E4-M1-kcat-ventanas-corpus-bc-completa.parquet").exists():
        raise SystemExit("falta la corrida de K-CAT (variante exploratoria): en el repositorio público, corre con --solo-cb01")
    necesarias = [x for x in list(SENUELOS.values()) + list(COLOR.values()) if not (a.sin_kcat and "M1-kcat" in x)]
    if not a.sin_kcat:
        necesarias.append("E4-M1-kcat-ventanas-corpus-bc-completa")
    faltan = [x for x in necesarias if not (SAL / "agregado" / f"nulos-{x}.parquet").exists()]
    if faltan:
        raise SystemExit(f"faltan tablas: {faltan}")
    t0 = time.time()
    DEST.mkdir(parents=True, exist_ok=True)
    res: dict = {}
    r = pd.read_parquet(SAL / "etapa4" / "oficial" / "completa" / "ranking_principal_td06.parquet")
    assert set(r["plantilla"]) == {FICHA} and set(r["combinacion"]) == {"CB-01"} and len(r) == 447
    unidades = sorted(r["unidad_id"])
    ideas = ENTRADAS + (() if a.sin_kcat else (KCAT,))

    # 1. z pareado y verificaciones
    print(f"barajadas pareadas (B = {B_S}) de {len(unidades)} fichas…", flush=True)
    mats = barajadas_pareadas(unidades, ideas, int(os.environ.get("PROCESOS", "4")))
    res["verificacion_distribucion_nula"] = verificar_pareadas(mats)
    res["verificacion_senuelo"] = verificar_senuelo(ideas, unidades[:60])
    res["verificacion_reales"] = verificar_reales(mats, ideas)
    res["verificacion_z2000"] = verificar_z2000(unidades[::45])
    print(res, flush=True)
    for clave in ("verificacion_reales", "verificacion_z2000"):
        for e, v in res[clave].items():
            if v["comparadas"] == 0 or v["iguales"] != v["comparadas"]:
                raise SystemExit(f"{clave} falla en {e}: {v}")
    if res["verificacion_distribucion_nula"]["distintas"] or res["verificacion_distribucion_nula"]["comparadas"] == 0:
        raise SystemExit("las 200 barajadas recalculadas no coinciden con distribucion_nula")
    for e, v in res["verificacion_senuelo"].items():
        if v["comparadas"] == 0 or v["iguales"] != v["comparadas"] or v["con_desv_positiva"] < 10:
            raise SystemExit(f"las semillas de los señuelos no coinciden ({e}: {v})")
    zh = z_huanuco_pareado(mats, ideas)
    zs = z_senuelos(ideas)
    esp = especificidad(zh, zs, ENTRADAS, "", "CB-01")
    # sensibilidad: z de las corridas fijas (B = 2000)
    zf = None
    for e in ENTRADAS:
        d = z_fijas(f"E4-{e}-{an.ENTRADAS[e]}-corpus-fijas-completa").rename(columns={"z": f"z__{e}"})
        zf = d if zf is None else zf.merge(d, on="unidad_id", how="outer")
    zf = zf[zf["unidad_id"].isin(unidades)]
    esp2000 = especificidad(zf, zs, ENTRADAS, "2000", "CB-01")
    t = r.merge(esp, on="unidad_id", how="left").merge(esp2000, on="unidad_id", how="left")

    # z de grupos y color (fijas, B = 2000)
    for idea, ide in COLOR.items():
        t = t.merge(z_fijas(ide).rename(columns={"z": f"zB_{idea}"}), on="unidad_id", how="left")
    t["g_grupos_o_color"] = t[["zB_N1-24", "zB_N1-23", "zB_N3-04"]].fillna(0.0).max(axis=1)
    t["g_grupos"] = t["zB_N1-24"].fillna(0.0)

    t["supera_senuelos"] = t["pct_CB-01"] == 1
    # sensibilidad declarada DESPUÉS de la revisión Opus: max(z, 0) a los dos lados («sin exceso» vale igual en todos)
    zh0 = zh.copy()
    zs0 = zs.copy()
    for e in ENTRADAS:
        zh0[f"z__{e}"] = zh0[f"z__{e}"].clip(lower=0)
        zs0[f"z__{e}"] = zs0[f"z__{e}"].clip(lower=0)
    esp0 = especificidad(zh0, zs0, ENTRADAS, "0", "CB-01")
    t = t.merge(esp0[["unidad_id", "pct0_CB-01", "margen0_CB-01"]], on="unidad_id", how="left")

    # 2. tabla de evidencia
    ev = t[(t["puesto"] <= 30) | (t["encontrados_N3-01"] == 6)].sort_values("puesto")
    cols = ["puesto", "unidad_id", "codigo_qu", "q_bh", "p_maxt", "p_comb",
            "supera_senuelos", "pct_CB-01", "psen_CB-01", "margen_CB-01", "pct2000_CB-01", "margen2000_CB-01", "pct0_CB-01",
            "pct_N3-01", "psen_N3-01", "margen_N3-01", "pct_N0-02", "psen_N0-02", "margen_N0-02",
            "pct_N1-24", "psen_N1-24", "margen_N1-24", "n_sen_m1",
            "encontrados_N3-01", "zB_N1-24", "zB_N1-23", "zB_N3-04", "n_cuerdas", "ocupa_puesto", "td06", "espec_comb"]
    ev[cols].to_csv(DEST / "evidencia.csv", index=False)
    t.to_parquet(DEST / "familia_m1.parquet", index=False)
    res["evidencia_filas"] = int(len(ev))
    res["familia"] = {
        "supera_senuelos_CB-01": int((t["pct_CB-01"] == 1).sum()),
        "esperadas_por_azar_si_las_51_son_intercambiables": round(len(t) / 51, 1),
        "n_senuelos_min": int(t["n_sen_m1"].min()), "fichas_con_menos_de_40_senuelos": int((t["n_sen_m1"] < 40).sum()),
        "supera_senuelos_CB-01_maxz0": int((t["pct0_CB-01"] == 1).sum()),
        "supera_senuelos_CB-01_maxz0_con_q<0,20": int(((t["pct0_CB-01"] == 1) & (t["q_bh"] < 0.20)).sum()),
        "supera_senuelos_CB-01_con_q<0,20": int(((t["pct_CB-01"] == 1) & (t["q_bh"] < 0.20)).sum()),
        "supera_senuelos_CB-01_2000": int((t["pct2000_CB-01"] == 1).sum()),
        "supera_senuelos_CB-01_2000_con_q<0,20": int(((t["pct2000_CB-01"] == 1) & (t["q_bh"] < 0.20)).sum()),
        **{f"supera_senuelos_{e}": int((t[f"pct_{e}"] == 1).sum()) for e in ENTRADAS},
        **{f"supera_senuelos_{e}_con_q<0,20": int(((t[f"pct_{e}"] == 1) & (t["q_bh"] < 0.20)).sum()) for e in ENTRADAS},
        "pct_CB-01_top10": t.nsmallest(10, "puesto")["pct_CB-01"].round(3).tolist(),
        "margen_CB-01_top10": t.nsmallest(10, "puesto")["margen_CB-01"].round(2).tolist(),
        "pct_CB-01_con_6_bloques_mediana": float(t.loc[t["encontrados_N3-01"] == 6, "pct_CB-01"].median()),
        "pct_CB-01_sin_bloques_mediana": float(t.loc[t["encontrados_N3-01"] == 0, "pct_CB-01"].median()),
        "spearman_pct_vs_pct2000": float(t[["pct_CB-01", "pct2000_CB-01"]].corr(method="spearman").iloc[0, 1]),
    }

    # 3. variante CB-01 + K-CAT ventanas
    if not a.sin_kcat:
        k = an.leer_nulos("E4-M1-kcat-ventanas-corpus-bc-completa")
        k = k[(k["direccion"] == "directa") & (k["clase_unidad"] == "real") & (k["plantilla"] == FICHA)]
        k = k[["unidad_id", "p_valor", "z", "b_hechas"]].copy()
        k.loc[k["b_hechas"] <= 0, ["p_valor", "z"]] = np.nan
        v = r.merge(k.rename(columns={"p_valor": f"p_valor__{KCAT}", "z": f"z__{KCAT}", "b_hechas": f"b_hechas__{KCAT}"}),
                    on="unidad_id", how="left")
        c4 = an.combinar(v, ENTRADAS + (KCAT,), P_MAX)
        c3 = an.combinar(v, ENTRADAS, P_MAX)
        assert np.allclose(c3["p_comb"].to_numpy(float), v["p_comb"].to_numpy(float), equal_nan=True), "CB-01 no se reproduce"
        v["p_comb4"], v["orden4"] = c4["p_comb"], c4["puntaje_orden"]
        v["q4"] = an.bh(v["p_comb4"].to_numpy())
        v = v.sort_values(["orden4", "unidad_id"], ascending=[False, True], kind="mergesort")
        v["puesto4"] = np.arange(1, len(v) + 1)
        corpus = datos.cargar_quipus("oficial")
        v = v.drop(columns=["ocupa_puesto", "td06"]).pipe(t4.colapsar_td06, t4.pares_td06(corpus))
        esp4 = especificidad(zh, zs, ideas, "4", "CB-01+K")
        v = v.merge(esp4[["unidad_id", "pct4_CB-01+K", "psen4_CB-01+K", "margen4_CB-01+K", "pct4_TV-10", "margen4_TV-10"]],
                    on="unidad_id", how="left")
        top_old = r[r["ocupa_puesto"]].nsmallest(10, "puesto")["unidad_id"].tolist()
        top_new = v[v["ocupa_puesto"]].head(10)["unidad_id"].tolist()
        v.to_parquet(DEST / "variante_kcat.parquet", index=False)
        v[v["ocupa_puesto"]].head(20)[["puesto4", "puesto", "unidad_id", "codigo_qu", "q4", "q_bh", f"p_valor__{KCAT}",
                                       f"z__{KCAT}", "pct4_CB-01+K", "margen4_CB-01+K", "encontrados_N3-01"]].to_csv(
            DEST / "variante_kcat_top20.csv", index=False)
        res["variante_kcat"] = {
            "kcat_evaluables_en_familia": int(v[f"p_valor__{KCAT}"].notna().sum()),
            "kcat_p<0,05": int((v[f"p_valor__{KCAT}"] < 0.05).sum()),
            "q4<0,05": int((v["q4"] < 0.05).sum()), "q4<0,20": int((v["q4"] < 0.20).sum()),
            "q3<0,05": int((v["q_bh"] < 0.05).sum()), "q3<0,20": int((v["q_bh"] < 0.20).sum()),
            "top10_salen": len(set(top_old) - set(top_new)), "top10_entran": len(set(top_new) - set(top_old)),
            "supera_senuelos_variante": int((v["pct4_CB-01+K"] == 1).sum()),
            "supera_senuelos_variante_con_q4<0,20": int(((v["pct4_CB-01+K"] == 1) & (v["q4"] < 0.20)).sum()),
            "supera_senuelos_variante_top10": int((v[v["ocupa_puesto"]].head(10)["pct4_CB-01+K"] == 1).sum()),
            "pct4_top10": v[v["ocupa_puesto"]].head(10)["pct4_CB-01+K"].round(3).tolist(),
        }

    # 4. criterio del top 5 (y sensibilidades)
    top, pob = criterio(t, "pct_CB-01", "g_grupos_o_color")
    top_s1, _ = criterio(t, "pct2000_CB-01", "g_grupos_o_color")
    top_s2, _ = criterio(t, "pct_CB-01", "g_grupos")
    # sensibilidades declaradas DESPUÉS de la revisión Opus (no cambian la lista principal)
    quitar = {f"sin_{c}": criterio(t, "pct_CB-01", "g_grupos_o_color", tuple(x for x in "SEKG" if x != c))[0] for c in "SEKG"}
    top_td, _ = criterio(t, "pct_CB-01", "g_grupos_o_color", solo_ocupan=False)
    top_cb01 = r[r["ocupa_puesto"]].nsmallest(5, "puesto")["unidad_id"]
    ccols = ["puesto_top5", "marca", "puesto", "unidad_id", "codigo_qu", "q_bh", "p_maxt", "S", "E", "K", "G", "P",
             "pct_CB-01", "margen_CB-01", "encontrados_N3-01", "zB_N1-24", "zB_N1-23", "zB_N3-04", "n_cuerdas", "td06"]
    top[ccols].to_csv(DEST / "top5_criterio.csv", index=False)
    pob[pob["pasa_compuerta"]][[c for c in ccols if c not in ("puesto_top5", "marca")]].to_csv(DEST / "compuerta.csv", index=False)
    res["criterio"] = {
        "pasan_compuerta": int(pob["pasa_compuerta"].sum()),
        "top5_puestos_etapa4": top["puesto"].tolist(),
        "top5_supera_senuelos": int((top["pct_CB-01"] == 1).sum()),
        "compuerta_supera_senuelos": int((pob[pob["pasa_compuerta"]]["pct_CB-01"] == 1).sum()),
        "top5_bloques": top["encontrados_N3-01"].tolist(),
        "sens_E2000_mismos": len(set(top["unidad_id"]) & set(top_s1["unidad_id"])),
        "sens_solo_grupos_mismos": len(set(top["unidad_id"]) & set(top_s2["unidad_id"])),
        **{f"sens_{k}_mismos": len(set(top["unidad_id"]) & set(v["unidad_id"])) for k, v in quitar.items()},
        "sens_td06_sin_colapsar_mismos": len(set(top["unidad_id"]) & set(top_td["unidad_id"])),
        "sens_td06_sin_colapsar_entra_un_gemelo": sorted(set(top_td["unidad_id"]) - set(r[r["ocupa_puesto"]]["unidad_id"])) != [],
        "comunes_con_top5_de_CB01": len(set(top["unidad_id"]) & set(top_cb01)),
        "top5_marcas": top["marca"].tolist(),
    }
    _escribir_md(top, pob, res)
    res["segundos"] = time.time() - t0
    (DEST / "resumen.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False, default=str))
    return 0


def _f(x, d=3):
    return "" if pd.isna(x) else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def _escribir_md(top: pd.DataFrame, pob: pd.DataFrame, res: dict) -> None:
    """Resumen legible y PRIVADO (lleva códigos de quipu): salidas/m1/top5.md."""
    lin = ["# Tarea M1: top 5 según el criterio preregistrado (PRIVADO, no va a git)", "",
           "Criterio: compuerta q < 0,20 (CB-01, ficha) y P = (S + E + K + G) / 4 (preregistro, m1_seleccion_top5).", "",
           "| # | puesto etapa 4 | ficha | q | p_maxT | S | E (percentil) | margen z | K (bloques) | G | P | z N1-24 | z N1-23 | z N3-04 | cuerdas | marca |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in top.iterrows():
        lin.append(f"| {r['puesto_top5']} | {r['puesto']} | {r['unidad_id']} | {_f(r['q_bh'])} | {_f(r['p_maxt'])} | {_f(r['S'])} | "
                   f"{_f(r['E'])} | {_f(r['margen_CB-01'], 2)} | {int(r['encontrados_N3-01'])}/6 | {_f(r['G'])} | {_f(r['P'])} | "
                   f"{_f(r['zB_N1-24'], 2)} | {_f(r['zB_N1-23'], 2)} | {_f(r['zB_N3-04'], 2)} | {r['n_cuerdas']} | {r['marca']} |")
    c = res["criterio"]
    lin += ["", f"Pasan la compuerta: {c['pasan_compuerta']}. Del top 5, superan a los señuelos: {c['top5_supera_senuelos']}; "
            f"de las que pasan la compuerta: {c['compuerta_supera_senuelos']}.", ""]
    if c["compuerta_supera_senuelos"] == 0:
        lin.append("**Ninguna ficha con señal supera a los señuelos.**")
    lin += ["", "Las que pasan la compuerta, por P:", "", "| puesto etapa 4 | ficha | q | S | E | K | G | P |", "|---|---|---|---|---|---|---|---|"]
    for _, r in pob[pob["pasa_compuerta"]].iterrows():
        lin.append(f"| {r['puesto']} | {r['unidad_id']} | {_f(r['q_bh'])} | {_f(r['S'])} | {_f(r['E'])} | {_f(r['K'])} | {_f(r['G'])} | {_f(r['P'])} |")
    if "variante_kcat" in res:
        lin += ["", "Variante exploratoria CB-01 + K-CAT ventanas: ver variante_kcat_top20.csv y resumen.json.",
                "", "```", json.dumps(res["variante_kcat"], indent=1, ensure_ascii=False), "```"]
    (DEST / "top5.md").write_text("\n".join(lin) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
