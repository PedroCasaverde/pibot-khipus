"""VF-01 «variantes del formato local»: validación con plantados a otras escalas y corrida en el corpus oficial.

POSTERIOR Y EXPLORATORIO. Las reglas están en `especificaciones/preregistro-variantes-formato.yaml`, que tiene que estar en git
sin cambios (si no, el script se niega a correr). No cambia CB-01, el ranking oficial ni el top 5.

Uso:  python -I herramientas/vf01.py [--procesos 4] [--n-por-celda N] [--sin-cb01] [--solo-evaluar]
                                     [--sensibilidad sin_motivo|tolerancia_2] [--permitir-sucio]

Qué hace:
  1. Plantados: la ficha QU10001 completa, a escala ×1, ×0,25, ×0,5, ×2 y al azar, con 0 % y 20 % de daño, en dos variantes
     (colores de la ficha o 6 grupos con un solo color), dentro de un anfitrión real barajado.
  2. Controles: cada ficha del corpus barajada una vez con N1-01 (los preregistrados) y, aparte, con el orden de sus grupos
     barajado (N1-30a, que conserva cada grupo con sus valores; lo pidió la revisión independiente).
  3. p de VF-01 (dos nulos, Besag–Clifford) para plantados, controles y las 448 fichas reales.
  4. CB-01 tal como está en los mismos plantados (N3-01, N0-02, N1-24; B = 1000), para comparar.
  5. Métricas de validación y veredicto, y después BH, top 10, cruces y procedencia del corpus.

`--sensibilidad` corre lo mismo con otro parámetro del detector (declarado en `desviaciones` del preregistro, después de ver el
corpus) y escribe en `salidas/vf01/sens_<nombre>/`. Salidas en `salidas/vf01/` (fuera de git: llevan códigos de quipu);
`resumen_sin_codigos.json` no lleva códigos.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "herramientas"))

from quipu_lab import config, datos, detectores, metricas, nulos, plantados, plantillas, rutas  # noqa: E402
from quipu_lab.aleatorio import SplitMix64  # noqa: E402
from quipu_lab.detectores import formato as F  # noqa: E402

PRE = "especificaciones/preregistro-variantes-formato.yaml"
MIS_ARCHIVOS = [PRE, "quipu_lab/detectores/formato.py", "quipu_lab/detectores/__init__.py", "herramientas/vf01.py",
                "tests/test_formato.py"]
SAL = RAIZ / "salidas"
DEST0 = SAL / "vf01"
# Grupos de la variante «grupos»: 1–6 | 7–10 | 11–12 | 13 | 14–17 | 18 | 19–21 | 22–24 | 25 | 26 (26 cuerdas sin subsidiarias)
GRUPOS_6 = [1] * 6 + [2] * 4 + [3] * 2 + [4] + [5] * 4 + [6] + [7] * 3 + [8] * 3 + [9] + [10]
CB01 = (("N3-01", "cadena_con_huecos", {}), ("N0-02", "cadena_ordenada", {}), ("N1-24", "bordes_grupo", {"estadistico": "contraste"}))
SEMILLA_CB01 = 20261127
B_CB01 = 1000
DESV_MIN = 1e-9
SENSIBILIDADES = {"sin_motivo": {"usar_motivo": False}, "tolerancia_2": {"tolerancia_largo": 2}}
# Procedencia (texto de la tabla `quipus`) → departamento. Palabras enteras; lo que no está aquí queda como «otra».
LIMA = r"\b(lima|pachacamac|pachacmac|incahuasi|inkawasi|huaquerones|armatambo|huacho|puruchuco|chancay|chuquitanta|huando|maranga|huaura|la molina|cajamarquilla)\b"
ICA = r"\b(ica|nazca|nasca|pisco|ocucaje|callango|callengo|ullujalla|ullujaya|atarco|paracas|cacatilla|copara|tambo colorado)\b"


def leer_preregistro() -> tuple[dict, str]:
    huella = config.verificar_preregistro(PRE)
    with open(RAIZ / PRE, encoding="utf-8") as f:
        return yaml.safe_load(f), huella


def mis_archivos_limpios() -> bool:
    r = subprocess.run(["git", "status", "--porcelain", "--", *MIS_ARCHIVOS], cwd=RAIZ, capture_output=True, text=True)
    return r.returncode == 0 and not r.stdout.strip()


# ---------------------------------------------------------------------------------------------------------
# Plantados y controles
# ---------------------------------------------------------------------------------------------------------

def plan_validacion(pre: dict, n_por_celda: int | None = None) -> list[dict]:
    v = pre["validacion"]["plantados"]
    n = int(n_por_celda or v["ensayos_por_celda"])
    plan = []
    for variante in v["variantes"]:
        for escala in v["escalas"]:
            for dano in v["dano"]:
                for e in range(n):
                    plan.append({"id": len(plan) + 1, "variante": variante, "escala": escala, "dano": float(dano), "numero": e})
    return plan


def plantar(corpus_ok: list, e: dict, semilla: int) -> dict:
    """Un plantado: (quipu, verdad). Mismas piezas que plantados.py, con la ficha completa a otra escala."""
    sem = rutas.semilla_para(semilla, "vf01", e["id"])
    rng = SplitMix64(sem)
    host = corpus_ok[rng.entero(len(corpus_ok))]
    host_b = nulos.obtener(nulos.NULO_BASE).generar(host, SplitMix64(rng.siguiente()))
    pl = plantillas.obtener("ficha_QU10001")
    tramo = plantados._tramo_copia(pl)
    assert len(tramo) == 26
    if e["escala"] == "azar":
        esc = math.exp(math.log(0.2) + rng.uniforme() * (math.log(5.0) - math.log(0.2)))
    else:
        esc = float(e["escala"])
    for c in tramo:
        c["valor"] = float(max(1, round(c["valor"] * esc)))
    if e["variante"] == "grupos":
        for c, g in zip(tramo, GRUPOS_6):
            c["grupo_fisico"] = g
            c["token"] = "p:W"
    for i, c in enumerate(tramo):
        c["cuerda_ficha"] = i + 1
    s = rng.entero(host.n - len(tramo) + 1)
    tramo_d, danos = plantados.estropear(rng, tramo, e["dano"], s, host.n)
    if len(tramo_d) > host.n:
        tramo_d = tramo_d[: host.n]
    if s + len(tramo_d) > host.n:
        s = host.n - len(tramo_d)
    uid = f"V-{e['id']}"
    q = plantados._ensamblar(rng, host_b, s, tramo_d, plantados.Supuestos(), uid, grupos_ficha=True)
    pos = [s + i for i, c in enumerate(tramo_d) if 7 <= c.get("cuerda_ficha", 0) <= 21]
    return {"quipu": q, "anfitrion": host.unidad_id, "escala_real": esc, "inicio": s, "largo": len(tramo_d),
            "local_desde": min(pos) if pos else -1, "local_hasta": max(pos) if pos else -1, "n_danos": len(danos)}


def control(q, semilla: int, nulo: str = nulos.NULO_BASE, prefijo: str = "C-"):
    c = nulos.obtener(nulo).generar(q, SplitMix64(rutas.semilla_para(semilla, "control_vf01", nulo, q.unidad_id)
                                                  if nulo != nulos.NULO_BASE else
                                                  rutas.semilla_para(semilla, "control_vf01", q.unidad_id)))
    c.unidad_id = prefijo + q.unidad_id
    return c


# ---------------------------------------------------------------------------------------------------------
# Trabajo por unidad (en procesos)
# ---------------------------------------------------------------------------------------------------------

_DET = {}


def _det(param: dict):
    k = ("vf", json.dumps(param, sort_keys=True))
    if k not in _DET:
        _DET[k] = detectores.obtener("formato_local", param)
    return _DET[k]


def trabajo_vf(args) -> dict:
    q, clase, semilla, h, B_max, param = args
    det = _det(param)
    t0 = time.perf_counter()
    fila = {"unidad_id": q.unidad_id, "clase": clase, "n": q.n, "evaluable": bool(det.evaluable(q))}
    p1, b1, g1, T = F.p_besag_clifford(det, q, nulos.NULO_BASE, semilla, h, B_max)
    p2, b2, g2, _ = F.p_besag_clifford(det, q, "barajar_largos_de_tramo", semilla, h, B_max)
    fila.update({"T": T, "p_i": p1, "b_i": b1, "p_ii": p2, "b_ii": b2, "p": max(p1, p2)})
    if fila["evaluable"]:
        cg, cc, _ = det._tramos(q)
        fila["tramos_grupos"], fila["tramos_colores"] = len(cg) - 1, len(cc) - 1
        for lect in det.parametros["lecturas"]:
            fila[f"T_{lect}"] = max(det.segmento(q, lect, d)[0] for d in ("directa", "invertida"))
        rs = [det.puntuar(q, None, d) for d in ("directa", "invertida")]
        r = max(rs, key=lambda x: -np.inf if x.puntaje is None else x.puntaje)
        fila["lectura"] = r.detalle.get("lectura")
        fila["sentido"] = r.direccion
        if r.evidencia:
            fila["desde"] = min(e["desde"] for e in r.evidencia)
            fila["hasta"] = max(e["hasta"] for e in r.evidencia)
            fila["D_prop"] = r.detalle["D_prop"]
            fila["D_motivo"] = r.detalle["D_motivo"]
            fila["escala_estimada"] = r.detalle["escala_estimada"]
            fila["evidencia_json"] = json.dumps({"tramos": r.evidencia, "detalle": r.detalle}, ensure_ascii=False, default=float)
    fila["segundos"] = time.perf_counter() - t0
    return fila


def trabajo_cb01(args) -> dict:
    q, = args
    pl = plantillas.obtener("ficha_QU10001")
    fila = {"unidad_id": q.unidad_id}
    for idea, nombre, par in CB01:
        key = ("cb", idea)
        if key not in _DET:
            _DET[key] = detectores.obtener(nombre, par, tolerancia="intervalo")
        det = _DET[key]
        rd, ri = det.puntuar(q, pl, "directa"), det.puntuar(q, pl, "invertida")
        vals = [x.puntaje for x in (rd, ri) if x.puntaje is not None]
        if not rd.evaluable or not vals:
            fila[f"p_{idea}"], fila[f"z_{idea}"] = np.nan, np.nan
            continue
        t = max(vals)
        sem = nulos.semillas_barajadas(SEMILLA_CB01, q.unidad_id, 0, B_CB01)
        m = det.puntuar_barajadas(q, pl, sem)
        nd = np.nanmax(m, axis=1)
        nd = nd[~np.isnan(nd)]                    # como robustez.evaluar: las barajadas sin puntaje no cuentan
        if len(nd) == 0:
            fila[f"p_{idea}"], fila[f"z_{idea}"] = np.nan, np.nan
            continue
        ge = int(np.sum(nd >= t - 1e-12))
        media = float(np.mean(nd))
        desv = float(np.std(nd, ddof=1)) if len(nd) > 1 else 0.0
        if desv < DESV_MIN:
            desv = 0.0
        z = (t - media) / desv if desv > 0 else (np.inf if t > media + 1e-9 else np.nan)
        fila[f"p_{idea}"], fila[f"z_{idea}"] = (ge + 1) / (len(nd) + 1), z
    return fila


# ---------------------------------------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------------------------------------

def estadistico(p, T) -> np.ndarray:
    """Orden del ranking: −log10 p + 1e-6·T (T desempata los p iguales)."""
    T = np.where(np.isnan(np.asarray(T, dtype=float)), F.SIN_SEGMENTO, T)
    return -np.log10(np.asarray(p, dtype=float)) + 1e-6 * T


def puestos(s_plant: np.ndarray, anfitrion: np.ndarray, s_fondo: dict) -> np.ndarray:
    """1 + quipus del fondo con estadístico mayor, sin contar al anfitrión (la misma regla que
    revision_estadistica.puestos_contra; la prueba lo comprueba)."""
    s_plant = np.asarray(s_plant, dtype=float)
    vals = np.sort(np.array([v for v in s_fondo.values() if not np.isnan(v)], dtype=float))
    mayores = (len(vals) - np.searchsorted(vals, s_plant, side="right")).astype(float)
    hs = np.array([s_fondo.get(a, np.nan) for a in anfitrion], dtype=float)
    mayores -= (~np.isnan(hs)) & (hs > s_plant)
    out = 1 + mayores
    out[np.isnan(s_plant)] = 10 ** 6
    return out


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - m), min(1.0, c + m))


def procedencias(codigos: list[str]) -> dict:
    con = sqlite3.connect(f"file:{rutas.SQLITE.as_posix()}?mode=ro", uri=True)
    try:
        d = dict(con.execute("SELECT codigo_qu, procedencia FROM quipus").fetchall())
    finally:
        con.close()
    return {c: d.get(c) for c in codigos}


def region(proc) -> str:
    """Lima, Ica, otra o sin dato, según el texto de procedencia (palabras enteras: «Arica» no es Ica)."""
    if not isinstance(proc, str) or not proc.strip():
        return "sin dato"
    t = proc.lower()
    if re.search(LIMA, t):
        return "Lima"
    if re.search(ICA, t):
        return "Ica"
    return "otra"


def evidencia_resumida(ej) -> dict:
    """Largos, totales, proporciones, bordes de grupo y de color y colores del segmento, desde `evidencia_json`."""
    if not isinstance(ej, str):
        return {}
    e = json.loads(ej)
    tr, det = e["tramos"], e["detalle"]
    r = lambda x: None if x is None else round(float(x), 3)  # noqa: E731
    return {"largos": [t["largo"] for t in tr], "totales": [t["suma"] for t in tr],
            "proporciones": [r(t["proporcion"]) for t in tr], "proporciones_modelo": [r(t["proporcion_modelo"]) for t in tr],
            "colores_tramo": [t["color"] for t in tr],
            "cortes_con_borde_de_grupo": sum(b["grupo"] for b in det["bordes"]),
            "cortes_con_cambio_de_color": sum(b["color"] for b in det["bordes"]),
            "valores": [t["valores"] for t in tr]}


# ---------------------------------------------------------------------------------------------------------
# Principal
# ---------------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--procesos", type=int, default=4)
    ap.add_argument("--n-por-celda", type=int, default=None)
    ap.add_argument("--sin-cb01", action="store_true")
    ap.add_argument("--solo-evaluar", action="store_true", help="recalcula las métricas con las tablas ya guardadas")
    ap.add_argument("--sensibilidad", choices=sorted(SENSIBILIDADES), default=None)
    ap.add_argument("--permitir-sucio", action="store_true", help="correr aunque el código de VF-01 tenga cambios sin commit")
    a = ap.parse_args(argv)
    pre, huella = leer_preregistro()
    if not a.permitir_sucio and not mis_archivos_limpios():
        raise SystemExit(f"Hay cambios sin commit en {MIS_ARCHIVOS}: haz commit antes de correr (o --permitir-sucio)")
    param = dict(SENSIBILIDADES[a.sensibilidad]) if a.sensibilidad else {}
    dest = DEST0 / f"sens_{a.sensibilidad}" if a.sensibilidad else DEST0
    dest.mkdir(parents=True, exist_ok=True)
    mv = pd.read_parquet(SAL / "etapa5" / "multiverso_rankings.parquet")
    p0 = mv[mv["configuracion"] == "P0-principal"].copy()
    version = {"version_codigo": config.version_codigo(), "mis_archivos_limpios": mis_archivos_limpios(),
               "sha256_formato_py": rutas.sha256_archivo(RAIZ / "quipu_lab/detectores/formato.py"),
               "sensibilidad": a.sensibilidad, "parametros_detector": param}
    if a.solo_evaluar:
        cbp = dest / "cb01_plantados.parquet"
        res = evaluar(pre, huella, pd.read_parquet(dest / "vf01_unidades.parquet"), pd.read_parquet(dest / "plantados_meta.parquet"),
                      pd.read_parquet(cbp) if cbp.exists() else None, p0, dest)
        res.update(version)
        with open(dest / "resumen_sin_codigos.json", "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1, default=float)
        print(json.dumps(res["validacion"]["veredicto"], ensure_ascii=False), flush=True)
        return 0
    nu = pre["nulos"]
    semilla, h, B_max = int(nu["semilla"]), int(nu["h"]), int(nu["B_max"])
    t0 = time.time()

    corpus = datos.cargar_quipus("oficial")
    por_id = {q.unidad_id: q for q in corpus}
    reales = [por_id[u] for u in p0["unidad_id"]]
    assert len(reales) == 448
    corpus_ok = plantados.anfitriones_validos(corpus)
    plan = plan_validacion(pre, a.n_por_celda)
    pls = [plantar(corpus_ok, e, int(pre["validacion"]["plantados"]["semilla_ensayos"])) for e in plan]
    ctrls = [control(q, semilla) for q in reales]
    ctrls_g = [control(q, semilla, "barajar_orden_de_grupos", "G-") for q in reales]
    print(f"plantados {len(pls)}, controles {len(ctrls)} + {len(ctrls_g)}, reales {len(reales)}  ({time.time() - t0:.0f} s)",
          flush=True)

    tareas = ([(p["quipu"], "plantado", semilla, h, B_max, param) for p in pls]
              + [(c, "control", semilla, h, B_max, param) for c in ctrls]
              + [(c, "control_grupos", semilla, h, B_max, param) for c in ctrls_g]
              + [(q, "real", semilla, h, B_max, param) for q in reales])
    with ProcessPoolExecutor(a.procesos) as ex:
        filas = list(ex.map(trabajo_vf, tareas, chunksize=4))
    vf = pd.DataFrame(filas)
    print(f"VF-01 listo ({time.time() - t0:.0f} s)", flush=True)
    meta = pd.DataFrame([{**{k: v for k, v in e.items()}, "unidad_id": f"V-{e['id']}",
                          **{k: v for k, v in p.items() if k != "quipu"}} for e, p in zip(plan, pls)])
    meta["escala"] = meta["escala"].astype(str)
    vf.to_parquet(dest / "vf01_unidades.parquet")
    meta.to_parquet(dest / "plantados_meta.parquet")

    cb = None
    cbp = DEST0 / "cb01_plantados.parquet"
    if a.sensibilidad and cbp.exists():
        cb = pd.read_parquet(cbp)                 # CB-01 no depende de VF-01: los mismos plantados, la misma tabla
    elif not a.sin_cb01:
        with ProcessPoolExecutor(a.procesos) as ex:
            cb = pd.DataFrame(list(ex.map(trabajo_cb01, [(p["quipu"],) for p in pls], chunksize=2)))
        cb.to_parquet(dest / "cb01_plantados.parquet")
        print(f"CB-01 listo ({time.time() - t0:.0f} s)", flush=True)

    res = evaluar(pre, huella, vf, meta, cb, p0, dest)
    res.update(version)
    res["segundos"] = round(time.time() - t0, 1)
    with open(dest / "resumen_sin_codigos.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    print(json.dumps(res["validacion"]["veredicto"], ensure_ascii=False), flush=True)
    return 0


def _conteos(df: pd.DataFrame) -> dict:
    m = len(df)
    return {"n": m, "evaluables": int(df["evaluable"].sum()), "con_segmento": int((df["T"] > F.SIN_SEGMENTO).sum()),
            "con_segmento_grupos": int((df.get("T_grupos", pd.Series(dtype=float)) > F.SIN_SEGMENTO).sum()),
            "con_segmento_colores": int((df.get("T_colores", pd.Series(dtype=float)) > F.SIN_SEGMENTO).sum()),
            "p_le_005": int((df["p"] <= 0.05).sum()), "p_le_001": int((df["p"] <= 0.01).sum()),
            "p_i_le_005": int((df["p_i"] <= 0.05).sum()), "p_ii_le_005": int((df["p_ii"] <= 0.05).sum()),
            "con_6_grupos_o_mas": int((df.get("tramos_grupos", pd.Series(dtype=float)) >= 6).sum()),
            "con_6_rachas_o_mas": int((df.get("tramos_colores", pd.Series(dtype=float)) >= 6).sum())}


def evaluar(pre, huella, vf, meta, cb, p0, dest: Path) -> dict:
    from revision_estadistica import estadistico_orden  # la misma función del ranking de CB-01 (no se modifica)
    real = vf[vf["clase"] == "real"].set_index("unidad_id")
    ctrl = vf[vf["clase"] == "control"]
    ctrl_g = vf[vf["clase"] == "control_grupos"]
    pl = vf[vf["clase"] == "plantado"].merge(meta, on="unidad_id")
    s_real = dict(zip(real.index, estadistico(real["p"], real["T"])))
    s_ctrl = {u[2:]: s for u, s in zip(ctrl["unidad_id"], estadistico(ctrl["p"], ctrl["T"]))}   # clave = la ficha original
    pl["s"] = estadistico(pl["p"], pl["T"])
    pl["puesto_reales"] = puestos(pl["s"].to_numpy(), pl["anfitrion"].to_numpy(), s_real)
    pl["puesto_barajados"] = puestos(pl["s"].to_numpy(), pl["anfitrion"].to_numpy(), s_ctrl)

    def acierta(r):      # ¿el segmento hallado cae en la parte local plantada? (al menos la mitad de sus cuerdas)
        if pd.isna(r.get("desde")) or r["local_desde"] < 0:
            return False
        a, b = max(r["desde"], r["local_desde"]), min(r["hasta"], r["local_hasta"])
        return (b - a + 1) >= 0.5 * (r["hasta"] - r["desde"] + 1)
    pl["segmento_en_local"] = pl.apply(acierta, axis=1)
    if cb is not None:
        P = np.column_stack([cb[f"p_{i}"].to_numpy(float) for i, _, _ in CB01])
        Z = np.column_stack([cb[f"z_{i}"].to_numpy(float) for i, _, _ in CB01])
        cb = cb.copy()
        cb["s_cb01"] = estadistico_orden(P, Z, "corpus")
        cb_real = dict(zip(p0["unidad_id"], p0["puntaje"].astype(float)))
        pl = pl.merge(cb[["unidad_id", "s_cb01"]], on="unidad_id", how="left")
        pl["puesto_cb01"] = puestos(pl["s_cb01"].to_numpy(float), pl["anfitrion"].to_numpy(), cb_real)
    pl.to_parquet(dest / "plantados_resultado.parquet")

    celdas = []
    for (var, esc, dano), g in pl.groupby(["variante", "escala", "dano"]):
        n = len(g)
        k5 = int((g["puesto_reales"] <= 5).sum())
        fila = {"variante": var, "escala": esc, "dano": dano, "n": n, "R5_reales": k5 / n, "R5_reales_ic": wilson(k5, n),
                "R10_reales": float((g["puesto_reales"] <= 10).mean()), "R5_barajados": float((g["puesto_barajados"] <= 5).mean()),
                "p_le_005": float((g["p"] <= 0.05).mean()), "segmento_en_local": float(g["segmento_en_local"].mean()),
                "T_mediana": float(g["T"].median())}
        if "puesto_cb01" in g:
            fila["R5_cb01_reales"] = float((g["puesto_cb01"] <= 5).mean())
        celdas.append(fila)
    pd.DataFrame(celdas).to_csv(dest / "validacion_celdas.csv", index=False)

    def r5(mask, col="puesto_reales"):
        g = pl[mask]
        k = int((g[col] <= 5).sum())
        return {"n": len(g), "R5": k / max(len(g), 1), "ic95": wilson(k, len(g))}
    distinta = pl["escala"] != "1.0"
    agregados = {}
    for dano in (0.0, 0.2):
        for nombre, msk in (("escalas_distintas_de_1", distinta), ("escala_1", ~distinta)):
            mm = msk & np.isclose(pl["dano"], dano)
            agregados[f"dano_{dano}|{nombre}"] = {"VF01_reales": r5(mm), "VF01_barajados": r5(mm, "puesto_barajados"),
                                                  **({"CB01_reales": r5(mm, "puesto_cb01")} if "puesto_cb01" in pl else {})}
            for var in ("colores", "grupos"):
                mv_ = mm & (pl["variante"] == var)
                agregados[f"dano_{dano}|{nombre}|{var}"] = {"VF01_reales": r5(mv_),
                                                            **({"CB01_reales": r5(mv_, "puesto_cb01")} if "puesto_cb01" in pl else {})}

    def fpr(c):
        n = len(c)
        k = int((c["p"] <= 0.05).sum())
        return {"n": n, "FPR_005": k / max(n, 1), "FPR_005_ic": wilson(k, n), "FPR_001": float((c["p"] <= 0.01).mean()),
                "FPR_005_solo_i": float((c["p_i"] <= 0.05).mean()), "FPR_005_solo_ii": float((c["p_ii"] <= 0.05).mean()),
                **_conteos(c)}
    fpr_n101, fpr_n130 = fpr(ctrl), fpr(ctrl_g)
    mins = pre["validacion"]["minimo_para_presentar"]
    r5_clave = agregados["dano_0.2|escalas_distintas_de_1"]["VF01_reales"]["R5"]
    pasa = bool(r5_clave >= float(mins["R5_reales_dano20_escalas_distintas_de_1"]) and fpr_n101["FPR_005"] <= float(mins["FPR_005_max"]))
    validacion = {"agregados": agregados, "controles": fpr_n101, "controles_orden_de_grupos": fpr_n130,
                  "veredicto": {"R5_reales_dano20_escalas_distintas_de_1": r5_clave,
                                "por_variante": {v: agregados[f"dano_0.2|escalas_distintas_de_1|{v}"]["VF01_reales"]["R5"]
                                                 for v in ("colores", "grupos")},
                                "FPR_005": fpr_n101["FPR_005"], "pasa": pasa, "minimos": mins}}

    # ---- corpus ----
    real = real.copy()
    real["q"] = metricas.benjamini_hochberg(real["p"].to_numpy(float))
    real["s"] = estadistico(real["p"], real["T"])
    real = real.sort_values("s", ascending=False, kind="mergesort")
    real["puesto_vf01"] = np.arange(1, len(real) + 1)
    top5 = pd.read_csv(SAL / "m1" / "top5_criterio.csv")["unidad_id"].tolist()
    top10_cb = p0.sort_values("puesto")["unidad_id"].head(10).tolist()
    procs = procedencias([u.split("/")[0] for u in real.index])
    real["procedencia"] = [procs.get(u.split("/")[0]) for u in real.index]
    real["region"] = [region(x) for x in real["procedencia"]]
    real["en_top5_oficial"] = real.index.isin(top5)
    real["en_top10_cb01"] = real.index.isin(top10_cb)
    real["puesto_cb01"] = real.index.map(dict(zip(p0["unidad_id"], p0["puesto"])))
    real.to_parquet(dest / "corpus_vf01.parquet")
    cols = ["puesto_vf01", "T", "p_i", "p_ii", "p", "q", "lectura", "sentido", "desde", "hasta", "D_prop", "D_motivo",
            "escala_estimada", "n", "tramos_grupos", "tramos_colores", "procedencia", "region", "en_top5_oficial",
            "en_top10_cb01", "puesto_cb01"]
    top = real.head(10)[cols].copy()
    ev = pd.DataFrame([evidencia_resumida(x) for x in real.head(10)["evidencia_json"]], index=top.index)
    top = top.join(ev)
    top.to_csv(dest / "top10_vf01.csv")
    m = len(real)
    corpus_res = {
        **_conteos(real), "m": m,
        "q_lt_005": int((real["q"] < 0.05).sum()), "q_lt_020": int((real["q"] < 0.20).sum()),
        "esperado_p_le_005_nominal": 0.05 * m, "esperado_p_le_001_nominal": 0.01 * m,
        "esperado_p_le_005_controles_n101": fpr_n101["p_le_005"], "esperado_p_le_005_controles_n130a": fpr_n130["p_le_005"],
        "top10_en_top5_oficial": int(real.head(10)["en_top5_oficial"].sum()),
        "top10_en_top10_cb01": int(real.head(10)["en_top10_cb01"].sum()),
        "top5_oficial_puestos_vf01": sorted(int(x) for x in real.loc[real.index.isin(top5), "puesto_vf01"]),
        "top5_oficial_con_segmento": int((real.loc[real.index.isin(top5), "T"] > F.SIN_SEGMENTO).sum()),
        "top10_cb01_con_segmento": int((real.loc[real.index.isin(top10_cb), "T"] > F.SIN_SEGMENTO).sum()),
        "top10_regiones": real.head(10)["region"].value_counts().to_dict(),
        "con_segmento_regiones": real.loc[real["T"] > F.SIN_SEGMENTO, "region"].value_counts().to_dict(),
        "corpus_regiones": real["region"].value_counts().to_dict(),
        "top10_lecturas": real.head(10)["lectura"].astype(str).value_counts().to_dict(),
        "top10_q": [round(float(x), 4) for x in real.head(10)["q"]],
        "top10_p": [round(float(x), 6) for x in real.head(10)["p"]],
        "top10_p_i": [round(float(x), 6) for x in real.head(10)["p_i"]],
        "top10_p_ii": [round(float(x), 6) for x in real.head(10)["p_ii"]],
        "top10_T": [round(float(x), 4) for x in real.head(10)["T"]],
        "top10_D_prop": [None if pd.isna(x) else round(float(x), 3) for x in real.head(10)["D_prop"]],
    }
    return {"preregistro_sha256": huella, "validacion": validacion, "celdas": celdas, "corpus": corpus_res}


if __name__ == "__main__":
    raise SystemExit(main())
