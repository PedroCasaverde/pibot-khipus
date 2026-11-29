"""VF-02 «formato local con largos libres»: validación con plantados y corrida en el corpus oficial.

POSTERIOR Y EXPLORATORIO. Reglas: `especificaciones/preregistro-formato-libre.yaml`, que tiene que estar en git sin cambios
(si no, el script se niega a correr). No cambia CB-01, el ranking oficial, el top 5 ni VF-01.

Uso:  python -I herramientas/vf02.py [--procesos 4] [--n-por-celda N] [--sin-cb01] [--solo-evaluar]
                                     [--sensibilidad seis_totales] [--permitir-sucio]

Qué hace:
  1. Plantados: familia «ficha» (como VF-01) y familia «libre» (la parte local con 1 a 6 cuerdas por categoría), a escala
     ×1, ×0,25, ×0,5, ×2 y al azar, con 0 % y 20 % de daño, en dos variantes (colores o grupos), en un anfitrión real barajado.
  2. Controles: cada ficha barajada con N1-01 y, aparte, con el orden de sus grupos barajado (N1-30a).
  3. p de VF-02 (tres nulos, Besag–Clifford) en plantados, controles y las 448 fichas.
  4. VF-01 y CB-01 tal como están, en los mismos plantados, para comparar.
  5. Validación y veredicto; después BH conjunto con VF-01 (896 pruebas), top 10, cruces y procedencia.

La sensibilidad `sin_orden` (p = máx(p_i, p_ii)) no necesita otra corrida: sale de las mismas columnas y va en el resumen.
Salidas en `salidas/vf02/` (fuera de git: llevan códigos); `resumen_sin_codigos.json` no lleva códigos.
"""
from __future__ import annotations

import argparse
import json
import math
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

import vf01  # noqa: E402  (plantar, control, trabajo_cb01, estadistico, puestos, wilson, procedencias, region)
from quipu_lab import config, datos, detectores, metricas, nulos, plantados, plantillas, rutas  # noqa: E402
from quipu_lab.aleatorio import SplitMix64  # noqa: E402
from quipu_lab.detectores import formato as F  # noqa: E402
from quipu_lab.detectores import formato_libre as L  # noqa: E402

PRE = "especificaciones/preregistro-formato-libre.yaml"
MIS_ARCHIVOS = [PRE, "quipu_lab/detectores/formato_libre.py", "quipu_lab/detectores/formato.py",
                "quipu_lab/detectores/__init__.py", "herramientas/vf02.py", "herramientas/vf01.py",
                "tests/test_formato_libre.py"]
SAL = RAIZ / "salidas"
DEST0 = SAL / "vf02"
SENSIBILIDADES = {"seis_totales": {"min_tramos_con_total": 6}}
COLOR_LOCAL = ("p:AB", "p:W")         # los dos colores alternados de la parte local de la ficha


def leer_preregistro() -> tuple[dict, str]:
    huella = config.verificar_preregistro(PRE)
    with open(RAIZ / PRE, encoding="utf-8") as f:
        return yaml.safe_load(f), huella


def mis_archivos_limpios() -> bool:
    import subprocess
    r = subprocess.run(["git", "status", "--porcelain", "--", *MIS_ARCHIVOS], cwd=RAIZ, capture_output=True, text=True)
    return r.returncode == 0 and not r.stdout.strip()


# ---------------------------------------------------------------------------------------------------------
# Plantados
# ---------------------------------------------------------------------------------------------------------

def plan_validacion(pre: dict, n_por_celda: int | None = None) -> list[dict]:
    v = pre["validacion"]["plantados"]
    n = int(n_por_celda or v["ensayos_por_celda"])
    plan = []
    for familia in v["familias"]:
        for variante in v["variantes"]:
            for escala in v["escalas"]:
                for dano in v["dano"]:
                    for e in range(n):
                        plan.append({"id": len(plan) + 1, "familia": familia, "variante": variante, "escala": escala,
                                     "dano": float(dano), "numero": e})
    return plan


def tramo_libre(rng: SplitMix64, esc: float, variante: str) -> tuple[list[dict], list[int]]:
    """La ficha con la parte local (cuerdas 7 a 21) reemplazada por una variante de largos libres. Devuelve el tramo y los
    largos de las 6 categorías."""
    pl = plantillas.obtener("ficha_QU10001")
    base = plantados._tramo_copia(pl)
    assert len(base) == 26
    antes, despues = [dict(c) for c in base[:6]], [dict(c) for c in base[21:]]
    for c in antes + despues:
        c["valor"] = float(max(1, round(c["valor"] * esc)))
    local, largos = [], []
    for k, R in enumerate(F.TOTALES_MODELO):
        Lk = 1 + rng.entero(6)
        largos.append(Lk)
        w = [0.25 + 0.75 * rng.uniforme() for _ in range(Lk)]
        sw = sum(w)
        for x in w:
            local.append({"valor": float(max(1, round(R * esc * x / sw))), "bloque": f"local-{k + 1}",
                          "token": COLOR_LOCAL[k % 2], "grupo_fisico": 2, "categoria": k})
    tramo = antes + local + despues
    if variante == "grupos":
        g = [1] * 6 + [2 + c["categoria"] for c in local] + [8, 8, 8, 9, 10]
        for c, gg in zip(tramo, g):
            c["grupo_fisico"] = gg
            c["token"] = "p:W"
    for i, c in enumerate(tramo):
        c["cuerda_ficha"] = i + 1
        c["es_local"] = 6 <= i < 6 + len(local)
    return tramo, largos


def plantar(corpus_ok: list, e: dict, semilla: int) -> dict:
    if e["familia"] == "ficha":
        r = vf01.plantar(corpus_ok, {**e, "id": e["id"]}, semilla)   # la misma ficha y las mismas piezas de VF-01
        q = r["quipu"]
        q.unidad_id = f"W-{e['id']}"
        return {**r, "largos_local": list(F.LARGOS_MODELO)}
    sem = rutas.semilla_para(semilla, "vf02", e["id"])
    rng = SplitMix64(sem)
    host = corpus_ok[rng.entero(len(corpus_ok))]
    host_b = nulos.obtener(nulos.NULO_BASE).generar(host, SplitMix64(rng.siguiente()))
    if e["escala"] == "azar":
        esc = math.exp(math.log(0.2) + rng.uniforme() * (math.log(5.0) - math.log(0.2)))
    else:
        esc = float(e["escala"])
    tramo, largos = tramo_libre(rng, esc, e["variante"])
    if len(tramo) > host.n:
        tramo = tramo[: host.n]
    s = rng.entero(host.n - len(tramo) + 1)
    tramo_d, danos = plantados.estropear(rng, tramo, e["dano"], s, host.n)
    if len(tramo_d) > host.n:
        tramo_d = tramo_d[: host.n]
    if s + len(tramo_d) > host.n:
        s = host.n - len(tramo_d)
    q = plantados._ensamblar(rng, host_b, s, tramo_d, plantados.Supuestos(), f"W-{e['id']}", grupos_ficha=True)
    pos = [s + i for i, c in enumerate(tramo_d) if c.get("es_local")]
    return {"quipu": q, "anfitrion": host.unidad_id, "escala_real": esc, "inicio": s, "largo": len(tramo_d),
            "local_desde": min(pos) if pos else -1, "local_hasta": max(pos) if pos else -1, "n_danos": len(danos),
            "largos_local": largos}


# ---------------------------------------------------------------------------------------------------------
# Trabajo por unidad (en procesos)
# ---------------------------------------------------------------------------------------------------------

_DET = {}


def _det(nombre: str, param: dict):
    k = (nombre, json.dumps(param, sort_keys=True))
    if k not in _DET:
        _DET[k] = detectores.obtener(nombre, param)
    return _DET[k]


def trabajo_vf02(args) -> dict:
    q, clase, semilla, h, B_max, param = args
    det = _det("formato_libre", param)
    t0 = time.perf_counter()
    fila = {"unidad_id": q.unidad_id, "clase": clase, "n": q.n, "evaluable": bool(det.evaluable(q))}
    p1, b1, _, T = L.p_besag_clifford(det, q, nulos.NULO_BASE, semilla, h, B_max)
    p2, b2, _, _ = L.p_besag_clifford(det, q, "barajar_largos_de_tramo", semilla, h, B_max)
    p3, b3, _, _ = L.p_besag_clifford(det, q, L.NULO_ORDEN, semilla, h, B_max)
    fila.update({"T": T, "p_i": p1, "b_i": b1, "p_ii": p2, "b_ii": b2, "p_iii": p3, "b_iii": b3,
                 "p": max(p1, p2, p3), "p_sin_orden": max(p1, p2)})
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
            fila["escala_estimada"] = r.detalle["escala_estimada"]
            fila["evidencia_json"] = json.dumps({"tramos": r.evidencia, "detalle": r.detalle}, ensure_ascii=False, default=float)
    fila["segundos"] = time.perf_counter() - t0
    return fila


def trabajo_vf01(args) -> dict:
    """VF-01 tal como está (sus parámetros preregistrados) en un plantado de VF-02."""
    q, semilla, h, B_max = args
    det = _det("formato_local", {})
    p1, _, _, T = F.p_besag_clifford(det, q, nulos.NULO_BASE, semilla, h, B_max)
    p2, _, _, _ = F.p_besag_clifford(det, q, "barajar_largos_de_tramo", semilla, h, B_max)
    return {"unidad_id": q.unidad_id, "T_vf01": T, "p_vf01": max(p1, p2)}


# ---------------------------------------------------------------------------------------------------------
# Principal
# ---------------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--procesos", type=int, default=4)
    ap.add_argument("--n-por-celda", type=int, default=None)
    ap.add_argument("--sin-cb01", action="store_true")
    ap.add_argument("--solo-evaluar", action="store_true")
    ap.add_argument("--sensibilidad", choices=sorted(SENSIBILIDADES), default=None)
    ap.add_argument("--permitir-sucio", action="store_true")
    a = ap.parse_args(argv)
    pre, huella = leer_preregistro()
    if not a.permitir_sucio and not mis_archivos_limpios():
        raise SystemExit(f"Hay cambios sin commit en {MIS_ARCHIVOS}: haz commit antes de correr (o --permitir-sucio)")
    param = dict(SENSIBILIDADES[a.sensibilidad]) if a.sensibilidad else {}
    dest = DEST0 / f"sens_{a.sensibilidad}" if a.sensibilidad else DEST0
    dest.mkdir(parents=True, exist_ok=True)
    mv = pd.read_parquet(SAL / "etapa5" / "multiverso_rankings.parquet")
    p0 = mv[mv["configuracion"] == "P0-principal"].copy()
    vf01_corpus = pd.read_parquet(SAL / "vf01" / "corpus_vf01.parquet")
    version = {"version_codigo": config.version_codigo(), "mis_archivos_limpios": mis_archivos_limpios(),
               "sha256_formato_libre_py": rutas.sha256_archivo(RAIZ / "quipu_lab/detectores/formato_libre.py"),
               "sensibilidad": a.sensibilidad, "parametros_detector": param}

    def escribir(res):
        res.update(version)
        with open(dest / "resumen_sin_codigos.json", "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1, default=float)
        print(json.dumps(res["validacion"]["veredicto"], ensure_ascii=False), flush=True)

    if a.solo_evaluar:
        cbp, v1p = DEST0 / "cb01_plantados.parquet", DEST0 / "vf01_plantados.parquet"
        escribir(evaluar(pre, huella, pd.read_parquet(dest / "vf02_unidades.parquet"),
                         pd.read_parquet(DEST0 / "plantados_meta.parquet"),
                         pd.read_parquet(cbp) if cbp.exists() else None, pd.read_parquet(v1p) if v1p.exists() else None,
                         p0, vf01_corpus, dest))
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
    sem_pl = int(pre["validacion"]["plantados"]["semilla_ensayos"])
    pls = [plantar(corpus_ok, e, sem_pl) for e in plan]
    ctrls = [vf01.control(q, semilla) for q in reales]
    ctrls_g = [vf01.control(q, semilla, L.NULO_ORDEN, "G-") for q in reales]
    print(f"plantados {len(pls)}, controles {len(ctrls)} + {len(ctrls_g)}, reales {len(reales)}  ({time.time() - t0:.0f} s)",
          flush=True)

    tareas = ([(p["quipu"], "plantado", semilla, h, B_max, param) for p in pls]
              + [(c, "control", semilla, h, B_max, param) for c in ctrls]
              + [(c, "control_grupos", semilla, h, B_max, param) for c in ctrls_g]
              + [(q, "real", semilla, h, B_max, param) for q in reales])
    with ProcessPoolExecutor(a.procesos) as ex:
        vf = pd.DataFrame(list(ex.map(trabajo_vf02, tareas, chunksize=4)))
    print(f"VF-02 listo ({time.time() - t0:.0f} s)", flush=True)
    vf.to_parquet(dest / "vf02_unidades.parquet")
    if a.sensibilidad:
        meta = pd.read_parquet(DEST0 / "plantados_meta.parquet")
    else:
        meta = pd.DataFrame([{**e, "unidad_id": f"W-{e['id']}", **{k: v for k, v in p.items() if k != "quipu"}}
                             for e, p in zip(plan, pls)])
        meta["escala"] = meta["escala"].astype(str)
        meta["largos_local"] = meta["largos_local"].apply(lambda x: "-".join(str(i) for i in x))
        meta.to_parquet(dest / "plantados_meta.parquet")

    cb, v1 = None, None
    cbp, v1p = DEST0 / "cb01_plantados.parquet", DEST0 / "vf01_plantados.parquet"
    if a.sensibilidad:
        cb = pd.read_parquet(cbp) if cbp.exists() else None
        v1 = pd.read_parquet(v1p) if v1p.exists() else None
    else:
        with ProcessPoolExecutor(a.procesos) as ex:
            v1 = pd.DataFrame(list(ex.map(trabajo_vf01, [(p["quipu"], semilla, h, B_max) for p in pls], chunksize=4)))
        v1.to_parquet(v1p)
        print(f"VF-01 en los plantados listo ({time.time() - t0:.0f} s)", flush=True)
        if not a.sin_cb01:
            with ProcessPoolExecutor(a.procesos) as ex:
                cb = pd.DataFrame(list(ex.map(vf01.trabajo_cb01, [(p["quipu"],) for p in pls], chunksize=2)))
            cb.to_parquet(cbp)
            print(f"CB-01 listo ({time.time() - t0:.0f} s)", flush=True)

    res = evaluar(pre, huella, vf, meta, cb, v1, p0, vf01_corpus, dest)
    res["segundos"] = round(time.time() - t0, 1)
    escribir(res)
    return 0


def _conteos(df: pd.DataFrame, col_p: str = "p") -> dict:
    return {"n": len(df), "evaluables": int(df["evaluable"].sum()), "con_segmento": int((df["T"] > F.SIN_SEGMENTO).sum()),
            "con_segmento_grupos": int((df.get("T_grupos", pd.Series(dtype=float)) > F.SIN_SEGMENTO).sum()),
            "con_segmento_colores": int((df.get("T_colores", pd.Series(dtype=float)) > F.SIN_SEGMENTO).sum()),
            "p_le_005": int((df[col_p] <= 0.05).sum()), "p_le_001": int((df[col_p] <= 0.01).sum()),
            "p_i_le_005": int((df["p_i"] <= 0.05).sum()), "p_ii_le_005": int((df["p_ii"] <= 0.05).sum()),
            "p_iii_le_005": int((df["p_iii"] <= 0.05).sum()),
            "p_sin_orden_le_005": int((df["p_sin_orden"] <= 0.05).sum())}


def evaluar(pre, huella, vf, meta, cb, v1, p0, vf01_corpus, dest: Path) -> dict:
    from revision_estadistica import estadistico_orden  # la misma función del ranking de CB-01 (no se modifica)
    real = vf[vf["clase"] == "real"].set_index("unidad_id")
    ctrl = vf[vf["clase"] == "control"]
    ctrl_g = vf[vf["clase"] == "control_grupos"]
    pl = vf[vf["clase"] == "plantado"].merge(meta, on="unidad_id")
    s_real = dict(zip(real.index, vf01.estadistico(real["p"], real["T"])))
    s_ctrl = {u[2:]: s for u, s in zip(ctrl["unidad_id"], vf01.estadistico(ctrl["p"], ctrl["T"]))}
    pl["s"] = vf01.estadistico(pl["p"], pl["T"])
    pl["puesto_reales"] = vf01.puestos(pl["s"].to_numpy(), pl["anfitrion"].to_numpy(), s_real)
    pl["puesto_barajados"] = vf01.puestos(pl["s"].to_numpy(), pl["anfitrion"].to_numpy(), s_ctrl)
    # sensibilidad sin el nulo del orden: el ranking de los reales con la misma regla
    s_real_so = dict(zip(real.index, vf01.estadistico(real["p_sin_orden"], real["T"])))
    pl["puesto_reales_sin_orden"] = vf01.puestos(vf01.estadistico(pl["p_sin_orden"], pl["T"]), pl["anfitrion"].to_numpy(),
                                                 s_real_so)

    def acierta(r):
        if pd.isna(r.get("desde")) or r["local_desde"] < 0:
            return False
        a, b = max(r["desde"], r["local_desde"]), min(r["hasta"], r["local_hasta"])
        return (b - a + 1) >= 0.5 * (r["hasta"] - r["desde"] + 1)
    pl["segmento_en_local"] = pl.apply(acierta, axis=1)
    if v1 is not None:
        s_v1_real = dict(zip(vf01_corpus.index, vf01.estadistico(vf01_corpus["p"], vf01_corpus["T"])))
        pl = pl.merge(v1, on="unidad_id", how="left")
        pl["puesto_vf01"] = vf01.puestos(vf01.estadistico(pl["p_vf01"], pl["T_vf01"]), pl["anfitrion"].to_numpy(), s_v1_real)
    if cb is not None:
        P = np.column_stack([cb[f"p_{i}"].to_numpy(float) for i, _, _ in vf01.CB01])
        Z = np.column_stack([cb[f"z_{i}"].to_numpy(float) for i, _, _ in vf01.CB01])
        cb = cb.copy()
        cb["s_cb01"] = estadistico_orden(P, Z, "corpus")
        cb_real = dict(zip(p0["unidad_id"], p0["puntaje"].astype(float)))
        pl = pl.merge(cb[["unidad_id", "s_cb01"]], on="unidad_id", how="left")
        pl["puesto_cb01"] = vf01.puestos(pl["s_cb01"].to_numpy(float), pl["anfitrion"].to_numpy(), cb_real)
    pl.to_parquet(dest / "plantados_resultado.parquet")

    celdas = []
    for (fam, var, esc, dano), g in pl.groupby(["familia", "variante", "escala", "dano"]):
        n = len(g)
        k5 = int((g["puesto_reales"] <= 5).sum())
        fila = {"familia": fam, "variante": var, "escala": esc, "dano": dano, "n": n, "R5_reales": k5 / n,
                "R5_reales_ic": vf01.wilson(k5, n), "R5_barajados": float((g["puesto_barajados"] <= 5).mean()),
                "R5_sin_orden": float((g["puesto_reales_sin_orden"] <= 5).mean()),
                "p_le_005": float((g["p"] <= 0.05).mean()), "segmento_en_local": float(g["segmento_en_local"].mean()),
                "T_mediana": float(g["T"].median())}
        if "puesto_vf01" in g:
            fila["R5_vf01_reales"] = float((g["puesto_vf01"] <= 5).mean())
        if "puesto_cb01" in g:
            fila["R5_cb01_reales"] = float((g["puesto_cb01"] <= 5).mean())
        celdas.append(fila)
    pd.DataFrame(celdas).to_csv(dest / "validacion_celdas.csv", index=False)

    def r5(mask, col="puesto_reales"):
        g = pl[mask]
        k = int((g[col] <= 5).sum())
        return {"n": len(g), "R5": k / max(len(g), 1), "ic95": vf01.wilson(k, len(g))}
    distinta = pl["escala"] != "1.0"
    agregados = {}
    for fam in ("libre", "ficha"):
        for dano in (0.0, 0.2):
            for nombre, msk in (("escalas_distintas_de_1", distinta), ("escala_1", ~distinta)):
                for var in (None, "colores", "grupos"):
                    mm = msk & np.isclose(pl["dano"], dano) & (pl["familia"] == fam)
                    if var:
                        mm &= pl["variante"] == var
                    clave = f"{fam}|dano_{dano}|{nombre}" + (f"|{var}" if var else "")
                    agregados[clave] = {"VF02_reales": r5(mm), "VF02_barajados": r5(mm, "puesto_barajados"),
                                        "VF02_sin_orden_reales": r5(mm, "puesto_reales_sin_orden"),
                                        **({"VF01_reales": r5(mm, "puesto_vf01")} if "puesto_vf01" in pl else {}),
                                        **({"CB01_reales": r5(mm, "puesto_cb01")} if "puesto_cb01" in pl else {})}

    def fpr(c):
        n = len(c)
        k = int((c["p"] <= 0.05).sum())
        return {"FPR_005": k / max(n, 1), "FPR_005_ic": vf01.wilson(k, n), "FPR_001": float((c["p"] <= 0.01).mean()),
                "FPR_005_sin_orden": float((c["p_sin_orden"] <= 0.05).mean()), **_conteos(c)}
    fpr_n101, fpr_n130 = fpr(ctrl), fpr(ctrl_g)
    mins = pre["validacion"]["minimo_para_presentar"]
    r5_clave = agregados["libre|dano_0.2|escalas_distintas_de_1"]["VF02_reales"]["R5"]
    pasa = bool(r5_clave >= float(mins["R5_reales_libre_dano20_escalas_distintas_de_1"])
                and fpr_n101["FPR_005"] <= float(mins["FPR_005_max"]) and fpr_n130["FPR_005"] <= float(mins["FPR_005_max"]))
    validacion = {"agregados": agregados, "controles_n101": fpr_n101, "controles_n130a": fpr_n130,
                  "veredicto": {"R5_reales_libre_dano20_escalas_distintas_de_1": r5_clave,
                                "por_variante": {v: agregados[f"libre|dano_0.2|escalas_distintas_de_1|{v}"]["VF02_reales"]["R5"]
                                                 for v in ("colores", "grupos")},
                                "VF01_mismos": agregados["libre|dano_0.2|escalas_distintas_de_1"].get("VF01_reales", {}).get("R5"),
                                "CB01_mismos": agregados["libre|dano_0.2|escalas_distintas_de_1"].get("CB01_reales", {}).get("R5"),
                                "FPR_005_n101": fpr_n101["FPR_005"], "FPR_005_n130a": fpr_n130["FPR_005"],
                                "pasa": pasa, "minimos": mins}}

    # ---- corpus ----
    real = real.copy()
    real["q_solo_vf02"] = metricas.benjamini_hochberg(real["p"].to_numpy(float))
    p_conj = np.concatenate([vf01_corpus.loc[real.index, "p"].to_numpy(float), real["p"].to_numpy(float)])
    q_conj = metricas.benjamini_hochberg(p_conj)
    real["q_conjunto"] = q_conj[len(real):]
    q_vf01_conj = q_conj[: len(real)]
    real["s"] = vf01.estadistico(real["p"], real["T"])
    real = real.sort_values("s", ascending=False, kind="mergesort")
    real["puesto_vf02"] = np.arange(1, len(real) + 1)
    top5 = pd.read_csv(SAL / "m1" / "top5_criterio.csv")["unidad_id"].tolist()
    top10_cb = p0.sort_values("puesto")["unidad_id"].head(10).tolist()
    top10_v1 = vf01_corpus.sort_values("puesto_vf01").index[:10].tolist()
    procs = vf01.procedencias([u.split("/")[0] for u in real.index])
    real["procedencia"] = [procs.get(u.split("/")[0]) for u in real.index]
    real["region"] = [vf01.region(x) for x in real["procedencia"]]
    real["en_top5_oficial"] = real.index.isin(top5)
    real["en_top10_cb01"] = real.index.isin(top10_cb)
    real["en_top10_vf01"] = real.index.isin(top10_v1)
    real["puesto_cb01"] = real.index.map(dict(zip(p0["unidad_id"], p0["puesto"])))
    real.to_parquet(dest / "corpus_vf02.parquet")
    cols = ["puesto_vf02", "T", "p_i", "p_ii", "p_iii", "p", "q_conjunto", "q_solo_vf02", "lectura", "sentido", "desde",
            "hasta", "D_prop", "escala_estimada", "n", "tramos_grupos", "tramos_colores", "procedencia", "region",
            "en_top5_oficial", "en_top10_cb01", "en_top10_vf01", "puesto_cb01"]
    top = real.head(10)[cols].copy()
    ev = pd.DataFrame([vf01.evidencia_resumida(x) for x in real.head(10)["evidencia_json"]], index=top.index)
    top.join(ev).to_csv(dest / "top10_vf02.csv")
    m = len(real)
    corpus_res = {
        **_conteos(real), "m": m,
        "q_conjunto_lt_005": int((real["q_conjunto"] < 0.05).sum()), "q_conjunto_lt_020": int((real["q_conjunto"] < 0.20).sum()),
        "q_solo_vf02_lt_005": int((real["q_solo_vf02"] < 0.05).sum()),
        "q_solo_vf02_lt_020": int((real["q_solo_vf02"] < 0.20).sum()),
        "vf01_q_conjunto_lt_020": int((q_vf01_conj < 0.20).sum()),
        "esperado_p_le_005_controles_n101": fpr_n101["p_le_005"], "esperado_p_le_005_controles_n130a": fpr_n130["p_le_005"],
        "top10_en_top5_oficial": int(real.head(10)["en_top5_oficial"].sum()),
        "top10_en_top10_cb01": int(real.head(10)["en_top10_cb01"].sum()),
        "top10_en_top10_vf01": int(real.head(10)["en_top10_vf01"].sum()),
        "top5_oficial_puestos_vf02": sorted(int(x) for x in real.loc[real.index.isin(top5), "puesto_vf02"]),
        "top5_oficial_con_segmento": int((real.loc[real.index.isin(top5), "T"] > F.SIN_SEGMENTO).sum()),
        "top5_oficial_p": sorted(round(float(x), 4) for x in real.loc[real.index.isin(top5), "p"]),
        "top10_regiones": real.head(10)["region"].value_counts().to_dict(),
        "corpus_regiones": real["region"].value_counts().to_dict(),
        "top10_lecturas": real.head(10)["lectura"].astype(str).value_counts().to_dict(),
        "top10_q_conjunto": [round(float(x), 4) for x in real.head(10)["q_conjunto"]],
        "top10_p": [round(float(x), 6) for x in real.head(10)["p"]],
        "top10_p_i": [round(float(x), 6) for x in real.head(10)["p_i"]],
        "top10_p_ii": [round(float(x), 6) for x in real.head(10)["p_ii"]],
        "top10_p_iii": [round(float(x), 6) for x in real.head(10)["p_iii"]],
        "top10_T": [round(float(x), 4) for x in real.head(10)["T"]],
        "top10_D_prop": [None if pd.isna(x) else round(float(x), 3) for x in real.head(10)["D_prop"]],
        "top10_largos": [vf01.evidencia_resumida(x).get("largos") for x in real.head(10)["evidencia_json"]],
    }
    return {"preregistro_sha256": huella, "validacion": validacion, "celdas": celdas, "corpus": corpus_res}


if __name__ == "__main__":
    raise SystemExit(main())
