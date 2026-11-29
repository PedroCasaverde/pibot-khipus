"""Etapa 4: combina las entradas de CB-01 (y N1-12) sobre el corpus real y calcula las métricas de nivel B.

Uso:  python herramientas/analizar_4.py [--corpus oficial|ampliado] [--tamano completa] [--sin-maxt]

Sigue el preregistro (`especificaciones/preregistro.yaml`, secciones `combinacion_principal` y `etapa_4`) al pie de la letra:

1. Lee las tablas `nulos` ya agregadas de las corridas `E4-<entrada>-corpus-{fijas,bc,senuelos}` (salidas/agregado/).
2. Familia: las fichas elegibles en que N3-01 es evaluable (con cada plantilla).
3. p combinado de Cauchy con los p conservadores de Besag–Clifford → valor q (BH) y bits = −log2 p.
4. p global (maxT) réplica por réplica: vuelve a calcular los puntajes de las 2000 barajadas comunes de cada entrada con
   `puntuar_barajadas` y las mismas semillas; **antes de usarlos comprueba** que media, desviación y b_mayor_igual
   coinciden con `nulos` (si no, se detiene). En la réplica b el p de cada entrada es (n_≥(b) + 1[real ≥ s_b]) / (B + 1).
5. Especificidad contra los 50 señuelos (z), nulo empírico de Efron, razón de verosimilitud contra la calibración de la O1.
6. Escribe todo en `salidas/etapa4/<corpus>/` (fuera de git; los resultados son privados) y `distribucion_nula` para los
   20 primeros (contrato de la demo §3.5).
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
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import stats

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from quipu_lab import config as cfgmod  # noqa: E402
from quipu_lab import datos, ejecutar, nulos as nulosmod, plantillas, rutas  # noqa: E402
from quipu_lab.combinar import DESEMPATE, P_MAX, P_MIN, TOPE_Z  # noqa: E402

# Acotado del p de cada entrada: el MISMO de la 3C (combinar.P_MAX = 1 − 1/1001) en todas las rutas (Besag–Clifford, fijas y
# réplicas). Con 1 − 1/20.001 un p = 1 de Besag–Clifford (10 excedencias seguidas) anulaba al núcleo (revisión Opus, punto 2).

SAL = rutas.SALIDAS
AGR = SAL / "agregado"
ENTRADAS = {"N3-01": "cadena-con-huecos", "N0-02": "cadena-ordenada", "N1-24": "bordes-grupo"}
COMBINACIONES = {"CB-01": ("N3-01", "N0-02", "N1-24"), "N1-12": ("N3-01", "N0-02")}
PLANTILLAS = ("ficha_QU10001", "papel_1549")
B_FIJAS = 2000
B_BC = 20000
TOL = 1e-12


# ---------------------------------------------------------------------------------------------------------
# Lectura
# ---------------------------------------------------------------------------------------------------------

def exp_id(idea: str, sufijo: str, tamano: str) -> str:
    return f"E4-{idea}-{ENTRADAS[idea]}-corpus-{sufijo}-{tamano}"


def leer_nulos(id_exp: str) -> pd.DataFrame:
    ruta = AGR / f"nulos-{id_exp}.parquet"
    if not ruta.exists():
        raise SystemExit(f"Falta {ruta}: corre primero herramientas/correr_4.py")
    d = pq.read_table(ruta).to_pandas()
    for c in d.columns:
        if isinstance(d[c].dtype, pd.CategoricalDtype):
            d[c] = d[c].astype(str)
    return d


def leer_puntajes_mejor(id_exp: str) -> pd.DataFrame:
    carpeta = SAL / "puntajes" / id_exp
    d = pd.concat([pq.read_table(a).to_pandas() for a in sorted(carpeta.glob("parte-*.parquet"))], ignore_index=True)
    for c in d.columns:
        if isinstance(d[c].dtype, pd.CategoricalDtype):
            d[c] = d[c].astype(str)
    return d


def tabla_entradas(sufijo: str, tamano: str, entradas=tuple(ENTRADAS)) -> pd.DataFrame:
    """Una fila por (unidad_id, plantilla) con p, z, p_aleatorio, b_hechas de cada entrada (dirección «mejor»)."""
    res = None
    for idea in entradas:
        n = leer_nulos(exp_id(idea, sufijo, tamano))
        n = n[(n["direccion"] == "mejor") & (n["clase_unidad"] == "real")]
        n = n[["unidad_id", "plantilla", "p_valor", "z", "p_aleatorio", "b_hechas", "b_mayor_igual", "media_nula",
               "desv_nula", "q_bh", "p_maxt"]].copy()
        n.loc[n["b_hechas"] <= 0, ["p_valor", "z", "p_aleatorio"]] = np.nan   # no evaluable: sin p
        n = n.rename(columns={c: f"{c}__{idea}" for c in n.columns if c not in ("unidad_id", "plantilla")})
        res = n if res is None else res.merge(n, on=["unidad_id", "plantilla"], how="outer")
    return res


# ---------------------------------------------------------------------------------------------------------
# Combinación (preregistro: Cauchy, pesos iguales, p acotado en [1e-15, 1 − 1/(B + 1)], vacíos sin aporte)
# ---------------------------------------------------------------------------------------------------------

def cauchy(P: np.ndarray, p_max: float) -> np.ndarray:
    P = np.asarray(P, dtype=float)
    ok = ~np.isnan(P)
    Pc = np.clip(np.where(ok, P, 0.5), P_MIN, p_max)
    t = np.where(ok, np.tan((0.5 - Pc) * np.pi), 0.0)
    k = ok.sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        T = t.sum(axis=-1) / k
        p = 0.5 - np.arctan(T) / np.pi
    p = np.where(k > 0, p, np.nan)
    return np.clip(p, P_MIN, 1.0)


def combinar(df: pd.DataFrame, entradas: tuple[str, ...], p_max: float, col_p: str = "p_valor") -> pd.DataFrame:
    P = np.column_stack([df[f"{col_p}__{e}"].to_numpy(float) for e in entradas])
    Z = np.column_stack([np.clip(df[f"z__{e}"].to_numpy(float), -TOPE_Z, TOPE_Z) for e in entradas])
    p = cauchy(P, p_max)
    nucleo_ok = ~np.isnan(P[:, 0])
    p[~nucleo_ok] = np.nan
    with np.errstate(invalid="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore", RuntimeWarning)
        zbar = np.nanmean(np.where(np.isnan(Z), np.nan, Z), axis=1)
    orden = -np.log10(p) + DESEMPATE * np.where(np.isnan(zbar), 0.0, zbar)
    return pd.DataFrame({"p_comb": p, "zbar": zbar, "puntaje_orden": orden}, index=df.index)


def bh(p: np.ndarray) -> np.ndarray:
    """BH solo sobre los p presentes (un NaN no se propaga; m = número de p presentes)."""
    from quipu_lab.metricas import benjamini_hochberg
    p = np.asarray(p, dtype=float)
    out = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    out[ok] = benjamini_hochberg(p[ok])
    return out


# ---------------------------------------------------------------------------------------------------------
# Matrices de barajadas (maxT réplica por réplica)
# ---------------------------------------------------------------------------------------------------------

_DET: dict = {}


def _trabajo(args):
    """Puntajes «mejor» de las B barajadas comunes de un quipu, para cada entrada y plantilla."""
    corpus_nombre, unidad, clave, cfgs, B = args
    q = _QUIPUS[unidad]
    sem = nulosmod.semillas_barajadas(20261128, clave, 0, B)
    out = {}
    for idea, d in cfgs.items():
        det = _DET.get(idea)
        if det is None:
            det = ejecutar._construir_detector(d)
            _DET[idea] = det
        for nombre in PLANTILLAS:
            pl = plantillas.obtener(nombre)
            m = ejecutar._barajadas(det, q, pl, sem, d["nulo"]["nombre"])
            out[(idea, nombre)] = np.nanmax(m, axis=1) if not np.all(np.isnan(m)) else np.full(B, np.nan)
    return unidad, out


_QUIPUS: dict = {}


def _iniciar(corpus_nombre: str):
    global _QUIPUS
    _QUIPUS = {q.unidad_id: q for q in datos.cargar_quipus(corpus_nombre)}


def matrices(corpus_nombre: str, unidades: list[str], tamano: str, procesos: int = 4) -> dict:
    corpus = datos.cargar_quipus(corpus_nombre)
    multificha = {c for c, n in ejecutar._contar_fichas(corpus).items() if n > 1}
    por_id = {q.unidad_id: q for q in corpus}
    cfgs = {}
    for idea in ENTRADAS:
        ruta = RAIZ / "configs" / f"E4-{idea}-{ENTRADAS[idea]}-corpus-{'fijas' if corpus_nombre == 'oficial' else 'ampliado'}.yaml"
        cfg = cfgmod.cargar(ruta)
        assert cfg["semilla"] == 20261128 and cfg["nulo"]["modo"] == "fijas"
        cfgs[idea] = cfg.d
    B = {"minima": 100, "mediana": 1000}.get(tamano, B_FIJAS)
    tareas = [(corpus_nombre, u, ejecutar.clave_semilla(por_id[u], multificha), cfgs, B) for u in unidades]
    res = {}
    with ProcessPoolExecutor(max_workers=procesos, initializer=_iniciar, initargs=(corpus_nombre,)) as ex:
        for u, out in ex.map(_trabajo, tareas, chunksize=4):
            res[u] = out
    return res


def verificar_matrices(mats: dict, df_fijas: pd.DataFrame) -> dict:
    """La prueba del contrato: media, desviación y b_mayor_igual de las barajadas recalculadas = las de `nulos`."""
    malos, n, con_nan = [], 0, 0
    for idea in ENTRADAS:
        for _, r in df_fijas.iterrows():
            if not (r[f"b_hechas__{idea}"] > 0) or r["unidad_id"] not in mats:
                continue
            s = mats[r["unidad_id"]][(idea, r["plantilla"])]
            real = r[f"real__{idea}"]
            n += 1
            if np.isnan(s).any():
                con_nan += 1
                malos.append((r["unidad_id"], idea, r["plantilla"], "barajadas con NaN", int(np.isnan(s).sum())))
                continue
            ge = int(np.sum(s >= real - TOL))
            media, desv = float(np.mean(s)), float(np.std(s, ddof=1))
            if (ge != int(r[f"b_mayor_igual__{idea}"]) or not np.isclose(media, r[f"media_nula__{idea}"], rtol=1e-9, atol=1e-9)
                    or not np.isclose(desv, r[f"desv_nula__{idea}"], rtol=1e-6, atol=1e-9)):
                malos.append((r["unidad_id"], idea, r["plantilla"], ge, int(r[f"b_mayor_igual__{idea}"])))
    return {"comprobadas": n, "distintas": len(malos), "con_nan": con_nan, "ejemplos": malos[:5]}


def p_replicas(s: np.ndarray, real: float) -> np.ndarray:
    """p de cada barajada b contra las demás más el real: (n_≥(b) + 1[real ≥ s_b]) / (B + 1)."""
    B = len(s)
    if np.all(np.isnan(s)) or np.isnan(real):
        return np.full(B, np.nan)
    orden = np.sort(s)
    n_ge = B - np.searchsorted(orden, s - TOL, side="left")      # incluye a la propia b
    return (n_ge + (real >= s - TOL)) / (B + 1)


def maxt_combinacion(df: pd.DataFrame, mats: dict, entradas: tuple[str, ...], plantilla: str):
    """Devuelve (M_b, p_maxT de cada fila de df, suma de los 5 mayores por réplica) para una combinación y una plantilla.

    El estadístico es el MISMO del ranking: −log10 p_comb + 1e-6 · media de los z presentes (z acotado a ±8). Sin el
    desempate por z, −log10 p_comb no pasa de log10(B + 1) y muchas réplicas llegan a ese techo: el p_maxT tendría un piso
    que podía quedar por encima de 0,05 (revisión Opus, punto 1). En la réplica b, z_b = (s_b − media nula) / desv nula de
    la corrida fija; el real usa su z de la misma corrida."""
    filas = df[df["plantilla"] == plantilla]
    reps = []
    for _, r in filas.iterrows():
        cols, zs = [], []
        for e in entradas:
            s = mats[r["unidad_id"]][(e, plantilla)]
            ok = r[f"b_hechas__{e}"] > 0
            real = r[f"real__{e}"] if ok else np.nan
            cols.append(p_replicas(s, real))
            desv = r[f"desv_nula__{e}"]
            if ok and np.isfinite(desv) and desv > 0:
                zs.append(np.clip((s - r[f"media_nula__{e}"]) / desv, -TOPE_Z, TOPE_Z))
            else:
                zs.append(np.full(len(s), np.nan))
        P = np.column_stack(cols)                    # B × k
        p = cauchy(P, P_MAX)
        p[np.isnan(P[:, 0])] = np.nan                # núcleo no evaluable en esa réplica: no compite
        Z = np.column_stack(zs)
        with np.errstate(invalid="ignore"):
            zbar = np.nanmean(Z, axis=1)
        reps.append(-np.log10(p) + DESEMPATE * np.where(np.isnan(zbar), 0.0, zbar))
    R = np.vstack(reps)                              # n × B
    M = np.nanmax(R, axis=0)
    # plan B (TC-04): suma de los 5 mayores estadísticos en cada réplica
    top5 = np.sort(np.where(np.isnan(R), -np.inf, R), axis=0)[-5:].sum(axis=0)
    obs = filas["orden_fijas"].to_numpy(float)
    Ms = np.sort(M)
    pm = (1 + (len(Ms) - np.searchsorted(Ms, obs - TOL, side="left"))) / (len(Ms) + 1)
    piso = (1 + np.sum(M >= np.log10(len(M) + 1) - 1e-9)) / (len(M) + 1)
    return M, pd.Series(pm, index=filas.index), top5, float(piso)


# ---------------------------------------------------------------------------------------------------------
# Métricas de nivel B
# ---------------------------------------------------------------------------------------------------------

def efron(z: np.ndarray) -> np.ndarray:
    ok = ~np.isnan(z)
    zz = z[ok]
    d0 = np.median(zz)
    s0 = (np.percentile(zz, 75) - np.percentile(zz, 25)) / 1.349
    kde = stats.gaussian_kde(zz, bw_method="silverman")
    out = np.full(len(z), np.nan)
    out[ok] = np.minimum(1.0, stats.norm.pdf(zz, d0, s0) / kde(zz))
    return out, d0, s0


def lr_calibracion(entradas: tuple[str, ...]):
    """f_plant y f_nulo de x = −log10 p_comb en los ensayos fijos de la O1 (calibración completa, B = 1000)."""
    cal = {"N3-01": "E2-N3-01-cadena-con-huecos-v1-calibracion-completa",
           "N0-02": "E2-N0-02-cadena-ordenada-v1-calibracion-completa",
           "N1-24": "E3-N1-24-bordes-grupo-v2-calibracion-completa"}
    from quipu_lab import plantados as plmod
    cfg = cfgmod.cargar(RAIZ / "configs" / "E2-N3-01-cadena-con-huecos-v1-calibracion.yaml")
    ens = plmod.tabla_ensayos(cfg["plantados"])
    tab = None
    for e in entradas:
        n = leer_nulos(cal[e])
        n = n[(n["direccion"] == "mejor") & (n["plantilla"] == "ficha_QU10001")]
        n = n[["id_ensayo", "unidad_id", "clase_unidad", "p_valor", "z", "b_hechas"]].copy()
        n.loc[n["b_hechas"] <= 0, ["p_valor", "z"]] = np.nan
        n = n.rename(columns={"p_valor": f"p_valor__{e}", "z": f"z__{e}", "b_hechas": f"b_hechas__{e}"})
        tab = n if tab is None else tab.merge(n, on=["id_ensayo", "unidad_id", "clase_unidad"], how="inner")
    c = combinar(tab, entradas, 1 - 1 / 1001)
    tab["x"] = -np.log10(c["p_comb"])
    e_h = ens[(ens["tipo"] == "homologo") & (np.isclose(ens["nivel_ruido"], 0.2)) & (ens["plantilla"] == "ficha_QU10001")]
    pos = tab[(tab["clase_unidad"] == "plantado") & tab["id_ensayo"].isin(e_h["id_ensayo"])]["x"].dropna().to_numpy()
    neg = tab[tab["clase_unidad"] == "barajado"]["x"].dropna().to_numpy()
    return pos, neg


def lr_de(x: np.ndarray, pos: np.ndarray, neg: np.ndarray, n_boot: int = 200, semilla: int = 4):
    xs = np.minimum(x, np.log10(1001))
    fp = stats.gaussian_kde(pos)
    fn = stats.gaussian_kde(neg)
    lr = fp(xs) / np.maximum(fn(xs), 1e-300)
    rng = np.random.default_rng(semilla)
    bs = []
    for _ in range(n_boot):
        bp = stats.gaussian_kde(rng.choice(pos, len(pos)))
        bn = stats.gaussian_kde(rng.choice(neg, len(neg)))
        bs.append(bp(xs) / np.maximum(bn(xs), 1e-300))
    bs = np.array(bs)
    fuera = x > pos.max()
    return lr, np.percentile(bs, 2.5, axis=0), np.percentile(bs, 97.5, axis=0), fuera


def escala_verbal(lr: float, fuera: bool) -> str:
    if fuera:
        return "> máximo medible"
    if not np.isfinite(lr):
        return ""
    if lr > 1000:
        return "fuerte"
    if lr > 100:
        return "moderadamente fuerte"
    if lr > 10:
        return "moderada"
    if lr > 1:
        return "débil"
    return "en contra o nula"


def especificidad(tamano: str, df: pd.DataFrame, entradas: tuple[str, ...], n_boot: int = 1000) -> pd.DataFrame:
    """z(ficha) / máx z(señuelos) por detector y para la media de z de la combinación, con IC bootstrap de los señuelos."""
    zs = None
    for e in entradas:
        n = leer_nulos(exp_id(e, "senuelos", tamano))
        n = n[(n["direccion"] == "mejor") & (n["clase_unidad"] == "real")][["unidad_id", "plantilla", "z", "b_hechas"]].copy()
        n.loc[n["b_hechas"] <= 0, "z"] = np.nan
        n["z"] = np.clip(n["z"], -TOPE_Z, TOPE_Z)
        n = n.rename(columns={"z": f"zs__{e}"}).drop(columns="b_hechas")
        zs = n if zs is None else zs.merge(n, on=["unidad_id", "plantilla"], how="outer")
    zs["zbar_s"] = zs[[f"zs__{e}" for e in entradas]].mean(axis=1, skipna=True)
    rng = np.random.default_rng(20261128)
    filas = []
    base = df[df["plantilla"] == "ficha_QU10001"].set_index("unidad_id")
    for u, g in zs.groupby("unidad_id"):
        if u not in base.index:
            continue
        fila = {"unidad_id": u}
        for col_s, z_h in [(f"zs__{e}", np.clip(base.at[u, f"zf__{e}"], -TOPE_Z, TOPE_Z)) for e in entradas] + \
                          [("zbar_s", base.at[u, "zbar_fijas"])]:  # z de las corridas fijas (B = 2000), no de Besag–Clifford
            v = g[col_s].dropna().to_numpy()
            nombre = col_s.replace("zs__", "").replace("zbar_s", "comb")
            if len(v) == 0 or not np.isfinite(z_h) or v.max() <= 0:
                fila[f"espec_{nombre}"] = np.nan
                continue
            fila[f"espec_{nombre}"] = z_h / v.max()
            if nombre == "comb":
                mx = np.array([rng.choice(v, len(v)).max() for _ in range(n_boot)])
                with np.errstate(divide="ignore"):
                    r = z_h / mx
                fila["espec_comb_ic_bajo"], fila["espec_comb_ic_alto"] = np.percentile(r, [2.5, 97.5])
                fila["n_senuelos"] = len(v)
        filas.append(fila)
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------------------------------------
# Principal
# ---------------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="oficial", choices=["oficial", "ampliado"])
    ap.add_argument("--tamano", default="completa")
    ap.add_argument("--sin-maxt", action="store_true")
    a = ap.parse_args(argv)
    t0 = time.time()
    dest = SAL / "etapa4" / a.corpus / a.tamano
    dest.mkdir(parents=True, exist_ok=True)
    corpus = datos.cargar_quipus(a.corpus)
    info = pd.DataFrame([{"unidad_id": q.unidad_id, "codigo_qu": q.codigo_qu, "codigo_kh": q.codigo_kh, "elegible": q.elegible,
                          "n_cuerdas": len(q.valor), "frac_con_valor": float(np.mean(~np.isnan(q.valor))) if len(q.valor) else 0.0}
                         for q in corpus])
    resumen = {"corpus": a.corpus, "tamano": a.tamano}

    sufijo_f = "fijas" if a.corpus == "oficial" else "ampliado"
    fij = tabla_entradas(sufijo_f, a.tamano)
    # puntaje real «mejor» de cada entrada (para la verificación y las réplicas)
    for e in ENTRADAS:
        p = leer_puntajes_mejor(exp_id(e, sufijo_f, a.tamano))
        p = p[(p["direccion"] == "mejor") & (p["clase_unidad"] == "real")][["unidad_id", "plantilla", "puntaje", "evidencia_json"]]
        fij = fij.merge(p.rename(columns={"puntaje": f"real__{e}", "evidencia_json": f"evid__{e}"}),
                        on=["unidad_id", "plantilla"], how="left")
    fij = fij.merge(info, on="unidad_id", how="left")
    fam_f = fij[fij["elegible"] & (fij["b_hechas__N3-01"] > 0)].copy()

    if a.corpus == "oficial":
        bc = tabla_entradas("bc", a.tamano)
        bc = bc.merge(info, on="unidad_id", how="left")
        fam = bc[bc["elegible"] & (bc["b_hechas__N3-01"] > 0)].copy()
        B_q = {"minima": 100, "mediana": 1000}.get(a.tamano, B_BC)
    else:
        fam = fam_f.copy()
        B_q = {"minima": 100, "mediana": 1000}.get(a.tamano, B_FIJAS)
    B_f = {"minima": 100, "mediana": 1000}.get(a.tamano, B_FIJAS)

    salidas = []
    mats = None
    if not a.sin_maxt:
        print(f"recalculando barajadas de {fam_f['unidad_id'].nunique()} fichas…", flush=True)
        mats = matrices(a.corpus, sorted(fam_f["unidad_id"].unique()), a.tamano,
                        int(os.environ.get("PROCESOS", "4")))   # cuántos procesos: no cambia el resultado
        resumen["verificacion_barajadas"] = verificar_matrices(mats, fam_f)
        print(resumen["verificacion_barajadas"], flush=True)
        if resumen["verificacion_barajadas"]["distintas"]:
            (dest / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
            raise SystemExit("Las barajadas recalculadas no coinciden con `nulos`: no se calcula el maxT")

    pos_neg = {}
    for comb, entradas in COMBINACIONES.items():
        for pl in PLANTILLAS:
            f = fam[fam["plantilla"] == pl].copy()
            c = combinar(f, entradas, P_MAX)
            f = f.join(c)
            f["q_bh"] = bh(f["p_comb"].to_numpy())
            f["bits"] = -np.log2(f["p_comb"])
            ff = fam_f[fam_f["plantilla"] == pl].copy()
            cf = combinar(ff, entradas, P_MAX)
            ff["p_comb_fijas"] = cf["p_comb"]
            ff["orden_fijas"] = cf["puntaje_orden"]
            ff["q_bh_fijas"] = bh(ff["p_comb_fijas"].to_numpy())
            if mats is not None:
                M, pm, top5, piso = maxt_combinacion(ff, mats, entradas, pl)
                resumen[f"piso_sin_desempate_{comb}_{pl}"] = piso
                ff["p_maxt"] = pm
                np.save(dest / f"maximos-{comb}-{pl}.npy", M)
                np.save(dest / f"replicas_top5-{comb}-{pl}.npy", top5)
            else:
                ff["p_maxt"] = np.nan
            ff["zbar_fijas"] = cf["zbar"]
            ff = ff.rename(columns={f"z__{e}": f"zf__{e}" for e in ENTRADAS})
            f = f.merge(ff[["unidad_id", "p_comb_fijas", "orden_fijas", "zbar_fijas", "q_bh_fijas", "p_maxt"] +
                           [f"zf__{e}" for e in ENTRADAS] + [f"real__{e}" for e in ENTRADAS] + [f"evid__{e}" for e in ENTRADAS]],
                        on="unidad_id", how="left")
            zc = stats.norm.isf(np.clip(f["p_comb"].to_numpy(float), 1e-15, 1 - 1e-12))
            f["lfdr_efron"], d0, s0 = efron(zc)
            resumen[f"efron_{comb}_{pl}"] = {"delta0": float(d0), "sigma0": float(s0)}
            if entradas not in pos_neg:
                pos_neg[entradas] = lr_calibracion(entradas)
            pos, neg = pos_neg[entradas]
            lr, lo, hi, fuera = lr_de(-np.log10(f["p_comb"].to_numpy(float)), pos, neg)
            f["LR"], f["LR_ic_bajo"], f["LR_ic_alto"], f["LR_fuera"] = lr, lo, hi, fuera
            f["LR_escala"] = [escala_verbal(v, o) for v, o in zip(lr, fuera)]
            f["combinacion"], f["m"] = comb, len(f)
            f = f.sort_values(["puntaje_orden", "unidad_id"], ascending=[False, True], kind="mergesort")
            f["puesto"] = np.arange(1, len(f) + 1)
            salidas.append(f)
            resumen[f"m_{comb}_{pl}"] = int(len(f))
    tab = pd.concat(salidas, ignore_index=True)
    if a.corpus == "oficial":
        esp = especificidad(a.tamano, tab[tab["combinacion"] == "CB-01"], COMBINACIONES["CB-01"])
        tab = tab.merge(esp, on="unidad_id", how="left")
    tab.to_parquet(dest / "ranking_combinaciones.parquet", index=False)
    if mats is not None:
        _distribucion_nula(tab, mats, a, dest)
    resumen["segundos"] = time.time() - t0
    (dest / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(resumen, indent=2, ensure_ascii=False, default=str))
    return 0


def _distribucion_nula(tab: pd.DataFrame, mats: dict, a, dest: Path) -> None:
    """Contrato de la demo §3.5: las barajadas («mejor») de los 20 primeros de CB-01 con la ficha, por entrada y plantilla."""
    top = tab[(tab["combinacion"] == "CB-01") & (tab["plantilla"] == "ficha_QU10001")].nsmallest(20, "puesto")["unidad_id"]
    filas = []
    for u in top:
        if u not in mats:          # solo pasa en la mínima (las fijas y Besag–Clifford toman otros 10 quipus)
            continue
        for (idea, pl), s in mats[u].items():
            id_exp = exp_id(idea, "fijas" if a.corpus == "oficial" else "ampliado", a.tamano)
            for b, v in enumerate(s):
                filas.append((id_exp, u, idea, pl, "mejor", b, float(v)))
    d = pd.DataFrame(filas, columns=["id_experimento", "unidad_id", "idea_id", "plantilla", "direccion", "b", "puntaje"])
    d["b"] = d["b"].astype("int32")
    carpeta = SAL / "distribucion_nula" / f"E4-CB-01-{a.corpus}-{a.tamano}"
    carpeta.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(d, preserve_index=False), carpeta / "parte-0.parquet", compression="zstd")


if __name__ == "__main__":
    sys.exit(main())
