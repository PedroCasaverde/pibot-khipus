"""Revisión estadística independiente (28-nov): reproduce con nuestro código las cifras del revisor y la comprobación que
pidió el autor del modelo. TODO ES POSTERIOR a ver los resultados y no cambia CB-01, el umbral, la regla ni el top 5.

Uso:  python -I herramientas/revision_estadistica.py [--sin-replicas] [--procesos 4]

Lee solo salidas que ya existen. Lo único que vuelve a correr el motor son las 2000 barajadas comunes de la etapa 4
(`analizar_4.matrices`, unos 2 a 4 minutos con 4 procesos) para el conteo sobre todo el corpus (e) y el p global con la
otra regla de nulos (b). Antes de usarlas comprueba que reproducen los máximos y las sumas de 5 guardados por la etapa 4.
Las guarda en `salidas/revision-estadistica/replicas_corpus.npz`; si ese archivo existe, no se vuelven a correr.

Qué calcula (cada punto escribe su tabla en `salidas/revision-estadistica/`, fuera de git porque lleva códigos):

(a) **R@5 contra el corpus real.** El puntaje de cada plantado de validación (homólogo; 0, 10, 20 y 30 % de daño; las dos
    plantillas) se ubica en el ranking de los quipus reales de la etapa 5 (`P0-principal` y `plantilla-papel_1549`, 1000
    barajadas, como los plantados), quitando a su anfitrión. Al lado, el mismo plantado contra el fondo barajado (`F-*`).
    Con las dos reglas de nulos. Comprobación: con el fondo barajado y la regla de la validación salen 0,627 y 0,722.
(b) **Regla de nulos constantes.** La validación (3C) dejó fuera una prueba con nulo constante (`combinar_3c.py`, línea
    103); la etapa 4 la contó con p = 1, acotado a 1 − 1/1001 (`analizar_4.py`, líneas 88 y 110–116). Aquí: la familia,
    los q y el top 5 del criterio con la regla de la validación (nulo constante = z vacío en la corrida de 2000).
(c) **Especificidad por lista.** Tabla de 447 quipus × 51 listas (la ficha y las 50 listas falsas) con el z medio de 200
    barajadas: en cuántos quipus gana cada lista, dónde queda la ficha entre las 51 y qué parte de la variación del
    puntaje es del quipu y qué parte de la lista.
(d) **Firmeza del top 5 con el propio criterio.** Pesos al azar (Dirichlet uniforme) sobre S, E, K y G; dominancia; rango de S
    entre los 10 del filtro.
(e) **Conteo sobre todo el corpus.** Quipus con p ≤ 0,01 (y ≤ 0,05) frente a 2000 corpus barajados; tasa de falsas alarmas
    del p combinado en esas réplicas.
(f) **El puesto 16** (fuera del filtro por poco): sus números.
(g) **Comprobación del autor del modelo** (Rojas, charla del 28-nov): en la cadena que encontró la cadena larga (N3-01),
    ¿hay un espacio entre grupos de cuerdas entre el tramo estatal (800 · 700) y el local (800 · 580)?, ¿en cuántos grupos
    cae el tramo local? Grupos físicos de las tablas limpias (`Quipu.frontera_grupo`). Descriptivo: no da puntos.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "herramientas"))

import analizar_4 as an  # noqa: E402  (BH, Cauchy, lectura de tablas y barajadas de la etapa 4; no se modifica)
import m1_seleccion as m1  # noqa: E402  (la misma función del criterio y las mismas reglas del z; no se modifica)
from quipu_lab.combinar import DESEMPATE, P_MAX, TOPE_Z  # noqa: E402

SAL = RAIZ / "salidas"
DEST = SAL / "revision-estadistica"
FICHA = "ficha_QU10001"
E3 = ("N3-01", "N0-02", "N1-24")
SEMILLA = 20261128
N_PESOS = 20000
REGLAS = ("corpus", "validacion")      # corpus: nulo constante = p de 1 (lo aplicado); validacion: sin dato (lo validado)
NIVELES = (0.0, 0.1, 0.2, 0.3)
CALIBRACION = {"N3-01": "E2-N3-01-cadena-con-huecos-v1-calibracion-completa",
               "N0-02": "E2-N0-02-cadena-ordenada-v1-calibracion-completa",
               "N1-24": "E3-N1-24-bordes-grupo-v2-calibracion-completa"}
REAL_ETAPA5 = {FICHA: "P0-principal", "papel_1549": "plantilla-papel_1549"}


# ---------------------------------------------------------------------------------------------------------
# Funciones puras (las prueba tests/test_revision_estadistica.py)
# ---------------------------------------------------------------------------------------------------------

def aplicar_regla(P: np.ndarray, Z: np.ndarray, regla: str) -> np.ndarray:
    """Devuelve la matriz de p que entra a Cauchy. `corpus`: tal cual (un nulo constante entra con su p de 1).
    `validacion`: una prueba sin z (nulo constante con el real igual) queda sin dato, como `combinar_3c.py:103`."""
    P = np.array(P, dtype=float, copy=True)
    if regla == "validacion":
        P[np.isnan(np.asarray(Z, dtype=float))] = np.nan
    elif regla != "corpus":
        raise ValueError(regla)
    return P


def p_combinado(P: np.ndarray, Z: np.ndarray, regla: str, p_max: float = P_MAX) -> np.ndarray:
    """Cauchy de pesos iguales sobre la última dimensión, con la regla de nulos pedida. Si la cadena larga (columna 0)
    queda sin dato, el quipu sale (NaN), como en la 3C y en la etapa 4."""
    P2 = aplicar_regla(P, Z, regla)
    p = an.cauchy(P2, p_max)
    p = np.where(np.isnan(P2[..., 0]), np.nan, p)
    return p


def estadistico_orden(P: np.ndarray, Z: np.ndarray, regla: str) -> np.ndarray:
    """El estadístico del ranking: −log10 p combinado + 10⁻⁶ · media de los z presentes, acotados a ±8."""
    p = p_combinado(P, Z, regla)
    Zc = np.clip(np.asarray(Z, dtype=float), -TOPE_Z, TOPE_Z)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        zb = np.nanmean(Zc, axis=-1)
    return -np.log10(p) + DESEMPATE * np.where(np.isnan(zb), 0.0, zb)


def puestos_contra(s_plant: np.ndarray, anfitrion: np.ndarray, s_fondo: dict) -> np.ndarray:
    """Puesto de cada plantado: 1 + número de quipus del fondo con estadístico mayor, sin contar a su anfitrión. Un plantado
    sin puntaje (cadena larga sin dato) queda en el puesto 10⁶ (no hallado), como `combinar_3c.puestos`."""
    s_plant = np.asarray(s_plant, dtype=float)
    vals = np.array([v for v in s_fondo.values() if not np.isnan(v)], dtype=float)
    orden = np.sort(vals)
    mayores = (len(orden) - np.searchsorted(orden, s_plant, side="right")).astype(float)
    h = np.array([s_fondo.get(a, np.nan) for a in anfitrion], dtype=float)
    mayores -= (~np.isnan(h)) & (h > s_plant)
    puesto = 1 + mayores
    puesto[np.isnan(s_plant)] = 10 ** 6
    return puesto


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Intervalo de Wilson al 95 % para k éxitos de n."""
    if n == 0:
        return float("nan"), float("nan")
    f = k / n
    den = 1 + z * z / n
    centro = (f + z * z / (2 * n)) / den
    medio = z * math.sqrt(f * (1 - f) / n + z * z / (4 * n * n)) / den
    return centro - medio, centro + medio


def victorias(A: np.ndarray) -> np.ndarray:
    """Por columna (lista): en cuántas filas (quipus) es el máximo ÚNICO. Un empate en el máximo no cuenta para nadie."""
    mx = A.max(axis=1)
    es_max = np.abs(A - mx[:, None]) < 1e-12
    unico = es_max.sum(axis=1) == 1
    return (es_max & unico[:, None]).sum(axis=0)


def percentil_medio(A: np.ndarray) -> np.ndarray:
    """Por columna: el percentil medio de la lista dentro de cada fila (rangos medios; (rango − 0,5) / K)."""
    from scipy import stats
    K = A.shape[1]
    rk = np.vstack([stats.rankdata(fila, method="average") for fila in A])
    return ((rk - 0.5) / K).mean(axis=0)


def descomponer(A: np.ndarray) -> dict:
    """Suma de cuadrados de A (quipus × listas) repartida en filas (quipu), columnas (lista) y el resto."""
    m = A.mean()
    tot = float(((A - m) ** 2).sum())
    fila = float(A.shape[1] * ((A.mean(axis=1) - m) ** 2).sum())
    col = float(A.shape[0] * ((A.mean(axis=0) - m) ** 2).sum())
    return {"quipu": fila / tot, "lista": col / tot, "resto": (tot - fila - col) / tot}


def lugar_entre(valores: np.ndarray, j: int) -> tuple[int, float]:
    """Lugar de la columna j entre todas (1 = la más alta; empates a favor de las otras) y
    p = (1 + otras con valor ≥ el de j) / número de columnas."""
    otras = np.delete(valores, j)
    ge = int(np.sum(otras >= valores[j] - 1e-12))
    return 1 + ge, (1 + ge) / len(valores)


def frecuencia_pesos(X: np.ndarray, n: int = N_PESOS, semilla: int = SEMILLA, k: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Pesos al azar uniformes en el símplex (Dirichlet(1, …, 1)) sobre las columnas de X (filas = quipus). Devuelve la
    fracción de ponderaciones en que cada fila queda entre las k primeras y la matriz k × n de índices de las k primeras."""
    W = np.random.default_rng(semilla).dirichlet(np.ones(X.shape[1]), n)
    P = X @ W.T
    top = np.argsort(-P, axis=0, kind="stable")[:k]
    frec = np.array([(top == i).any(axis=0).mean() for i in range(X.shape[0])])
    return frec, top


def dominados(X: np.ndarray) -> list[tuple[int, int]]:
    """Pares (i, j) en que la fila i domina a la j: igual o mayor en todas las columnas y mayor en alguna."""
    out = []
    for i in range(len(X)):
        for j in range(len(X)):
            if i != j and np.all(X[i] >= X[j] - 1e-12) and np.any(X[i] > X[j] + 1e-12):
                out.append((i, j))
    return out


def espacio_estatal_local(frontera_grupo: np.ndarray, evidencia: list[dict], sin_grupo: np.ndarray | None = None) -> dict:
    """Comprobación de Rojas en la cadena encontrada. Bloques 1–2 = tramo estatal (800 · 700); 3–4 = tramo local
    (800 · 580). `frontera_grupo[k]` (k = 0…n) dice si entre la cuerda k − 1 y la k empieza otro grupo físico.

    Devuelve: cuántos bloques de cada tramo puso la cadena y cuántos «encontró» (error ≤ 10 %); si hay un cambio de grupo
    entre el final de un tramo y el inicio del otro (`espacio_de_grupo`); cuántas cuerdas hay entre los dos; y en
    cuántos grupos caen el tramo local y el estatal. Sin bloques de uno de los dos tramos, o si se pisan, no se puede decir
    (None)."""
    b = {int(x["bloque"]): x for x in evidencia}
    est = [b[k] for k in (1, 2) if k in b]
    loc = [b[k] for k in (3, 4) if k in b]
    out = {"bloques_estatales": len(est), "estatales_encontrados": int(sum(bool(x["encontrado"]) for x in est)),
           "bloques_locales": len(loc), "locales_encontrados": int(sum(bool(x["encontrado"]) for x in loc)),
           "espacio_de_grupo": None, "cambios_de_grupo_entre": None, "cuerdas_entre": None,
           "grupos_tramo_local": None, "grupos_tramo_estatal": None, "cuerdas_sin_grupo_en_tramos": None,
           "nota": ""}
    f = np.asarray(frontera_grupo, dtype=bool)

    def grupos(a: int, z: int) -> int:
        return 1 + int(f[a + 1:z + 1].sum())

    if loc:
        l0, l1 = min(int(x["desde"]) for x in loc), max(int(x["hasta"]) for x in loc)
        out["grupos_tramo_local"] = grupos(l0, l1)
    if est:
        a0, a1 = min(int(x["desde"]) for x in est), max(int(x["hasta"]) for x in est)
        out["grupos_tramo_estatal"] = grupos(a0, a1)
    if not est or not loc:
        out["nota"] = "la cadena no puso bloques del tramo " + ("estatal" if not est else "local")
        return out
    if a1 < l0:
        entre = range(a1 + 1, l0 + 1)
    elif l1 < a0:
        entre = range(l1 + 1, a0 + 1)
    else:
        out["nota"] = "los dos tramos se pisan"
        return out
    cambios = int(sum(f[k] for k in entre))
    out["cambios_de_grupo_entre"] = cambios
    out["espacio_de_grupo"] = cambios > 0
    out["cuerdas_entre"] = len(entre) - 1
    if sin_grupo is not None:
        lo, hi = min(a0, l0), max(a1, l1)
        out["cuerdas_sin_grupo_en_tramos"] = int(np.asarray(sin_grupo, dtype=bool)[lo:hi + 1].sum())
    return out


def _r(x, d=4):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), d)


# ---------------------------------------------------------------------------------------------------------
# (a) R@5 contra el corpus real
# ---------------------------------------------------------------------------------------------------------

def _leer_calibracion(exp: str) -> pd.DataFrame:
    from quipu_lab import agregar
    n = agregar.leer_partes("nulos", exp, SAL)
    assert not (n["clase_unidad"] == "real").any()
    n = n[(n["direccion"] == "mejor") & n["clase_unidad"].isin(["plantado", "fondo"]) & n["plantilla"].isin(REAL_ETAPA5)]
    n = n[["unidad_id", "clase_unidad", "plantilla", "z", "p_valor", "b_hechas"]].drop_duplicates(["unidad_id", "clase_unidad", "plantilla"])
    for c in ("unidad_id", "clase_unidad", "plantilla"):
        n[c] = n[c].astype(str)
    return n


def _matrices_pz(df: pd.DataFrame, con_b: bool) -> tuple[np.ndarray, np.ndarray]:
    P = np.column_stack([df[f"p_{e}"].to_numpy(float) for e in E3])
    Z = np.column_stack([df[f"z_{e}"].to_numpy(float) for e in E3])
    if con_b:
        Bh = np.column_stack([df[f"b_{e}"].to_numpy(float) for e in E3])
        P[~(Bh > 0)] = np.nan              # no evaluable: sin dato (las dos reglas)
        Z[~(Bh > 0)] = np.nan
    return P, Z


def r5_corpus_real() -> tuple[pd.DataFrame, dict]:
    import combinar_3c as c3
    part = c3.cargar_particion()
    ens = c3.ensayos_fijos()
    ancha = None
    for e in E3:
        d = _leer_calibracion(CALIBRACION[e]).rename(columns={"z": f"z_{e}", "p_valor": f"p_{e}", "b_hechas": f"b_{e}"})
        ancha = d if ancha is None else ancha.merge(d, on=["unidad_id", "clase_unidad", "plantilla"], how="outer")
    pl = ancha[ancha["clase_unidad"] == "plantado"].drop(columns="plantilla").merge(ens, on="unidad_id")
    pl = pl[(pl["tipo"] == "homologo") & (~pl["anfitrion"].isin(part["anfitriones_entrenamiento"]))]
    fondo = ancha[ancha["clase_unidad"] == "fondo"]
    mv = pd.read_parquet(SAL / "etapa5" / "multiverso_rankings.parquet")
    filas, comprob = [], {}
    for t, conf in REAL_ETAPA5.items():
        real = mv[mv["configuracion"] == conf]
        Pr, Zr = _matrices_pz(real, con_b=False)
        # comprobación: con la regla del corpus el estadístico es el `puntaje` guardado por la etapa 5
        s_corpus = estadistico_orden(Pr, Zr, "corpus")
        ok = ~np.isnan(real["puntaje"].to_numpy(float))
        comprob[f"puntaje_etapa5_{t}"] = bool(np.allclose(s_corpus[ok], real["puntaje"].to_numpy(float)[ok], atol=1e-9))
        comprob[f"reales_con_puntaje_{t}"] = int(ok.sum())
        ft = fondo[fondo["plantilla"] == t]
        Pf, Zf = _matrices_pz(ft, con_b=True)
        for regla in REGLAS:
            sr = dict(zip(real["unidad_id"], estadistico_orden(Pr, Zr, regla)))
            sf = dict(zip(ft["unidad_id"], estadistico_orden(Pf, Zf, regla)))
            for nivel in NIVELES:
                g = pl[np.isclose(pl["nivel_ruido"], nivel) & (pl["plantilla"] == t)]
                Pp, Zp = _matrices_pz(g, con_b=True)
                sp = estadistico_orden(Pp, Zp, regla)
                anf = g["anfitrion"].to_numpy()
                for contra, fondo_s, ids in (("barajados", sf, np.array([f"F-{a}" for a in anf])), ("reales", sr, anf)):
                    pu = puestos_contra(sp, ids, fondo_s)
                    n, k5 = len(pu), int((pu <= 5).sum())
                    lo, hi = wilson(k5, n)
                    filas.append({"plantilla": t, "regla": regla, "contra": contra, "dano": nivel, "n": n,
                                  "R@5": k5 / n, "R@5_ic_bajo": lo, "R@5_ic_alto": hi,
                                  "R@10": float(np.mean(pu <= 10)), "R@20": float(np.mean(pu <= 20)),
                                  "tamano_fondo": int(sum(~np.isnan(v) for v in fondo_s.values()))})
    tab = pd.DataFrame(filas)
    r = tab.set_index(["plantilla", "regla", "contra", "dano"])["R@5"]
    comprob["validacion_publicada_reproducida"] = bool(
        abs(r[(FICHA, "validacion", "barajados", 0.2)] - 0.627) < 0.0015 and abs(r[("papel_1549", "validacion", "barajados", 0.2)] - 0.722) < 0.0015)
    return tab, comprob


# ---------------------------------------------------------------------------------------------------------
# Réplicas del corpus barajado (2000 barajadas comunes de la etapa 4)
# ---------------------------------------------------------------------------------------------------------

def replicas_corpus(procesos: int) -> dict:
    """P y z de cada prueba en el corpus real (corridas de 2000) y en cada una de las 2000 réplicas, para la ficha."""
    ruta = DEST / "replicas_corpus.npz"
    if ruta.exists():
        d = np.load(ruta, allow_pickle=False)
        return {k: d[k] for k in d.files} | {"cache": True}
    from quipu_lab import datos
    corpus = datos.cargar_quipus("oficial")
    info = pd.DataFrame([{"unidad_id": q.unidad_id, "elegible": q.elegible} for q in corpus])
    fij = an.tabla_entradas("fijas", "completa")
    for e in an.ENTRADAS:
        p = an.leer_puntajes_mejor(an.exp_id(e, "fijas", "completa"))
        p = p[(p["direccion"] == "mejor") & (p["clase_unidad"] == "real")][["unidad_id", "plantilla", "puntaje"]]
        fij = fij.merge(p.rename(columns={"puntaje": f"real__{e}"}), on=["unidad_id", "plantilla"], how="left")
    fij = fij.merge(info, on="unidad_id", how="left")
    fam_f = fij[fij["elegible"] & (fij["b_hechas__N3-01"] > 0)]
    ff = fam_f[fam_f["plantilla"] == FICHA].sort_values("unidad_id").reset_index(drop=True)
    t0 = time.time()
    print(f"barajadas comunes de {len(ff)} quipus (motor, {procesos} procesos)…", flush=True)
    mats = an.matrices("oficial", list(ff["unidad_id"]), "completa", procesos)
    ver = an.verificar_matrices(mats, ff)
    print(f"  listas en {time.time() - t0:.0f} s; verificación contra `nulos`: {ver}", flush=True)
    if ver["distintas"] or ver["comprobadas"] == 0:
        raise SystemExit("las barajadas recalculadas no coinciden con `nulos`")
    n, B = len(ff), an.B_FIJAS
    Prep = np.full((n, B, 3), np.nan)
    Zrep = np.full((n, B, 3), np.nan)
    Preal = np.full((n, 3), np.nan)
    Zreal = np.full((n, 3), np.nan)
    desv_pos = np.zeros((n, 3), dtype=bool)
    for i, r in ff.iterrows():
        for j, e in enumerate(E3):
            if not r[f"b_hechas__{e}"] > 0:
                continue
            s = mats[r["unidad_id"]][(e, FICHA)]
            Prep[i, :, j] = an.p_replicas(s, r[f"real__{e}"])
            desv = r[f"desv_nula__{e}"]
            if np.isfinite(desv) and desv > 0:
                desv_pos[i, j] = True
                Zrep[i, :, j] = np.clip((s - r[f"media_nula__{e}"]) / desv, -TOPE_Z, TOPE_Z)
            Preal[i, j] = r[f"p_valor__{e}"]
            Zreal[i, j] = r[f"z__{e}"]
    d = {"Prep": Prep, "Zrep": Zrep, "Preal": Preal, "Zreal": Zreal, "desv_pos": desv_pos,
         "unidades": ff["unidad_id"].to_numpy(dtype=str), "segundos": np.array(time.time() - t0)}
    DEST.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ruta, **d)
    return d | {"cache": False}


def estadisticos_replicas(rep: dict, regla: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(p real, estadístico real, p de las réplicas n × B, estadístico de las réplicas n × B) con la regla pedida. Con la
    regla de la validación, una prueba con nulo constante en el corpus real queda sin dato en el real (si su z es vacío)
    y en todas sus réplicas (en ellas el p vale 1 siempre)."""
    Preal, Zreal = rep["Preal"], rep["Zreal"]
    Prep, Zrep = rep["Prep"], rep["Zrep"]
    if regla == "validacion":
        Prep = Prep.copy()
        Prep[np.broadcast_to(~rep["desv_pos"][:, None, :], Prep.shape)] = np.nan
    Zr_regla = np.where(np.isnan(Zreal), np.nan, np.clip(Zreal, -TOPE_Z, TOPE_Z))
    pr = p_combinado(Preal, Zr_regla, regla)
    sr = estadistico_orden(Preal, Zr_regla, regla)
    # en las réplicas la regla se aplica por la máscara de arriba; Zrep ya está vacío donde el nulo es constante
    pb = p_combinado(Prep, Zrep, "corpus")
    sb = estadistico_orden(Prep, Zrep, "corpus")
    return pr, sr, pb, sb


def maxt_y_tc04(sr: np.ndarray, sb: np.ndarray) -> dict:
    B = sb.shape[1]
    M = np.nanmax(sb, axis=0)
    Ms = np.sort(M)
    pm = np.where(np.isnan(sr), np.nan, (1 + (B - np.searchsorted(Ms, sr - an.TOL, side="left"))) / (B + 1))
    top5b = np.sort(np.where(np.isnan(sb), -np.inf, sb), axis=0)[-5:].sum(axis=0)
    real5 = float(np.sort(np.where(np.isnan(sr), -np.inf, sr))[-5:].sum())
    return {"M": M, "p_maxt": pm, "top5_replicas": top5b, "tc04_real": real5,
            "tc04_max_replicas": float(top5b.max()), "tc04_p": float((1 + np.sum(top5b >= real5 - an.TOL)) / (B + 1))}


# ---------------------------------------------------------------------------------------------------------
# (c) Especificidad por lista
# ---------------------------------------------------------------------------------------------------------

def tabla_listas(fam: pd.DataFrame) -> tuple[np.ndarray, list[str], list[str]]:
    zs = m1.z_senuelos(E3)
    zs = zs[zs["unidad_id"].isin(set(fam["unidad_id"]))].copy()
    zs["zc"] = zs[[f"z__{e}" for e in E3]].mean(axis=1, skipna=True)
    piv = zs.pivot(index="unidad_id", columns="plantilla", values="zc")
    piv = piv[sorted(piv.columns, key=lambda c: int(c.split("_")[1]))]
    piv.insert(0, FICHA, fam.set_index("unidad_id")["z_CB-01"].reindex(piv.index))
    A = piv.to_numpy(float)
    if np.isnan(A).any():
        raise SystemExit(f"la tabla de listas tiene {int(np.isnan(A).sum())} vacíos")
    return A, list(piv.columns), list(piv.index)


def objetivos(nombre: str) -> tuple:
    from quipu_lab import plantillas
    ob = {b.nombre: b.objetivo for b in plantillas.obtener(nombre).bloques}
    return tuple(int(ob[k]) for k in ("estatal-1", "estatal-2", "local-1", "local-2"))


# ---------------------------------------------------------------------------------------------------------
# Principal
# ---------------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sin-replicas", action="store_true", help="no correr las barajadas comunes (sin (e) ni p global en (b))")
    ap.add_argument("--procesos", type=int, default=4)
    a = ap.parse_args(argv)
    t0 = time.time()
    DEST.mkdir(parents=True, exist_ok=True)
    res: dict = {"aviso": "Análisis POSTERIOR a ver los resultados. No cambia CB-01, el umbral, la regla principal ni el top 5."}

    fam = pd.read_parquet(SAL / "m1" / "familia_m1.parquet")
    pre = pd.read_csv(SAL / "m1" / "top5_criterio.csv")
    final = list(pre["unidad_id"])
    top0, pob0 = m1.criterio(fam, "pct_CB-01", "g_grupos_o_color")
    assert list(top0["unidad_id"]) == final, "no se reproduce el top 5 preregistrado"
    puesto = fam.set_index("unidad_id")["puesto"].astype(int)
    cand = {u: i + 1 for i, u in enumerate(final)}
    gate0 = list(pob0.loc[pob0["pasa_compuerta"], "unidad_id"])

    # ---------------- (a) ----------------
    tab_a, comp_a = r5_corpus_real()
    tab_a.to_csv(DEST / "r5_corpus_real.csv", index=False)
    res["a_r5"] = {"comprobaciones": comp_a, "dano_20": {}}
    for _, r in tab_a[np.isclose(tab_a["dano"], 0.2)].iterrows():
        res["a_r5"]["dano_20"][f"{r['plantilla']}|regla_{r['regla']}|contra_{r['contra']}"] = {
            "R@5": _r(r["R@5"], 3), "ic95": [_r(r["R@5_ic_bajo"], 2), _r(r["R@5_ic_alto"], 2)], "n": int(r["n"]),
            "R@10": _r(r["R@10"], 3), "R@20": _r(r["R@20"], 3)}

    # ---------------- (b) ----------------
    P = np.column_stack([fam[f"p_valor__{e}"].to_numpy(float) for e in E3])
    Bh = np.column_stack([fam[f"b_hechas__{e}"].to_numpy(float) for e in E3])
    P[Bh <= 0] = np.nan
    Zf = np.column_stack([fam[f"zf__{e}"].to_numpy(float) for e in E3])
    Zbc = np.column_stack([fam[f"z__{e}"].to_numpy(float) for e in E3])
    p_corpus = p_combinado(P, np.zeros_like(P), "corpus")
    assert np.allclose(p_corpus, fam["p_comb"].to_numpy(float), equal_nan=True, rtol=1e-12), "no se reproduce el p combinado"
    res["b_regla_nulos"] = {"nulos_constantes_por_prueba_2000": {e: int((np.isnan(Zf[:, j]) & ~np.isnan(P[:, j])).sum())
                                                                 for j, e in enumerate(E3)}}
    tabla_b, tops_b = [], {}
    for nombre, Zq in (("corpus", None), ("validacion", Zf), ("validacion_z_besag_clifford", Zbc)):
        if Zq is None:
            p, t = p_corpus, fam.copy()
        else:
            p = p_combinado(P, Zq, "validacion")
            t = fam.copy()
        t["p_comb"] = p
        t = t[~np.isnan(p)].copy()
        t["q_bh"] = an.bh(t["p_comb"].to_numpy(float))
        top, pob = m1.criterio(t, "pct_CB-01", "g_grupos_o_color")     # misma función; S y G dentro de esta familia
        gate = list(pob.loc[pob["pasa_compuerta"], "unidad_id"])
        tops_b[nombre] = (top, pob, t)
        fila = {"regla": nombre, "entran_a_la_correccion": int(len(t)), "q<0,05": int((t["q_bh"] < 0.05).sum()),
                "pasan_filtro_q<0,20": int((t["q_bh"] < 0.20).sum()),
                "siguen_de_los_10": int(len(set(gate) & set(gate0))),
                "entran_al_filtro_puestos": sorted(int(puesto[u]) for u in set(gate) - set(gate0)),
                "top5_puestos": [int(puesto[u]) for u in top["unidad_id"]],
                "candidatos_que_se_mantienen": sorted(cand[u] for u in top["unidad_id"] if u in cand),
                "candidatos_que_salen": sorted(c for u, c in cand.items() if u not in set(top["unidad_id"])),
                "primero_del_criterio_puesto": int(puesto[top["unidad_id"].iloc[0]])}
        tabla_b.append(fila)
    assert np.allclose(tops_b["corpus"][2]["q_bh"].to_numpy(float), fam["q_bh"].to_numpy(float), equal_nan=True), "no se reproduce q"
    assert list(tops_b["corpus"][0]["unidad_id"]) == final
    # variante del revisor: S dentro de la familia de la regla, pero G como percentil en la familia de 447
    t = tops_b["validacion"][2].copy()
    g447 = fam["g_grupos_o_color"].fillna(0.0).to_numpy(float)
    m_ = len(t)
    t["S"] = 1 - (t["p_comb"].rank(method="min") - 1) / (m_ - 1)
    t["E"] = t["pct_CB-01"].fillna(0.0)
    t["K"] = t["encontrados_N3-01"].fillna(0) / 6
    t["G"] = [(g447 <= x + 1e-12).mean() for x in t["g_grupos_o_color"].fillna(0.0)]
    t["P"] = t[list("SEKG")].mean(axis=1).round(12)
    tg447 = t[t["ocupa_puesto"] & (t["q_bh"] < 0.20)].sort_values(["P", "p_comb"], ascending=[False, True], kind="mergesort")
    res["b_regla_nulos"]["variante_G_en_447_top5_puestos"] = [int(puesto[u]) for u in tg447["unidad_id"].head(5)]
    # el q de los quipus que entran y del puesto 16
    tv = tops_b["validacion"][2].set_index("unidad_id")
    res["b_regla_nulos"]["q_validacion_de_los_que_entran"] = {
        int(puesto[u]): _r(tv.at[u, "q_bh"], 3) for u in tv.index if tv.at[u, "q_bh"] < 0.20 and u not in set(gate0)}
    pd.DataFrame(tabla_b).to_csv(DEST / "regla_nulos.csv", index=False)
    res["b_regla_nulos"]["tabla"] = tabla_b

    # ---------------- (e) y p global de (b) ----------------
    if not a.sin_replicas:
        rep = replicas_corpus(a.procesos)
        u_rep = list(rep["unidades"])
        fam_i = fam.set_index("unidad_id")
        pr_c, sr_c, pb_c, sb_c = estadisticos_replicas(rep, "corpus")
        mt_c = maxt_y_tc04(sr_c, sb_c)
        M_guard = np.load(SAL / "etapa4" / "oficial" / "completa" / f"maximos-CB-01-{FICHA}.npy")
        t5_guard = np.load(SAL / "etapa4" / "oficial" / "completa" / f"replicas_top5-CB-01-{FICHA}.npy")
        orden_guard = fam_i["orden_fijas"].reindex(u_rep).to_numpy(float)
        comp_e = {"cache": bool(rep["cache"]), "quipus": len(u_rep),
                  "maximos_iguales_a_la_etapa4": bool(np.allclose(mt_c["M"], M_guard, atol=1e-6)),
                  "sumas_de_5_iguales_a_la_etapa4": bool(np.allclose(mt_c["top5_replicas"], t5_guard, atol=1e-6)),
                  "estadistico_real_igual_a_orden_fijas": bool(np.allclose(sr_c, orden_guard, atol=1e-9, equal_nan=True)),
                  "tc04_real": _r(mt_c["tc04_real"], 3)}
        if not (comp_e["maximos_iguales_a_la_etapa4"] and comp_e["sumas_de_5_iguales_a_la_etapa4"]):
            raise SystemExit(f"las réplicas no reproducen la etapa 4: {comp_e}")
        B = pb_c.shape[1]
        conteo = {}
        for umbral in (0.05, 0.01, 0.005):
            real_n = int(np.nansum(pr_c <= umbral))
            rep_n = np.nansum(pb_c <= umbral, axis=0)
            conteo[f"p<={umbral}"] = {"real": real_n, "replicas_mediana": float(np.median(rep_n)),
                                      "replicas_p95": float(np.percentile(rep_n, 95)), "replicas_max": int(rep_n.max()),
                                      "p": _r((1 + np.sum(rep_n >= real_n)) / (B + 1), 5)}
        conteo["cota_95_quipus_con_senal"] = int(conteo["p<=0.05"]["real"] - conteo["p<=0.05"]["replicas_p95"])

        def hc(p):
            p = np.sort(p[~np.isnan(p)])
            m_ = len(p)
            i = np.arange(1, m_ + 1)
            v = np.sqrt(m_) * (i / m_ - p) / np.sqrt(p * (1 - p) + 1e-300)
            return float(v[i <= m_ / 2].max())
        hcb = np.array([hc(pb_c[:, j]) for j in range(B)])
        conteo["higher_criticism"] = {"real": _r(hc(pr_c), 2), "replicas_max": _r(hcb.max(), 2),
                                      "p": _r((1 + np.sum(hcb >= hc(pr_c))) / (B + 1), 5)}
        conteo["falsas_alarmas_en_replicas"] = {f"alfa_{x}": _r(float(np.nanmean(pb_c <= x)), 5) for x in (0.05, 0.01, 0.001)}
        res["e_conteo_corpus"] = {"comprobaciones": comp_e, **conteo}
        # p global y TC-04 con la regla de la validación
        pr_v, sr_v, pb_v, sb_v = estadisticos_replicas(rep, "validacion")
        mt_v = maxt_y_tc04(sr_v, sb_v)
        glob = {}
        for nombre, mt, pb_ in (("corpus", mt_c, pb_c), ("validacion", mt_v, pb_v)):
            pm = pd.Series(mt["p_maxt"], index=u_rep)
            glob[nombre] = {"p_global<0,05_puestos": sorted(int(puesto[u]) for u in pm.index[pm < 0.05]),
                            "tc04_real": _r(mt["tc04_real"], 2), "tc04_max_replicas": _r(mt["tc04_max_replicas"], 2),
                            "tc04_p": _r(mt["tc04_p"], 5),
                            "falsas_alarmas_alfa_0.05": _r(float(np.nanmean(pb_ <= 0.05)), 4)}
        glob["corpus"]["p_maxt_igual_a_la_etapa4"] = bool(np.allclose(
            pd.Series(mt_c["p_maxt"], index=u_rep).reindex(fam_i.index).to_numpy(float), fam_i["p_maxt"].to_numpy(float),
            equal_nan=True, atol=1e-9))
        res["b_regla_nulos"]["p_global"] = glob
        pd.DataFrame({"unidad_id": u_rep, "puesto_cb01": [int(puesto[u]) for u in u_rep], "p_comb_fijas": pr_c,
                      "p_maxt_regla_corpus": mt_c["p_maxt"], "p_comb_fijas_regla_validacion": pr_v,
                      "p_maxt_regla_validacion": mt_v["p_maxt"]}).sort_values("puesto_cb01").to_csv(DEST / "conteo_corpus.csv", index=False)

    # ---------------- (c) ----------------
    A, cols, filas = tabla_listas(fam)
    jf = cols.index(FICHA)
    est = {"gana_a_las_otras_50": victorias(A).astype(float), "percentil_medio": percentil_medio(A),
           "suma_5_mayores_z": np.sort(A, axis=0)[-5:].sum(axis=0), "quipus_con_z>=3": (A >= 3).sum(axis=0).astype(float),
           "media_z": A.mean(axis=0)}
    tl = pd.DataFrame({"lista": cols, "objetivos": [str(objetivos(c)) if c != FICHA else "(800, 700, 800, 580)" for c in cols],
                       **est})
    tl.to_csv(DEST / "especificidad_por_lista.csv", index=False)
    res["c_especificidad"] = {"quipus": len(filas), "listas": len(cols), "descomposicion": {k: _r(v, 5) for k, v in descomponer(A).items()},
                              "ficha_gana_quipus": int(est["gana_a_las_otras_50"][jf]),
                              "ficha_gana_igual_que_m1": int(est["gana_a_las_otras_50"][jf]) == int(
                                  json.loads((SAL / "m1" / "resumen.json").read_text(encoding="utf-8"))["familia"]["supera_senuelos_CB-01"]),
                              "por_estadistico": {}}
    for k, v in est.items():
        lugar, p = lugar_entre(v, jf)
        dec = np.delete(v, jf)
        res["c_especificidad"]["por_estadistico"][k] = {"ficha": _r(v[jf], 3), "falsas_min": _r(dec.min(), 3),
                                                        "falsas_mediana": _r(np.median(dec), 3), "falsas_max": _r(dec.max(), 3),
                                                        "lugar_de_la_ficha_entre_51": lugar, "p": _r(p, 3)}
    C = np.corrcoef(A, rowvar=False)
    res["c_especificidad"]["correlacion_media_entre_listas"] = _r(C[~np.eye(len(cols), dtype=bool)].mean(), 3)
    v = est["gana_a_las_otras_50"]
    res["c_especificidad"]["listas_que_mas_ganan"] = [{"lista": cols[i], "objetivos": tl.at[i, "objetivos"], "gana": int(v[i])}
                                                      for i in np.argsort(-v)[:3]]

    # ---------------- (d) ----------------
    comp = pob0[pob0["pasa_compuerta"]].reset_index(drop=True)
    X = comp[list("SEKG")].to_numpy(float)
    frec, top = frecuencia_pesos(X)
    final_idx = {comp.index[comp["unidad_id"] == u][0] for u in final}
    mismos = np.array([len(set(top[:, j]) & final_idx) for j in range(top.shape[1])])
    nombre_de = lambda u: (f"candidato {cand[u]}" if u in cand else f"puesto {int(puesto[u])}")   # noqa: E731
    var = np.var(X, axis=0, ddof=1)
    dom4 = [(nombre_de(comp.at[i, "unidad_id"]), nombre_de(comp.at[j, "unidad_id"])) for i, j in dominados(X)]
    dom3 = [(nombre_de(comp.at[i, "unidad_id"]), nombre_de(comp.at[j, "unidad_id"])) for i, j in dominados(X[:, 1:])]
    res["d_firmeza"] = {
        "ponderaciones": N_PESOS, "semilla": SEMILLA,
        "frecuencia_en_top5": {nombre_de(comp.at[i, "unidad_id"]): _r(frec[i], 3) for i in np.argsort(-frec)},
        "top5_identico": _r(float(np.mean(mismos == 5)), 3), "cuatro_o_mas": _r(float(np.mean(mismos >= 4)), 3),
        "comunes_medio": _r(float(mismos.mean()), 2),
        "rango_de_cada_componente": {c: [_r(X[:, k].min(), 3), _r(X[:, k].max(), 3)] for k, c in enumerate("SEKG")},
        "parte_de_la_varianza_de_cada_componente": {c: _r(var[k] / var.sum(), 3) for k, c in enumerate("SEKG")},
        "dominancia_en_S_E_K_G": [f"{i} domina a {j}" for i, j in dom4],
        "dominancia_en_E_K_G": [f"{i} domina a {j}" for i, j in dom3],
        "margen_del_quinto_sobre_el_sexto": _r(float(comp.at[4, "P"] - comp.at[5, "P"]), 4)}
    comp.assign(nombre=[nombre_de(u) for u in comp["unidad_id"]], frec_pesos_al_azar=frec)[
        ["nombre", "puesto", "unidad_id", "S", "E", "K", "G", "P", "frec_pesos_al_azar"]].to_csv(DEST / "firmeza_criterio.csv", index=False)

    # ---------------- (f) puesto 16 ----------------
    import fichas_6 as f6
    u16 = puesto.index[puesto == 16][0]
    r16 = fam.set_index("unidad_id").loc[u16]
    b16 = [b for b in json.loads(r16["evid__N3-01"]) if b.get("encontrado")]
    cb16 = f6.clasificar_bloques(b16)
    P_todos = pob0.set_index("unidad_id")["P"]
    res["f_puesto_16"] = {
        "q": _r(r16["q_bh"], 3), "q_regla_validacion": _r(tv.at[u16, "q_bh"], 3) if u16 in tv.index else None,
        "puesto_en_el_criterio_regla_validacion": (list(tops_b["validacion"][1]["unidad_id"]).index(u16) + 1
                                                   if u16 in set(tops_b["validacion"][1]["unidad_id"]) else None),
        "P_criterio": _r(P_todos[u16], 3), "P_es_el_mas_alto_del_corpus": bool(P_todos.idxmax() == u16),
        "P_maximo_de_los_10_del_filtro": _r(comp["P"].max(), 3),
        "n_cuerdas": int(r16["n_cuerdas"]), "bloques": int(r16["encontrados_N3-01"]),
        "bloques_cuadran": len(cb16["cuadran"]), "bloques_se_acercan": len(cb16["cerca"]), "bloques_con_vacias": len(cb16["vacias"]),
        "sumas_de_los_bloques_sin_vacias": [int(b["suma"]) for b in b16 if b["n_vacios"] == 0],
        "listas_falsas_que_supera": int(round(r16["pct_CB-01"] * (r16["n_sen_m1"] + 1) - 1)), "listas_falsas": int(r16["n_sen_m1"]),
        "z_bordes": {"grupo": _r(r16["zB_N1-24"], 2), "color": _r(r16["zB_N1-23"], 2), "bloque_color": _r(r16["zB_N3-04"], 2)},
        "puesto_con_el_texto_de_1549": int(r16["puesto_papel"]) if pd.notna(r16["puesto_papel"]) else None,
        "bloques_con_borde_de_color": int(sum(bool(b["borde_color"]) for b in b16))}

    # ---------------- (g) comprobación de Rojas ----------------
    from quipu_lab import datos
    qs = {q.unidad_id: q for q in datos.cargar_quipus("oficial")}
    filas_g = []
    for u in final + [u16]:
        q = qs[u]
        r = fam.set_index("unidad_id").loc[u]
        o = espacio_estatal_local(q.frontera_grupo, json.loads(r["evid__N3-01"]), q.grupo_ordinal < 0)
        filas_g.append({"quien": nombre_de(u), "puesto_cb01": int(puesto[u]), "unidad_id": u, "codigo_qu": q.codigo_qu,
                        "n_cuerdas": q.n, "grupos_en_el_quipu": int(q.frontera_grupo[1:-1].sum() + 1),
                        "cuerdas_sin_grupo": int((q.grupo_ordinal < 0).sum()), **o})
    tg = pd.DataFrame(filas_g)
    tg.to_csv(DEST / "espacio_estatal_local.csv", index=False)
    res["g_rojas"] = [{k: v for k, v in f.items() if k not in ("unidad_id", "codigo_qu")} for f in filas_g]

    # ---------------- resumen de sensibilidades por candidato ----------------
    sb_ = json.loads((SAL / "m1" / "sensibilidad_bloques.json").read_text(encoding="utf-8"))
    ec = json.loads((SAL / "m1" / "estabilidad_criterio.json").read_text(encoding="utf-8"))
    val = next(f for f in tabla_b if f["regla"] == "validacion")
    res["sensibilidades_por_candidato"] = {
        str(c): {"sin_bloques_con_cuerdas_sin_nudos": c in sb_["variantes"]["sin_vacias"]["candidatos_que_se_mantienen"],
                 "regla_de_nulos_de_la_validacion": c in val["candidatos_que_se_mantienen"],
                 "ruido_filtro_fijo": ec["bootstrap_filtro_fijo"]["frec_por_candidato"][str(c)],
                 "35_analisis_filtro_recalculado": ec["multiverso_filtro_de_la_replica"]["frec_por_candidato"][str(c)],
                 "pesos_al_azar": res["d_firmeza"]["frecuencia_en_top5"][f"candidato {c}"]}
        for c in range(1, 6)}

    res["segundos"] = round(time.time() - t0, 1)
    (DEST / "resumen.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False, default=str))
    print(tg.drop(columns=["unidad_id", "codigo_qu"]).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
