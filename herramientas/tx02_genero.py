"""Tarea TX-02: la prueba del GÉNERO con listas coloniales reales (sigue `especificaciones/preregistro.yaml`, sección tx02_genero).

Uso:  python -I herramientas/tx02_genero.py

Pregunta: los 5 candidatos finales, ¿se parecen más al modelo (la ficha QU10001 y el texto de 1549, m_04) que a otras listas
coloniales reales? Cada lista rival se pasa a una cadena con una receta fija (4 tramos seguidos de suma parecida y las dos últimas
cantidades aparte, como las cuerdas 25 y 26 de la ficha) y se puntúa con CB-01 (N3-01, N0-02 y N1-24) sobre LAS MISMAS 200
barajadas que usaron la M1 y los señuelos: la comparación es pareada. No se cambia el motor: las plantillas se arman con la misma
forma que los señuelos (`plantillas.senuelo`), así que los tres detectores las leen igual.

Escribe en salidas/tx02/ (fuera de git: lleva códigos de quipu).
"""
from __future__ import annotations

import json
import math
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
import m1_seleccion as m1  # noqa: E402
from quipu_lab import config as cfgmod  # noqa: E402
from quipu_lab import datos, ejecutar, nulos as nulosmod, plantillas  # noqa: E402
from quipu_lab.plantillas import Bloque, Plantilla  # noqa: E402

DEST = an.SAL / "tx02"
FICHA = "ficha_QU10001"
PAPEL = "papel_1549"
ENTRADAS = m1.ENTRADAS                 # N3-01, N0-02, N1-24 (CB-01)
B_S = m1.B_S                           # 200, como las corridas -senuelos
SEMILLA = m1.SEMILLA                   # 20261128
B_BOOT = 1000
L_MAX = 15                             # largo máximo de un bloque en N3-01 (max_cuerdas_por_bloque)
MODELO_DOC = "m_04"
RIVALES = ("m_23", "m_05", "m_59", "m_14", "m_11", "m_55")
TIPO = {"m_04": "Pnum, antes de la conquista", "m_23": "Pnum, antes de la conquista", "m_05": "Pnum, después (1549)",
        "m_59": "Pnum, después (1549)", "m_14": "Pnum, después (1551)", "m_11": "Pnum, después (1554)",
        "m_55": "Summ (otro tipo), antes de la conquista"}
RECETAS = ("suma", "igual_n")          # la principal y la sensibilidad declarada


# ---------------------------------------------------------------------------------------------------------
# La receta: de una lista de cantidades a una cadena de 4 tramos + 2 aparte
# ---------------------------------------------------------------------------------------------------------

def cortes_suma(x) -> list[int]:
    """Índices de corte [0, c1, c2, c3, n] de 4 tramos seguidos de suma parecida: cada corte k va donde la suma acumulada
    queda más cerca de k/4 del total; empate → el corte más temprano; cada tramo con al menos una entrada."""
    r = np.asarray(x, dtype=float)
    n = len(r)
    if n < 4:
        raise ValueError("hacen falta al menos 4 cantidades para 4 tramos")
    acum = np.concatenate([[0.0], np.cumsum(r)])
    total = acum[-1]
    c = [0]
    for k in (1, 2, 3):
        posibles = np.arange(c[-1] + 1, n - (4 - k) + 1)
        dist = np.abs(acum[posibles] - k * total / 4)
        c.append(int(posibles[int(np.argmin(dist))]))   # argmin da el primero en un empate
    return c + [n]


def cortes_igual_n(x) -> list[int]:
    """Sensibilidad: 4 tramos con el mismo número de entradas (cortes en round(k·n/4))."""
    n = len(x)
    if n < 4:
        raise ValueError("hacen falta al menos 4 cantidades para 4 tramos")
    return [int(round(k * n / 4)) for k in range(5)]


def objetivos_receta(x, receta: str = "suma") -> tuple[int, int, int, int, int, int]:
    """(estatal-1, estatal-2, local-1, local-2, estatal-aparte, local-aparte). Las dos últimas cantidades son las «aparte»
    (x_{n−1} con el Estado y x_n con la comunidad, como las cuerdas 25 y 26 de la ficha); las demás, 4 tramos."""
    x = [int(v) for v in x]
    if len(x) < 6:
        raise ValueError(f"plantilla no usable: {len(x)} cantidades (hacen falta 6: 4 tramos y 2 aparte)")
    if any(v <= 0 for v in x):
        raise ValueError("plantilla no usable: hay cantidades que no son positivas")
    resto = x[:-2]
    c = cortes_suma(resto) if receta == "suma" else cortes_igual_n(resto)
    b = [int(sum(resto[c[i]:c[i + 1]])) for i in range(4)]
    return b[0], b[1], b[2], b[3], x[-2], x[-1]


def plantilla_desde_objetivos(nombre: str, obj, notas: str = "") -> Plantilla:
    """Plantilla con la misma forma que los señuelos: bloques con nombre y cadenas estado/comunidad."""
    e1, e2, l1, l2, ea, la = (int(v) for v in obj)
    bloques = (Bloque("estatal-1", "estatal", (), e1), Bloque("estatal-2", "estatal", (), e2),
               Bloque("estatal-aparte", "estatal", (), ea), Bloque("local-1", "local", (), l1),
               Bloque("local-2", "local", (), l2), Bloque("local-aparte", "local", (), la))
    cadenas = {"estado": [e1, e2, {"aparte": ea}], "comunidad": [l1, l2, {"aparte": la}]}
    return Plantilla(nombre=nombre, cuerdas=(), bloques=bloques, cadenas=cadenas, notas=notas)


def objetivos_senuelo(k: int) -> tuple[int, ...]:
    p = plantillas.senuelo(k)
    ob = {b.nombre: b.objetivo for b in p.bloques}
    return (ob["estatal-1"], ob["estatal-2"], ob["local-1"], ob["local-2"], ob["estatal-aparte"], ob["local-aparte"])


def nombre_plantilla(doc: str, receta: str) -> str:
    return f"receta_{receta}_{doc}"


def catalogo() -> tuple[dict, list[dict]]:
    """{nombre: objetivos o None (ficha/papel del módulo)} y la tabla de plantillas con su receta, tipo y si quedó fuera."""
    cat: dict = {FICHA: None, PAPEL: None}
    filas = []
    for receta in RECETAS:
        for doc in (MODELO_DOC,) + RIVALES:
            fila = {"plantilla": nombre_plantilla(doc, receta), "doc": doc, "receta": receta, "tipo": TIPO[doc]}
            try:
                x = plantillas.rival(doc).secuencia_valores()
                obj = objetivos_receta(x, receta)
                cat[fila["plantilla"]] = obj
                fila.update({"n_cantidades": len(x), "objetivos": list(obj), "usable": True, "razon": ""})
            except Exception as e:  # noqa: BLE001 — se reporta la razón y la lista queda fuera
                fila.update({"n_cantidades": None, "objetivos": None, "usable": False, "razon": str(e)})
            filas.append(fila)
    cat["chk_senuelo_0"] = objetivos_senuelo(0)
    return cat, filas


def armar(nombre: str, obj) -> Plantilla:
    if obj is None:
        return plantillas.obtener(nombre)
    return plantilla_desde_objetivos(nombre, obj)


# ---------------------------------------------------------------------------------------------------------
# Barajadas pareadas (mismo camino que m1_seleccion._trabajo, con varias plantillas)
# ---------------------------------------------------------------------------------------------------------

_Q: dict = {}
_DET: dict = {}
_PL: dict = {}


def _iniciar():
    global _Q
    _Q = {q.unidad_id: q for q in datos.cargar_quipus("oficial")}


def _trabajo(args):
    unidad, clave, cfgs, B, cat, desde = args
    q = _Q[unidad]
    sem = nulosmod.semillas_barajadas(SEMILLA, clave, desde, desde + B)   # (desde, hasta): b = desde … desde + B − 1
    out = {}
    for nombre, obj in cat.items():
        pl = _PL.get(nombre)
        if pl is None:
            pl = _PL[nombre] = armar(nombre, obj)
        for idea, d in cfgs.items():
            det = _DET.get(idea)
            if det is None:
                det = _DET[idea] = ejecutar._construir_detector(d)
            if not det.puntuar(q, pl, "directa").evaluable:
                out[(nombre, idea)] = None
                continue
            m = ejecutar._barajadas(det, q, pl, sem, d["nulo"]["nombre"])
            reales = [r for r in (det.puntuar(q, pl, s).puntaje for s in ("directa", "invertida")) if r is not None]
            real = max(reales) if reales else None
            nul = np.nanmax(m, axis=1)
            out[(nombre, idea)] = None if real is None else (float(real), nul.astype(float))
    return unidad, out


def barajadas(unidades: list[str], cat: dict, procesos: int = 4, desde: int = 0) -> dict:
    corpus = datos.cargar_quipus("oficial")
    multi = {c for c, n in ejecutar._contar_fichas(corpus).items() if n > 1}
    por_id = {q.unidad_id: q for q in corpus}
    cfgs = {}
    for e in ENTRADAS:
        c = cfgmod.cargar(m1.CFG[e])
        assert c["semilla"] == SEMILLA
        cfgs[e] = c.d
    tareas = [(u, ejecutar.clave_semilla(por_id[u], multi), cfgs, B_S, cat, desde) for u in unidades]
    res = {}
    with ProcessPoolExecutor(max_workers=procesos, initializer=_iniciar) as ex:
        for u, out in ex.map(_trabajo, tareas, chunksize=4):
            res[u] = out
    return res


# ---------------------------------------------------------------------------------------------------------
# z, percentil, diferencia y bootstrap
# ---------------------------------------------------------------------------------------------------------

def tabla_z(mats: dict, nombres) -> pd.DataFrame:
    """Una fila por (unidad_id, plantilla): z de cada entrada (reglas de la M1) y z de CB-01 = media de los evaluables."""
    filas = []
    for u, out in mats.items():
        for nombre in nombres:
            f = {"unidad_id": u, "plantilla": nombre}
            for e in ENTRADAS:
                o = out.get((nombre, e))
                if o is None:
                    f[f"z__{e}"] = np.nan
                else:
                    f[f"z__{e}"] = float(m1.z_regla([m1.z_de_vector(o[1], o[0])], [True])[0])
            filas.append(f)
    d = pd.DataFrame(filas)
    d["z_CB01"] = d[[f"z__{e}" for e in ENTRADAS]].mean(axis=1, skipna=True)
    return d


def z_bootstrap(nul: np.ndarray, real: float, idx: np.ndarray) -> np.ndarray:
    """z (mismas reglas que m1.z_de_vector + m1.z_regla) en cada réplica: nul[idx] es (réplicas × 200)."""
    x = nul[idx]
    media = x.mean(axis=1)
    desv = x.std(axis=1, ddof=1)
    desv = np.where(desv < ejecutar.DESV_MIN, 0.0, desv)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(desv > 0, (real - media) / np.where(desv > 0, desv, 1.0),
                     np.where(real > media + 1e-9, np.inf, np.nan))
    return m1.z_regla(z, np.ones(len(z), dtype=bool))


def z_comb_bootstrap(out: dict, nombre: str, idx: np.ndarray, entradas=ENTRADAS) -> np.ndarray:
    cols = []
    for e in entradas:
        o = out.get((nombre, e))
        cols.append(np.full(len(idx), np.nan) if o is None else z_bootstrap(o[1], o[0], idx))
    m = np.vstack(cols)
    with np.errstate(all="ignore"):
        return np.nanmean(m, axis=0) if np.any(~np.isnan(m)) else np.full(len(idx), np.nan)


def cola_binomial(k: int, n: int, p: float) -> float:
    """P(Bin(n, p) ≥ k)."""
    if np.isnan(p):
        return float("nan")
    return float(sum(math.comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(k, n + 1)))


def comparar(z: pd.DataFrame, modelo: str, rivales: list[str], col: str) -> pd.DataFrame:
    """Por ficha: z del modelo, z de cada rival, d_r = z_modelo − z_r, percentil entre 1 + len(rivales) y margen."""
    w = z.pivot(index="unidad_id", columns="plantilla", values=col)
    res = pd.DataFrame(index=w.index)
    res["z_modelo"] = w[modelo]
    for r in rivales:
        res[f"z_{r}"] = w[r]
        res[f"d_{r}"] = w[modelo] - w[r]
        res[f"prefiere_{r}"] = res[f"d_{r}"] > 1e-12
    pm = [m1.percentil(float(w.at[u, modelo]), w.loc[u, rivales].to_numpy(float)) for u in w.index]
    res["pct"] = [p[0] for p in pm]
    res["margen"] = [p[2] for p in pm]
    res["n_rivales"] = [p[3] for p in pm]
    res["gana_a_todas"] = res["pct"] == 1
    return res.reset_index()


def tasas(comp: pd.DataFrame, rivales: list[str]) -> dict:
    ok = comp["z_modelo"].notna()
    c = comp[ok]
    out = {"n_fichas": int(len(c)), "pi_todas": float(c["gana_a_todas"].mean())}
    for r in rivales:
        cc = c[c[f"d_{r}"].notna()]
        out[f"pi_{r}"] = float(cc[f"prefiere_{r}"].mean())
    return out


def fila_candidato(comp: pd.DataFrame, u: str, rivales: list[str]) -> dict:
    c = comp[comp["z_modelo"].notna()]
    if not (c["unidad_id"] == u).any():
        raise SystemExit(f"el candidato {u} no es evaluable con el modelo: no se puede comparar")
    f = c[c["unidad_id"] == u].iloc[0]
    mg = c["margen"].dropna()
    cond = c[(c["z_modelo"] >= f["z_modelo"] - 1e-12) & (c["unidad_id"] != u)]
    out = {"z_modelo": float(f["z_modelo"]), "pct": float(f["pct"]), "margen": float(f["margen"]),
           "gana_a_todas": bool(f["gana_a_todas"]),
           "rango_margen_en_familia": float((mg < f["margen"] - 1e-12).mean()),
           "tasa_condicionada_todas": float(cond["gana_a_todas"].mean()) if len(cond) else float("nan"),
           "n_condicionada": int(len(cond))}
    for r in rivales:
        out[f"z_{r}"] = float(f[f"z_{r}"])
        out[f"d_{r}"] = float(f[f"d_{r}"])
        out[f"tasa_condicionada_{r}"] = float(cond[f"prefiere_{r}"].mean()) if len(cond) else float("nan")
    out["destaca"] = bool(out["gana_a_todas"] and out["rango_margen_en_familia"] >= 0.90)
    return out


# ---------------------------------------------------------------------------------------------------------
# Comprobaciones contra lo ya calculado
# ---------------------------------------------------------------------------------------------------------

def verificar_ficha(z: pd.DataFrame) -> dict:
    """(a) El z pareado con la ficha = el que guardó la M1 (familia_m1.parquet) en las tres entradas y en CB-01."""
    fam = pd.read_parquet(an.SAL / "m1" / "familia_m1.parquet").set_index("unidad_id")
    mio = z[z["plantilla"] == FICHA].set_index("unidad_id")
    out = {}
    for e, col_m1 in [(e, f"z_{e}") for e in ENTRADAS] + [("CB01", "z_CB-01")]:
        a = mio[f"z__{e}" if e != "CB01" else "z_CB01"]
        b = fam.loc[a.index, col_m1]
        iguales = np.isclose(a.to_numpy(float), b.to_numpy(float), rtol=0, atol=1e-9, equal_nan=True)
        out[e] = {"comparadas": int(len(a)), "iguales": int(iguales.sum())}
    return out


def verificar_senuelo(mats: dict) -> dict:
    """(b) La plantilla armada por el camino nuevo con los objetivos del senuelo_0 da la misma media, desviación y
    b_mayor_igual que la tabla nulos de las corridas -senuelos del motor."""
    out = {}
    for e in ENTRADAS:
        tab = an.leer_nulos(m1.SENUELOS[e])
        tab = tab[(tab["direccion"] == "mejor") & (tab["plantilla"] == "senuelo_0")].set_index("unidad_id")
        n = ok = desv_pos = 0
        for u, o in mats.items():
            v = o.get(("chk_senuelo_0", e))
            if v is None or u not in tab.index or not tab.at[u, "b_hechas"] > 0:
                continue
            real, nul = v
            desv = float(np.std(nul, ddof=1))
            n += 1
            desv_pos += int(desv > ejecutar.DESV_MIN)
            ok += int(np.isclose(np.mean(nul), tab.at[u, "media_nula"], rtol=0, atol=1e-9)
                      and np.isclose(desv, tab.at[u, "desv_nula"], rtol=1e-9, atol=1e-12)
                      and int(np.sum(nul >= real - 1e-12)) == int(tab.at[u, "b_mayor_igual"]))
        out[e] = {"comparadas": n, "iguales": ok, "con_desv_positiva": desv_pos}
    return out


def fuera_de_escala(cat: dict, unidades: list[str]) -> dict:
    """Fracción de las fichas donde el mayor objetivo de tramo de cada plantilla cabe en la mayor suma de L_MAX cuerdas
    seguidas del quipu real (solo valores reales; sin barajadas ni z)."""
    por_id = {q.unidad_id: q for q in datos.cargar_quipus("oficial")}
    maximos = []
    for u in unidades:
        v = np.nan_to_num(por_id[u].valor, nan=0.0)
        acum = np.concatenate([[0.0], np.cumsum(v)])
        L = min(L_MAX, len(v))
        maximos.append(float(np.max(acum[L:] - acum[:-L])) if len(v) else 0.0)
    maximos = np.array(maximos)
    out = {}
    for nombre, obj in cat.items():
        if nombre == "chk_senuelo_0":
            continue
        if obj is None:   # la ficha y el papel de 1549, para comparar (hallazgo 4 de la revisión)
            pl = plantillas.obtener(nombre)
            obj = [b.objetivo for b in pl.bloques if not b.nombre.endswith("aparte")]
        objetivo = max(obj[:4])
        frac = float(np.mean(maximos >= objetivo))
        out[nombre] = {"mayor_objetivo": int(objetivo), "fraccion_que_cabe": round(frac, 4), "fuera_de_escala": frac < 0.5}
    return out


# ---------------------------------------------------------------------------------------------------------
# Agregado DESPUÉS de la revisión independiente (se declara en el preregistro, cambios): no cambia la lectura principal
# ---------------------------------------------------------------------------------------------------------

def copia_quipu(x, nombre: str = "copia") -> datos.Quipu:
    """Un «quipu» que es la copia exacta de una lista: una cuerda por cantidad, en orden, sin vacíos, sin color ni grupos
    (todas las fronteras abiertas). Es el control positivo: ¿el método reconoce la lista en su propia copia?"""
    v = np.asarray(x, dtype=float)
    n = len(v)
    fr = np.ones(n + 1, dtype=bool)
    cero = np.zeros(n)
    return datos.Quipu(nombre, nombre, nombre, v, v.copy(), v.copy(), fr, fr.copy(), cero, cero.copy(), cero.copy(),
                       cero.copy(), cero.copy(), tope_u=float(v.max()))


def control_copias(cat: dict, receta: str = "suma") -> dict:
    """Para la copia de cada lista (m_04 y las 6 rivales): z de N3-01 y N0-02 con su propia plantilla y con la ficha, sobre
    200 barajadas de la copia. N1-24 no se usa: la copia no tiene grupos. «Reconocible» = la media de los dos z es mayor con
    su propia plantilla que con la ficha (si no, preferir la ficha a esa rival sale en parte por construcción)."""
    cfgs = {e: cfgmod.cargar(m1.CFG[e]).d for e in ("N3-01", "N0-02")}
    dets = {e: ejecutar._construir_detector(d) for e, d in cfgs.items()}
    ficha = plantillas.obtener(FICHA)
    out = {}
    for doc in (MODELO_DOC,) + RIVALES:
        nombre = nombre_plantilla(doc, receta)
        if nombre not in cat:
            continue
        q = copia_quipu(plantillas.rival(doc).secuencia_valores(), f"copia-{doc}")
        sem = nulosmod.semillas_barajadas(SEMILLA, f"copia-{doc}", 0, B_S)
        fila = {}
        for etq, pl in (("propia", armar(nombre, cat[nombre])), ("ficha", ficha)):
            zz = []
            for e, det in dets.items():
                real = max(r for r in (det.puntuar(q, pl, s).puntaje for s in ("directa", "invertida")) if r is not None)
                nul = np.nanmax(ejecutar._barajadas(det, q, pl, sem, cfgs[e]["nulo"]["nombre"]), axis=1)
                zv = float(m1.z_regla([m1.z_de_vector(nul, real)], [True])[0])
                fila[f"z_{e}_{etq}"] = round(zv, 3)
                fila[f"T_{e}_{etq}"] = round(float(real), 4)
                zz.append(zv)
            fila[f"z_media_{etq}"] = round(float(np.mean(zz)), 3)
        tramos = cortes_suma(plantillas.rival(doc).secuencia_valores()[:-2]) if receta == "suma" else None
        fila["entradas_por_tramo"] = [tramos[i + 1] - tramos[i] for i in range(4)] if tramos else None
        fila["reconocible"] = bool(fila["z_media_propia"] > fila["z_media_ficha"])
        out[doc] = fila
    return out


def tasa_vecinos(comp: pd.DataFrame, u: str, excluir: set, k: int = 20) -> float:
    """Fracción que le gana a todas las rivales entre las k fichas más cercanas en z del modelo, sin el top 10."""
    c = comp[comp["z_modelo"].notna() & ~comp["unidad_id"].isin(excluir)].copy()
    zc = float(comp.loc[comp["unidad_id"] == u, "z_modelo"].iloc[0])
    c["dist"] = (c["z_modelo"] - zc).abs()
    v = c.sort_values(["dist", "unidad_id"], kind="mergesort").head(k)
    return float(v["gana_a_todas"].mean())


def cola_poisson_binomial(k: int, ps) -> float:
    """P(X ≥ k) con X = suma de Bernoulli independientes de probabilidades ps."""
    dist = np.zeros(len(ps) + 1)
    dist[0] = 1.0
    for p in ps:
        dist[1:] = dist[1:] * (1 - p) + dist[:-1] * p
        dist[0] *= (1 - p)
    return float(dist[k:].sum())


# ---------------------------------------------------------------------------------------------------------
# Principal
# ---------------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--desde", type=int, default=0,
                    help="primera barajada (0 = las mismas 200 de la M1; 2000 = 200 barajadas nuevas, sensibilidad posterior)")
    a = ap.parse_args(argv)
    global DEST
    if a.desde:
        DEST = DEST / f"barajadas_desde_{a.desde}"
    t0 = time.time()
    DEST.mkdir(parents=True, exist_ok=True)
    r = pd.read_parquet(an.SAL / "etapa4" / "oficial" / "completa" / "ranking_principal_td06.parquet")
    assert set(r["plantilla"]) == {FICHA} and set(r["combinacion"]) == {"CB-01"} and len(r) == 447
    unidades = sorted(r["unidad_id"])
    top5 = pd.read_csv(an.SAL / "m1" / "top5_criterio.csv")
    assert top5["puesto"].tolist() == [9, 2, 7, 8, 10], "el top 5 final no es el de la etapa 6"
    compuerta = pd.read_csv(an.SAL / "m1" / "compuerta.csv")
    top10 = compuerta["unidad_id"].tolist()
    assert len(top10) == 10 and set(top5["unidad_id"]) <= set(top10)
    candidatos = dict(zip(top5["unidad_id"], top5["puesto_top5"]))
    puesto = dict(zip(r["unidad_id"], r["puesto"]))

    cat, filas_pl = catalogo()
    res: dict = {"plantillas": filas_pl, "B": B_S, "B_boot": B_BOOT, "barajadas_desde": a.desde}
    print(f"barajadas pareadas (B = {B_S}, desde b = {a.desde}) de {len(unidades)} fichas con {len(cat)} plantillas…", flush=True)
    mats = barajadas(unidades, cat, desde=a.desde)
    print(f"  listo en {time.time() - t0:.0f} s", flush=True)
    z = tabla_z(mats, list(cat))
    if a.desde == 0:   # con barajadas nuevas no hay contra qué comparar: la M1 y los señuelos usaron b = 0..199
        res["verificacion_ficha_m1"] = verificar_ficha(z)
        res["verificacion_senuelo_0"] = verificar_senuelo(mats)
        print(json.dumps({k: res[k] for k in ("verificacion_ficha_m1", "verificacion_senuelo_0")}, ensure_ascii=False), flush=True)
        for e, v in res["verificacion_ficha_m1"].items():
            if v["comparadas"] != 447 or v["iguales"] != v["comparadas"]:
                raise SystemExit(f"el z con la ficha no coincide con la M1 en {e}: {v}")
        for e, v in res["verificacion_senuelo_0"].items():
            if v["comparadas"] == 0 or v["iguales"] != v["comparadas"] or v["con_desv_positiva"] < 10:
                raise SystemExit(f"la plantilla armada no reproduce al senuelo_0 en {e}: {v}")
    res["fuera_de_escala"] = fuera_de_escala(cat, unidades)
    res["control_copias"] = control_copias(cat, "suma")
    z.to_parquet(DEST / "z_por_ficha.parquet", index=False)

    usables = {f["plantilla"] for f in filas_pl if f["usable"]}
    lecturas = {}   # (modelo, receta, columna) -> comparación
    for receta in RECETAS:
        rivales = [nombre_plantilla(d, receta) for d in RIVALES if nombre_plantilla(d, receta) in usables]
        for modelo in (FICHA, PAPEL, nombre_plantilla(MODELO_DOC, receta)):
            for col in ("z_CB01", "z__N3-01"):
                lecturas[(modelo, receta, col)] = (comparar(z, modelo, rivales, col), rivales)
    # lectura secundaria: sin las rivales fuera de escala (receta principal)
    sin_fe = [nombre_plantilla(d, "suma") for d in RIVALES if nombre_plantilla(d, "suma") in usables
              and not res["fuera_de_escala"][nombre_plantilla(d, "suma")]["fuera_de_escala"]]
    # posterior a la revisión: solo las rivales que el método reconoce en su propia copia (control positivo)
    recon = [nombre_plantilla(d, "suma") for d in RIVALES if nombre_plantilla(d, "suma") in usables
             and res["control_copias"].get(d, {}).get("reconocible")]
    for modelo in (FICHA, nombre_plantilla(MODELO_DOC, "suma")):
        lecturas[(modelo, "suma_sin_fuera_de_escala", "z_CB01")] = (comparar(z, modelo, sin_fe, "z_CB01"), sin_fe)
        for col in ("z_CB01", "z__N3-01"):
            lecturas[(modelo, "suma_reconocibles", col)] = (comparar(z, modelo, recon, col), recon)

    salida = {}
    filas_cand = []
    for (modelo, receta, col), (comp, rivales) in lecturas.items():
        clave = f"{modelo}|{receta}|{col}"
        tb = tasas(comp, rivales)
        cands = {}
        for u, k in candidatos.items():
            fc = fila_candidato(comp, u, rivales)
            cands[k] = fc
            filas_cand.append({"lectura": clave, "candidato": k, "puesto_etapa4": puesto[u], "unidad_id": u, **fc})
        k_todas = sum(int(c["gana_a_todas"]) for c in cands.values())
        # posterior a la revisión: cada candidato con la tasa de sus 20 vecinas en z del modelo (sin el top 10)
        p_vec = [tasa_vecinos(comp, u, set(top10)) for u in candidatos]
        grupo = {"k_gana_a_todas": k_todas, "esperado": round(5 * tb["pi_todas"], 3),
                 "cola_binomial": cola_binomial(k_todas, 5, tb["pi_todas"]),
                 "p_vecinas": [round(p, 3) for p in p_vec], "esperado_vecinas": round(float(sum(p_vec)), 3),
                 "cola_poisson_binomial_vecinas": cola_poisson_binomial(k_todas, p_vec),
                 "candidatos_con_empate_exacto": int(sum(any(abs(c[f"d_{rv}"]) <= 1e-12 for rv in rivales)
                                                         for c in cands.values()))}
        for rv in rivales:
            k_r = sum(int(c[f"d_{rv}"] > 1e-12) for c in cands.values())
            grupo[f"k_{rv}"] = k_r
            grupo[f"cola_{rv}"] = cola_binomial(k_r, 5, tb[f"pi_{rv}"])
        top10c = comp[comp["unidad_id"].isin(top10)]
        salida[clave] = {"rivales": rivales, "tasa_base": tb, "grupo": grupo,
                         "top10_gana_a_todas": int(top10c["gana_a_todas"].sum()),
                         "destacan": [k for k, c in cands.items() if c["destaca"]]}
        comp.assign(lectura=clave).to_parquet(DEST / f"comparacion__{clave.replace('|', '__')}.parquet", index=False)
    res["lecturas"] = salida
    pd.DataFrame(filas_cand).to_csv(DEST / "candidatos.csv", index=False)

    # bootstrap pareado de d_r en el top 10 (receta principal; ficha y receta(m_04); CB-01 y N3-01 sola)
    rng = np.random.default_rng(SEMILLA)
    idx = rng.integers(0, B_S, size=(B_BOOT, B_S))
    filas_b = []
    rivales_s = [nombre_plantilla(d, "suma") for d in RIVALES if nombre_plantilla(d, "suma") in usables]
    for u in top10:
        out = mats[u]
        for modelo in (FICHA, nombre_plantilla(MODELO_DOC, "suma")):
            for etiqueta, ent in (("z_CB01", ENTRADAS), ("z__N3-01", ("N3-01",))):
                zm = z_comb_bootstrap(out, modelo, idx, ent)
                for rv in rivales_s:
                    d = zm - z_comb_bootstrap(out, rv, idx, ent)
                    d = d[~np.isnan(d)]
                    lo, hi = (np.percentile(d, [2.5, 97.5]) if len(d) else (np.nan, np.nan))
                    filas_b.append({"unidad_id": u, "candidato": candidatos.get(u), "puesto_etapa4": puesto[u],
                                    "modelo": modelo, "columna": etiqueta, "rival": rv,
                                    "ic_bajo": float(lo), "ic_alto": float(hi), "firme": bool(lo > 0)})
    boot = pd.DataFrame(filas_b)
    boot.to_csv(DEST / "bootstrap_top10.csv", index=False)
    bc = boot[boot["candidato"].notna()]
    res["bootstrap"] = {
        f"{m}|{c}": {f"cand_{int(k)}": int(g2["firme"].sum()) for k, g2 in g.groupby("candidato")}
        for (m, c), g in bc.groupby(["modelo", "columna"])}

    # señuelos como referencia: z mediano de cada plantilla en la familia (CB-01)
    med = z.groupby("plantilla")["z_CB01"].median().round(3).to_dict()
    zs = m1.z_senuelos(ENTRADAS)
    zs = zs[zs["unidad_id"].isin(unidades)].copy()
    zs["zc"] = zs[[f"z__{e}" for e in ENTRADAS]].mean(axis=1, skipna=True)
    med["senuelos (mediana de las 50 medianas)"] = float(zs.groupby("plantilla")["zc"].median().median().round(3))
    res["z_mediano_en_familia"] = med
    res["segundos"] = round(time.time() - t0, 1)
    (DEST / "resumen.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    _escribir_md(res, pd.DataFrame(filas_cand), boot, puesto)
    print(json.dumps({k: res[k] for k in ("lecturas", "bootstrap", "fuera_de_escala", "control_copias", "z_mediano_en_familia")},
                     indent=1, ensure_ascii=False, default=str))
    return 0


def _escribir_md(res: dict, cand: pd.DataFrame, boot: pd.DataFrame, puesto: dict) -> None:
    """Resumen legible y PRIVADO (lleva códigos de quipu): salidas/tx02/tx02.md."""
    lin = ["# TX-02: el género con listas coloniales (PRIVADO, no va a git)", ""]
    for clave, s in res["lecturas"].items():
        lin += [f"## {clave}", "", f"Tasa base: {json.dumps(s['tasa_base'], ensure_ascii=False)}",
                f"Grupo: {json.dumps(s['grupo'], ensure_ascii=False)}", "",
                "| cand. | puesto | ficha | z modelo | pct | margen | rango margen | gana a todas | destaca |",
                "|---|---|---|---|---|---|---|---|---|"]
        for _, f in cand[cand["lectura"] == clave].sort_values("candidato").iterrows():
            lin.append(f"| {f['candidato']} | {f['puesto_etapa4']} | {f['unidad_id']} | {f['z_modelo']:.2f} | {f['pct']:.3f} | "
                       f"{f['margen']:.2f} | {f['rango_margen_en_familia']:.2f} | {f['gana_a_todas']} | {f['destaca']} |")
        lin.append("")
    lin += ["## Bootstrap (top 10)", "", boot.to_string(index=False)]
    (DEST / "tx02.md").write_text("\n".join(lin) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
