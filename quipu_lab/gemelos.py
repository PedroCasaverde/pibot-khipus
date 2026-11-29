"""TV-01 «Gemelos reales y sintéticos para el detector de duplicados» (oleada O5; absorbe NV-09).

Mide al detector de duplicados N3-11 (`duplicados.py`), no a la cadena de sumas. Es una métrica del nivel A (diseño §2, «Gemelo
encontrado»): dado un quipu con gemelo, ¿el detector lo pone primero?

**Qué se mide**
* **Gemelos sintéticos** (`plantados.tipo = gemelo`, generados una sola vez con semilla fija y guardados en `salidas/ensayos/`): una
  copia de un quipu real del corpus con ruido (0, 10, 20 y 30 % de las cuerdas dañadas), **o** cortada a la mitad (fragmento del 50 %),
  **o** leída al revés. 100 por nivel de ruido (34, 33 y 33 de cada variante). La meta de la compuerta es el nivel de 10 %.
* **gemelo@1:** fracción de gemelos cuyo mejor candidato del corpus es su quipu original (o un duplicado real conocido de él: si el
  quipu real ya tiene un gemelo real, que el detector lo prefiera no es un error). También se reporta la versión estricta (solo el
  original) y MRR.
* **Controles barajados** (los mismos quipus con los valores en otro orden: `barajar_valores_vacios_fijos`): no deben tener «gemelo» por
  encima del azar. Un grupo A fija el **umbral de marca** (el mayor puntaje que alcanza un barajado) y un grupo B, distinto, mide la
  tasa de falsas marcas con ese umbral (solo informativa: vale ≈ 1/(n + 1) por construcción). «No inventa» se mide con el AUC de gemelos contra barajados. El umbral sale **solo de barajados**, nunca de los pares reales.
* **Pares reales** (`datos.PARES_*`): 8 de duplicado (5 del perfil y 3 del catálogo) y 1 invertido. Se reporta «k de n» con su
  intervalo exacto (Clopper–Pearson al 95 %). Un par queda **primero** si, mirando desde cualquiera de los dos quipus, el otro es el
  primer candidato con puntaje positivo, y se **recupera** si además su puntaje llega al umbral de marca (el de los barajados).

**Cómo podría engañarnos.** Los gemelos sintéticos salen del mismo generador que los estropea (`plantados._gemelo`), así que el ruido
que se mide es el que el generador sabe hacer; los vacíos del gemelo coinciden con los del original (en dos lecturas reales cambian).
Por eso los 9 pares reales se reportan aparte y mandan sobre la cifra sintética cuando se habla de duplicados reales.
"""
from __future__ import annotations

import hashlib
import numpy as np
import pandas as pd
from scipy import stats

from . import datos, nulos, plantados, rutas
from .aleatorio import SplitMix64
from .duplicados import IndiceDuplicados, PARAMETROS, huellas_de, pares_del_corpus

SEMILLA = 20261129            # semilla de la evaluación final (gemelos y controles). El barrido de parámetros usa SEMILLA_BARRIDO: otros gemelos y otros controles
SEMILLA_BARRIDO = 20261127
NIVELES = (0.0, 0.1, 0.2, 0.3)
NIVEL_COMPUERTA = 0.1
UMBRAL_GEMELO1 = 0.80
VARIANTES = ("ruido", "fragmento", "invertido")
# Los gemelos sintéticos: un quipu real, 100 por nivel de ruido. `plantillas_origen` solo existe porque el plan de ensayos recorre plantillas.
def spec_gemelos(semilla: int = SEMILLA) -> dict:
    return {"tipos": ["gemelo"], "niveles_ruido": list(NIVELES), "ensayos": 100, "escalas": [0.5, 2.0],
            "semilla_ensayos": semilla, "plantillas_origen": ["ficha_QU10001"]}


SPEC_GEMELOS = spec_gemelos()
UMBRAL_AUC = 0.90             # «no inventa»: un gemelo (ruido del 10 %) puntúa más que un barajado con probabilidad ≥ 0,90
TAMANOS = {"minima": {"gemelos": 10, "controles": 30}, "mediana": {"gemelos": 50, "controles": 200},
           "completa": {"gemelos": 100, "controles": 1000}}


def intervalo_exacto(k: int, n: int, confianza: float = 0.95) -> tuple[float, float]:
    """Clopper–Pearson (intervalo exacto de una proporción)."""
    if n == 0:
        return (float("nan"), float("nan"))
    a = (1 - confianza) / 2
    lo = 0.0 if k == 0 else float(stats.beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - a, k + 1, n - k))
    return lo, hi


def pares_reales() -> list[dict]:
    """Los pares reales conocidos: 8 de duplicado (uno de ellos es además fragmento) y 1 invertido. En el orden de `datos`."""
    fr = set(datos.PARES_FRAGMENTO)
    filas = [{"a": a, "b": b, "clase": "duplicado", "fragmento": (a, b) in fr, "perfil": (a, b) in set(datos.PARES_DUPLICADOS_PERFIL)}
             for a, b in datos.PARES_DUPLICADOS]
    filas += [{"a": a, "b": b, "clase": "invertido", "fragmento": False, "perfil": False} for a, b in datos.PARES_INVERTIDOS]
    return filas


def _companeros() -> dict[str, set[str]]:
    c: dict[str, set[str]] = {}
    for f in pares_reales():
        c.setdefault(f["a"], set()).add(f["b"])
        c.setdefault(f["b"], set()).add(f["a"])
    return c


def controles_barajados(corpus: list[datos.Quipu], n: int, grupo: str, semilla: int = SEMILLA) -> list[tuple[str, datos.Quipu]]:
    """`n` quipus al azar, cada uno barajado una vez. `grupo` («A» o «B») da dos listas independientes. Salen del **mismo conjunto de
    anfitriones** que los gemelos (`plantados.anfitriones_validos`: elegibles con al menos 30 cuerdas), para que un quipu diminuto no fije
    el umbral (revisión Opus, punto 7)."""
    el = plantados.anfitriones_validos(corpus)
    nulo = nulos.obtener("barajar_valores_vacios_fijos")
    res = []
    for k in range(n):
        rng = SplitMix64(rutas.semilla_para(semilla, "gemelos_control", grupo, k))
        q = el[rng.entero(len(el))]
        res.append((q.codigo_qu, nulo.generar(q, SplitMix64(rng.siguiente()))))
    return res


def _fila(metrica, sub, valor, ic=(None, None), n=0, umbral=None, aprobado=None, idea="TV-01", compuerta="metrica") -> dict:
    return {"idea_id": idea, "metrica": metrica, "subconjunto": sub, "valor": float(valor), "ic_bajo": ic[0], "ic_alto": ic[1],
            "n": int(n), "umbral": umbral, "aprobado": aprobado, "compuerta": compuerta}


def evaluar(corpus: list[datos.Quipu], tamano: str = "completa", parametros: dict | None = None,
            ensayos: list | None = None, semilla: int = SEMILLA) -> dict:
    """Corre toda la evaluación. Devuelve `{"metricas": DataFrame, "gemelos": DataFrame, "reales": DataFrame, "controles": DataFrame,
    "pares_corpus": DataFrame, "umbral": float, "huella": str}`. Es determinista: la misma configuración da la misma huella."""
    tam = TAMANOS[tamano]
    par = {**PARAMETROS, **(parametros or {})}
    ind = IndiceDuplicados.construir(corpus, **par)
    companeros = _companeros()
    por_unidad = {q.unidad_id: q for q in corpus}
    spec = spec_gemelos(semilla)
    if ensayos is None:
        ensayos = plantados.cargar_o_crear(spec, corpus)
    plan = {e["id_ensayo"]: e for e in plantados.plan_ensayos(spec)}

    # --- controles: A fija el umbral, B mide las falsas marcas ------------------------------------------------------------------------
    pa = np.array([ind.mejor_puntaje(q.valor, excluir_qu=c) for c, q in controles_barajados(corpus, tam["controles"], "A", semilla)])
    umbral = float(pa.max()) if len(pa) else 0.0
    ctrl_b = controles_barajados(corpus, tam["controles"], "B", semilla)
    pb = np.array([ind.mejor_puntaje(q.valor, excluir_qu=c) for c, q in ctrl_b])
    tabla_c = pd.DataFrame({"grupo": ["A"] * len(pa) + ["B"] * len(pb), "k": list(range(len(pa))) + list(range(len(pb))),
                            "puntaje_top1": np.concatenate([pa, pb])})

    # --- gemelos sintéticos -----------------------------------------------------------------------------------------------------------------
    filas_g = []
    for p in sorted(ensayos, key=lambda p: p.id_ensayo):
        e = plan[p.id_ensayo]
        if e["numero"] >= tam["gemelos"]:
            continue
        host = por_unidad[p.anfitrion]
        orden = ind.buscar(p.quipu.valor)
        qus = [m.codigo_qu for m in orden]
        buenos = {host.codigo_qu} | companeros.get(host.codigo_qu, set())
        puesto_orig = qus.index(host.codigo_qu) + 1 if host.codigo_qu in qus else 0
        puesto_ok = min([qus.index(x) + 1 for x in buenos if x in qus], default=0)
        top = orden[0] if orden else None
        # Un candidato con puntaje 0 (una huella suelta) no cuenta como encontrado, y los empates en 0 no se resuelven por orden alfabético
        # (revisión Opus, punto 6).
        positivo = bool(top and top.puntaje > 0)
        filas_g.append({"id_ensayo": p.id_ensayo, "unidad_id": p.unidad_id, "anfitrion": p.anfitrion, "variante": p.variante,
                        "nivel_ruido": p.nivel_ruido, "n_cuerdas": p.quipu.n,
                        "n_huellas": len(huellas_de(p.quipu.valor, ind.k, ind.w, ind.min_distintos, ind.vacios)),
                        "puesto_original": puesto_orig, "puesto": puesto_ok, "acierto1": bool(puesto_ok == 1 and positivo),
                        "acierto1_estricto": bool(puesto_orig == 1 and positivo),
                        "puntaje_top1": top.puntaje if top else 0.0, "sentido_top1": top.sentido if top else "",
                        "marcado": bool(positivo and top.puntaje >= umbral and top.codigo_qu in buenos)})
    tg = pd.DataFrame(filas_g)

    # --- pares reales -----------------------------------------------------------------------------------------------------------------------
    qu_a_unidades: dict[str, list[datos.Quipu]] = {}
    for q in corpus:
        qu_a_unidades.setdefault(q.codigo_qu, []).append(q)
    filas_r = []
    for f in pares_reales():
        mejor = {"puesto": 0, "puntaje": 0.0, "sentido": "", "compartidas": 0, "desde": -1, "hasta": -1, "visto_desde": ""}
        for desde, hacia in ((f["a"], f["b"]), (f["b"], f["a"])):
            for q in qu_a_unidades.get(desde, []):
                orden = ind.buscar(q.valor, excluir_qu=desde)
                for i, m in enumerate(orden):
                    if m.codigo_qu == hacia:
                        cand = {"puesto": i + 1, "puntaje": m.puntaje, "sentido": m.sentido, "compartidas": m.compartidas,
                                "desde": m.desde, "hasta": m.hasta, "visto_desde": desde}
                        if mejor["puesto"] == 0 or (cand["puesto"], -cand["puntaje"]) < (mejor["puesto"], -mejor["puntaje"]):
                            mejor = cand
                        break
        # «puesto 1» exige un puntaje positivo: un candidato con puntaje 0 solo está ahí por un empate de huellas sueltas
        filas_r.append({**f, **mejor, "primero": bool(mejor["puesto"] == 1 and mejor["puntaje"] > 0),
                        "recuperado": bool(mejor["puesto"] == 1 and mejor["puntaje"] >= umbral and mejor["puntaje"] > 0)})
    tr = pd.DataFrame(filas_r)

    # --- todos contra todos (candidatos nuevos para revisar a mano) -------------------------------------------------------------------
    conocidos = {tuple(sorted((f["a"], f["b"]))) for f in pares_reales()}
    pc = pd.DataFrame(pares_del_corpus(ind, umbral))
    if len(pc):
        pc["conocido"] = [(r.a, r.b) in conocidos for r in pc.itertuples()]

    # --- métricas -----------------------------------------------------------------------------------------------------------------------------
    m = []
    for nivel in NIVELES:
        g = tg[np.isclose(tg["nivel_ruido"], nivel)]
        if g.empty:
            continue
        k, n = int(g["acierto1"].sum()), len(g)
        ok = (k / n >= UMBRAL_GEMELO1) if np.isclose(nivel, NIVEL_COMPUERTA) else None
        m.append(_fila("gemelo@1", f"sintetico|{nivel:g}|todos", k / n, intervalo_exacto(k, n), n, UMBRAL_GEMELO1 if ok is not None else None, ok))
        k2 = int(g["acierto1_estricto"].sum())
        m.append(_fila("gemelo@1_estricto", f"sintetico|{nivel:g}|todos", k2 / n, intervalo_exacto(k2, n), n))
        m.append(_fila("MRR", f"sintetico|{nivel:g}|todos", float(np.mean([1 / x if x > 0 else 0 for x in g["puesto"]])), n=n))
        m.append(_fila("sensibilidad_marca", f"sintetico|{nivel:g}|todos", float(g["marcado"].mean()), n=n))
        for v in VARIANTES:
            gv = g[g["variante"] == v]
            if len(gv):
                kv = int(gv["acierto1"].sum())
                m.append(_fila("gemelo@1", f"sintetico|{nivel:g}|{v}", kv / len(gv), intervalo_exacto(kv, len(gv)), len(gv)))
    # separación de gemelos y barajados por el puntaje del mejor candidato (AUC de Mann–Whitney), con el nivel de la compuerta
    for nivel in NIVELES:
        gn = tg[np.isclose(tg["nivel_ruido"], nivel)]
        if len(gn) and len(pb):
            u = stats.mannwhitneyu(gn["puntaje_top1"], pb, alternative="greater")
            auc = float(u.statistic / (len(gn) * len(pb)))
            comp = np.isclose(nivel, NIVEL_COMPUERTA)
            m.append(_fila("AUC", f"gemelo vs barajado|{nivel:g}", auc, n=len(gn) + len(pb), umbral=UMBRAL_AUC if comp else None,
                           aprobado=bool(auc >= UMBRAL_AUC) if comp else None))
    kf = int((pb >= umbral).sum()) if len(pb) else 0
    # Solo informativa: como el umbral es el máximo de A y A y B salen del mismo sorteo, vale ≈ 1/(n + 1) sea cual sea el detector
    # (revisión Opus, punto 1). Lo que mide «no inventa» es el AUC y la sensibilidad de marca.
    m.append(_fila("falsas_marcas", "barajado B (umbral del grupo A)", kf / max(1, len(pb)), intervalo_exacto(kf, len(pb)), len(pb)))
    m.append(_fila("umbral_marca", "máximo del grupo A", umbral, n=len(pa)))
    if len(tr):
        for nombre, sel in (("todos", tr), ("duplicado", tr[tr["clase"] == "duplicado"]), ("perfil", tr[tr["perfil"]]),
                            ("invertido", tr[tr["clase"] == "invertido"])):
            k, n = int(sel["recuperado"].sum()), len(sel)
            if n:
                m.append(_fila("pares_reales_k_de_n", nombre, k / n, intervalo_exacto(k, n), n))
                m.append(_fila("pares_reales_k", nombre, k, n=n))
                k1 = int(sel["primero"].sum())
                m.append(_fila("pares_reales_primero_k_de_n", nombre, k1 / n, intervalo_exacto(k1, n), n))
                m.append(_fila("pares_reales_primero_k", nombre, k1, n=n))
    tm = pd.DataFrame(m)
    h = hashlib.sha256()
    for t in (tg, tr, tabla_c, pc, tm):
        h.update(t.to_csv(index=False, float_format="%.10g").encode() if len(t) else b"-")
    return {"n_gemelos_nivel": int(tam["gemelos"]), "n_controles": int(tam["controles"]), "metricas": tm, "gemelos": tg, "reales": tr, "controles": tabla_c, "pares_corpus": pc, "umbral": umbral,
            "huella": h.hexdigest(), "parametros": par}


def veredicto(m: pd.DataFrame) -> tuple[str, str]:
    """('aprobada' o 'no aprobada', razón) de TV-01. Compuerta: gemelo@1 ≥ 0,80 en 100 gemelos sintéticos con ruido del 10 % **y** AUC ≥ 0,90
    entre los gemelos y los barajados por el puntaje de su mejor candidato (eso es «no inventa»: un barajado no tiene gemelo por encima del
    azar). Con menos de 100 gemelos o de 500 controles la corrida es solo de prueba: «calibrada», sin veredicto. Los pares reales se reportan
    «k de n» y no cuentan aquí (son 9); la prueba de N3-11 sobre los 5 pares del perfil la evalúa `herramientas/cerrar_o5.py`."""
    c = m[(m["metrica"] == "gemelo@1") & (m["subconjunto"] == f"sintetico|{NIVEL_COMPUERTA:g}|todos")]
    a = m[(m["metrica"] == "AUC") & (m["subconjunto"] == f"gemelo vs barajado|{NIVEL_COMPUERTA:g}")]
    if c.empty or a.empty:
        return "no aprobada", "sin gemelos sintéticos o sin controles"
    n_g, n_c = int(c["n"].iloc[0]), int(a["n"].iloc[0]) - int(c["n"].iloc[0])
    v, auc = float(c["valor"].iloc[0]), float(a["valor"].iloc[0])
    if n_g < 100 or n_c < 500:
        return "calibrada", f"corrida de prueba ({n_g} gemelos y {n_c} controles): sin veredicto; gemelo@1 = {v:.3f}, AUC = {auc:.3f}"
    if v < UMBRAL_GEMELO1:
        return "no aprobada", f"gemelo@1 = {v:.3f} < {UMBRAL_GEMELO1:g} en los sintéticos con ruido del 10 %"
    if auc < UMBRAL_AUC:
        return "no aprobada", f"AUC gemelo contra barajado = {auc:.3f} < {UMBRAL_AUC:g}"
    return "aprobada", f"gemelo@1 = {v:.3f} ≥ {UMBRAL_GEMELO1:g} (ruido del 10 %) y AUC gemelo contra barajado = {auc:.3f} ≥ {UMBRAL_AUC:g}"
