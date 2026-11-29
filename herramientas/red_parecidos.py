"""Red de parecidos de PiBot (fase 1, solo cálculo). EXPLORATORIO: no cambia el ranking, el top 5 ni la demo.

Arma la red de los 519 khipus (448 del reto y 71 externos del KFG) unidos por el parecido que mide PiBot, busca
familias y prueba con barajadas de etiquetas si las líneas y las familias juntan khipus del mismo lugar más de lo que
daría el azar, o si en cambio los juntan por quien los transcribió.

Entrada: salidas/red/pares.json, de `node demo/red_pares.js` (el parecido de PiBot de cada par en los dos sentidos,
con las funciones de demo/pibot.js).

Pasos:
1. Similitud del par = promedio de los dos sentidos que existen (si solo existe uno, ese; ver demo/red_pares.js).
2. Vecinos más cercanos: cada khipu se une a sus K_VECINOS = 5 más parecidos, solo si la similitud es de al menos
   UMBRAL = 50 (el mismo corte de «Parecido» de PiBot: de 50 a 74 «parecido», 75 o más «posible variante»). Con
   empate, gana el que va antes en la lista (448 del reto y luego los 71 externos). Una línea por par, sin lazos.
3. Familias: comunidades de Louvain (networkx.community.louvain_communities, peso = similitud, semilla 20261128),
   numeradas de la más grande a la más chica. Un khipu sin líneas («suelto») no tiene familia.
4. Posiciones: networkx.spring_layout (peso = similitud / 100, semilla 20261128), llevadas a 0–1 con la misma escala
   en los dos ejes (la forma del mapa no se deforma).
5. Control (BARAJADAS = 2000 barajadas de la etiqueta entre los khipus que la tienen; las líneas no cambian):
   la proporción de líneas que unen khipus con la misma región (regla region() de herramientas/vf01.py), el mismo sitio
   (procedencia normalizada), el mismo museo, el mismo prefijo de alias (quien transcribió: AS = Ascher, UR = Urton…)
   y la misma fuente (reto o KFG); p = (1 + barajadas con proporción ≥ la observada) / (1 + barajadas). Además, las
   mismas pruebas barajando solo dentro de cada transcriptor, región o tamaño, y la pureza de las familias de 5 o más.

Salidas (fuera de git: llevan códigos): demo/datos/datos-red.json y demo/datos/datos-red.js (window.DATOS_RED).

Uso (desde la raíz):  .venv/Scripts/python.exe -I herramientas/red_parecidos.py [--barajadas 2000]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import networkx as nx
import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from herramientas.vf01 import region as region_vf01  # noqa: E402  (la misma regla del filtro por región de VF-01)

PARES = RAIZ / "salidas" / "red" / "pares.json"
DESTINO = RAIZ / "demo" / "datos"
K_VECINOS = 5
UMBRAL = 50.0
SEMILLA = 20261128
BARAJADAS = 2000
MIN_FAMILIA = 5
ITERACIONES_MAPA = 200

# --- Etiquetas ------------------------------------------------------------------------------------------------------
# Procedencias que no nombran un lugar: «sin dato» (si no, region() de vf01 las cuenta como «otra»: «Unknown» es un texto).
NO_LUGAR = {
    "unknown", "unknown not from gaffron collections", "peru", "aankoop", "donation from the collection belli",
    "gift of john wise", "thomas harper goodspeed", "eduard gaffron estate",
    "probably collected by jane stanford and donated to the stanford museum before 1905",
}
# Zonas amplias: tienen región, pero no son un sitio.
ZONA_AMPLIA = {"south peru", "southern coast peru", "costa sur", "probably central coast late period", "near lima",
               "likely near lima"}
# El mismo sitio escrito de otra forma (solo variantes que nombran el mismo lugar; lo demás queda como está escrito).
MISMO_SITIO = {
    "peru fundort pachacmac": "pachacamac",
    "armatambo huaca san pedro": "armatambo", "huaca san pedro armatambo": "armatambo",
    "armatambo lima central coast": "armatambo",
    "ica coast of peru": "ica",
    "costa central huacho": "huacho",
    "hda huando chancay": "huando", "huando chancay peru gaffron collection": "huando",
    "purported to have been discovered in a burial at the coastal site of ancon near lima peru": "ancon",
}
# El mismo museo con el nombre del KFG y el del reto (se compara la primera parte del nombre, antes de la coma).
MISMO_MUSEO = {
    "museo temple radicati": "biblioteca museo temple radicati",
    "museo central banco central de reserva": "banco central de reserva del peru",
    "proyecto arqueologico incahuasi": "complejo arqueologico inkawasi",
    "phoebe hearst museum of anthropology": "phoebe a hearst museum of anthropology",
    "anna maria soldi": "ana maria soldi",
}
SIN_MUSEO = {"", "unknown"}


def normalizar(texto) -> str:
    """Minúsculas, sin tildes, sin signos y con un solo espacio."""
    t = unicodedata.normalize("NFKD", str(texto))
    t = "".join(c for c in t if not unicodedata.combining(c)).lower()
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def procedencia_con_lugar(proc):
    """El texto de procedencia, o None si no nombra un lugar."""
    if proc is None:
        return None
    n = normalizar(proc)
    return None if not n or n in NO_LUGAR else proc


def region_de(proc):
    """Lima, Ica u otra con la regla region() de vf01; None = sin dato."""
    r = region_vf01(procedencia_con_lugar(proc))
    return None if r == "sin dato" else r


def sitio_de(proc):
    """El sitio: la procedencia normalizada (None si no nombra un lugar o es una zona amplia)."""
    p = procedencia_con_lugar(proc)
    if p is None:
        return None
    n = normalizar(p)
    if n in ZONA_AMPLIA:
        return None
    return MISMO_SITIO.get(n, n)


def museo_de(museo):
    """El museo: la primera parte del nombre normalizada (en «Private collection, X», X)."""
    if museo is None:
        return None
    partes = [normalizar(x) for x in str(museo).split(",")]
    t = partes[0]
    if t == "private collection" and len(partes) > 1:
        t = partes[1]
    if t in SIN_MUSEO:
        return None
    return MISMO_MUSEO.get(t, t)


def transcriptor_de(alias):
    """El prefijo del alias (AS, UR, PE…), en mayúsculas; None si no hay alias."""
    m = re.match(r"[A-Za-z]+", alias or "")
    return m.group(0).upper() if m else None


def nombres_visibles(claves: list, originales: list) -> dict:
    """Para cada clave, el texto original más frecuente entre los khipus que la tienen (para mostrar)."""
    por = defaultdict(Counter)
    for c, o in zip(claves, originales):
        if c is not None and o is not None:
            por[c][o] += 1
    return {c: sorted(cnt.items(), key=lambda x: (-x[1], x[0]))[0][0] for c, cnt in por.items()}


# --- La red ---------------------------------------------------------------------------------------------------------
def similitud_simetrica(total) -> np.ndarray:
    """De la matriz dirigida aplanada (fila = entrada, columna = candidato; None = no existe) a la similitud del par:
    el promedio de los dos sentidos que existen. La diagonal queda en NaN."""
    T = np.array([np.nan if x is None else x for x in total], dtype=float)
    n = int(round(np.sqrt(T.size)))
    if n * n != T.size:
        raise ValueError("la matriz no es cuadrada")
    T = T.reshape(n, n)
    U = T.T
    S = np.where(np.isnan(T), U, np.where(np.isnan(U), T, (T + U) / 2))
    np.fill_diagonal(S, np.nan)
    return S


def grafo_vecinos(S: np.ndarray, k: int = K_VECINOS, umbral: float = UMBRAL) -> nx.Graph:
    """Cada nodo se une a sus k más parecidos si la similitud es ≥ umbral (empate: el de menor índice)."""
    n = S.shape[0]
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for a in range(n):
        fila = S[a]
        cand = [b for b in range(n) if b != a and not np.isnan(fila[b])]
        cand.sort(key=lambda b: (-fila[b], b))
        for b in cand[:k]:
            if fila[b] >= umbral:
                G.add_edge(a, b, s=float(fila[b]), w=float(fila[b]) / 100.0)
    return G


def familias_de(G: nx.Graph, semilla: int = SEMILLA) -> list[list[int]]:
    """Comunidades de Louvain (peso = similitud), de la más grande a la más chica, sin los nodos sueltos."""
    com = nx.community.louvain_communities(G, weight="s", seed=semilla)
    com = [sorted(c) for c in com if not (len(c) == 1 and G.degree(next(iter(c))) == 0)]
    com.sort(key=lambda c: (-len(c), c[0]))
    return com


def posiciones(G: nx.Graph, semilla: int = SEMILLA, iteraciones: int = ITERACIONES_MAPA) -> np.ndarray:
    """spring_layout con peso = similitud / 100, llevado a 0–1 con la misma escala en x e y (y centrado)."""
    pos = nx.spring_layout(G, weight="w", seed=semilla, iterations=iteraciones)
    P = np.array([pos[i] for i in range(G.number_of_nodes())], dtype=float)
    P -= P.min(axis=0)
    escala = float(P.max()) or 1.0
    P /= escala
    P += (1.0 - P.max(axis=0)) / 2.0
    return P


# --- El control -----------------------------------------------------------------------------------------------------
def _codigos(etiquetas: list) -> tuple[np.ndarray, list]:
    cats = sorted({e for e in etiquetas if e is not None})
    pos = {c: i for i, c in enumerate(cats)}
    return np.array([-1 if e is None else pos[e] for e in etiquetas], dtype=int), cats


def _bloques(idx: np.ndarray, estratos) -> list[np.ndarray]:
    if estratos is None:
        return [idx]
    d = defaultdict(list)
    for i in idx:
        d["(sin dato)" if estratos[i] is None else estratos[i]].append(i)
    return [np.array(v, dtype=int) for v in d.values() if len(v) > 1]


def homofilia(aristas, etiquetas: list, barajadas: int = BARAJADAS, semilla: int = SEMILLA, estratos=None,
              categorias_max: int = 6) -> dict:
    """Proporción de líneas (entre khipus con etiqueta) que unen dos khipus con la misma etiqueta, frente a barajar la
    etiqueta entre los khipus que la tienen (o solo dentro de cada estrato). p de una cola (más homofilia que el azar)."""
    E = np.asarray(aristas, dtype=int).reshape(-1, 2)
    cod, cats = _codigos(etiquetas)
    usar = (cod[E[:, 0]] >= 0) & (cod[E[:, 1]] >= 0)
    A, B = E[usar, 0], E[usar, 1]
    m = len(A)
    idx = np.flatnonzero(cod >= 0)
    bloques = _bloques(idx, estratos)
    rng = np.random.default_rng(semilla)

    def medir(c):
        igual = c[A] == c[B]
        return (float(igual.mean()) if m else float("nan")), np.bincount(c[A][igual], minlength=len(cats))

    obs, obs_cat = medir(cod)
    nulo = np.empty(barajadas)
    nulo_cat = np.empty((barajadas, len(cats)))
    c = cod.copy()
    for r in range(barajadas):
        for bl in bloques:
            c[bl] = cod[rng.permutation(bl)]
        nulo[r], nulo_cat[r] = medir(c)
    media = float(nulo.mean())
    out = {
        "khipus_con_etiqueta": int(len(idx)), "etiquetas_distintas": len(cats), "lineas_consideradas": int(m),
        "lineas_misma_etiqueta": int(round(obs * m)) if m else 0,
        "observada": round(obs, 4), "azar_media": round(media, 4),
        "azar_intervalo_95": [round(float(np.quantile(nulo, 0.025)), 4), round(float(np.quantile(nulo, 0.975)), 4)],
        "razon": round(obs / media, 3) if media > 0 else None,
        "p": round(float((1 + np.sum(nulo >= obs - 1e-12)) / (1 + barajadas)), 5),
    }
    orden = np.argsort(-obs_cat, kind="stable")[:categorias_max]
    out["por_etiqueta"] = [
        {"etiqueta": cats[j], "khipus": int(np.sum(cod == j)), "lineas": int(obs_cat[j]),
         "azar": round(float(nulo_cat[:, j].mean()), 2),
         "p": round(float((1 + np.sum(nulo_cat[:, j] >= obs_cat[j])) / (1 + barajadas)), 5)}
        for j in orden if obs_cat[j] > 0 or len(cats) <= categorias_max]
    return out


def pureza(familias: list[list[int]], etiquetas: list, barajadas: int = BARAJADAS, semilla: int = SEMILLA,
           minimo: int = MIN_FAMILIA) -> dict:
    """Pureza de las familias de `minimo` o más: entre los miembros con etiqueta (al menos 2), la parte que tiene la
    etiqueta más frecuente, promediada con peso = miembros con etiqueta. Frente a barajar la etiqueta entre todos."""
    cod, cats = _codigos(etiquetas)
    grandes = [np.array(f, dtype=int) for f in familias if len(f) >= minimo]
    idx = np.flatnonzero(cod >= 0)
    rng = np.random.default_rng(semilla)

    def medir(c):
        top = tot = 0
        for f in grandes:
            v = c[f]
            v = v[v >= 0]
            if len(v) >= 2:
                top += int(np.bincount(v).max())
                tot += len(v)
        return top / tot if tot else float("nan"), tot

    obs, tot = medir(cod)
    nulo = np.empty(barajadas)
    c = cod.copy()
    for r in range(barajadas):
        c[idx] = cod[rng.permutation(idx)]
        nulo[r] = medir(c)[0]
    return {"familias": len(grandes), "khipus_con_etiqueta_en_ellas": int(tot), "observada": round(obs, 4),
            "azar_media": round(float(nulo.mean()), 4),
            "p": round(float((1 + np.sum(nulo >= obs - 1e-12)) / (1 + barajadas)), 5)}


def mas_frecuente(miembros, etiquetas, visibles=None):
    """(etiqueta más frecuente, su parte entre los miembros con etiqueta, cuántos tienen etiqueta)."""
    vals = [etiquetas[i] for i in miembros if etiquetas[i] is not None]
    if not vals:
        return None, None, 0
    top, k = sorted(Counter(vals).items(), key=lambda x: (-x[1], x[0]))[0]
    return (visibles or {}).get(top, top), round(k / len(vals), 3), len(vals)


def q_bh(ps: list) -> list:
    """q de Benjamini–Hochberg para una lista de p (mismo orden)."""
    p = np.asarray(ps, dtype=float)
    m = len(p)
    orden = np.argsort(p)
    q = p[orden] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(m)
    out[orden] = np.minimum(q, 1.0)
    return [round(float(x), 5) for x in out]


def spearman(x, y) -> float:
    """Correlación de Spearman (rangos con empates promediados)."""
    def rangos(v):
        v = np.asarray(v, dtype=float)
        o = np.argsort(v, kind="mergesort")
        r = np.empty(len(v))
        r[o] = np.arange(1, len(v) + 1)
        for val in np.unique(v):
            k = v == val
            r[k] = r[k].mean()
        return r
    return float(np.corrcoef(rangos(x), rangos(y))[0, 1])


def tamano_de(n_cuerdas: list) -> list:
    """Quintiles del número de cuerdas (para barajar solo entre khipus de tamaño parecido)."""
    cortes = np.quantile(np.asarray(n_cuerdas, dtype=float), [0.2, 0.4, 0.6, 0.8])
    return [f"q{int(np.searchsorted(cortes, x, side='right')) + 1}" for x in n_cuerdas]


# --- Principal ------------------------------------------------------------------------------------------------------
def armar(pares: dict, barajadas: int = BARAJADAS) -> dict:
    t0 = time.perf_counter()
    nodos = pares["nodos"]
    n = len(nodos)
    S = similitud_simetrica(pares["total"])
    G = grafo_vecinos(S)
    if nx.number_of_selfloops(G):
        raise AssertionError("la red tiene lazos")
    fam = familias_de(G)
    familia = [None] * n
    for j, f in enumerate(fam, start=1):
        for i in f:
            familia[i] = j
    P = posiciones(G)

    # Etiquetas
    externo = [bool(x["externo"]) for x in nodos]
    region = [region_de(x["procedencia"]) for x in nodos]
    # Sensibilidad: region() tal cual sobre el texto («Unknown» = «otra»); «sin dato» sigue siendo falta de dato
    region_literal = [None if r == "sin dato" else r for r in (region_vf01(x["procedencia"]) for x in nodos)]
    sitio = [sitio_de(x["procedencia"]) for x in nodos]
    museo = [museo_de(x["museo"]) for x in nodos]
    transcriptor = [transcriptor_de(x["alias"]) for x in nodos]
    fuente = ["KFG" if e else "reto" for e in externo]
    tamano = tamano_de([x["n_cuerdas"] for x in nodos])
    vis_sitio = nombres_visibles(sitio, [x["procedencia"] for x in nodos])
    vis_museo = nombres_visibles(museo, [None if x["museo"] is None else str(x["museo"]).split(",")[0].strip()
                                         for x in nodos])
    for ent in (vis_museo,):  # «Private collection, X»: se muestra X
        for k, v in list(ent.items()):
            if normalizar(v) == "private collection":
                ent[k] = k.title()
    estr_tr = [f"{f}:{t or '-'}" for f, t in zip(fuente, transcriptor)]
    estr_reg = [f"{f}:{r or 'sin dato'}" for f, r in zip(fuente, region)]

    aristas = np.array(sorted((min(a, b), max(a, b)) for a, b in G.edges()), dtype=int).reshape(-1, 2)
    h = lambda et, **kw: homofilia(aristas, et, barajadas=barajadas, **kw)  # noqa: E731
    vis = lambda d, vs: [dict(x, etiqueta=vs.get(x["etiqueta"], x["etiqueta"])) for x in d]  # noqa: E731
    control = {
        "barajadas": barajadas, "semilla": SEMILLA,
        "como_leer": "observada = proporción de líneas (entre khipus que tienen la etiqueta) que unen dos khipus con la "
                     "misma etiqueta; azar_media = lo mismo con la etiqueta barajada entre esos khipus; p = parte de las "
                     "barajadas que llegan a la observada. p chico = la red junta esa etiqueta más que el azar. "
                     "Exploratorio: no cambia el top 5.",
        "homofilia": {
            "region": h(region), "sitio": h(sitio), "museo": h(museo), "transcriptor": h(transcriptor), "fuente": h(fuente),
        },
        "barajando_dentro_de": {
            "region_dentro_de_cada_transcriptor": h(region, estratos=estr_tr),
            "sitio_dentro_de_cada_transcriptor": h(sitio, estratos=estr_tr),
            "museo_dentro_de_cada_transcriptor": h(museo, estratos=estr_tr),
            "transcriptor_dentro_de_cada_region": h(transcriptor, estratos=estr_reg),
            "region_dentro_de_cada_tamano": h(region, estratos=tamano),
            "transcriptor_dentro_de_cada_tamano": h(transcriptor, estratos=tamano),
        },
        "pureza_familias": {
            "minimo_de_khipus": MIN_FAMILIA,
            "region": pureza(fam, region, barajadas), "sitio": pureza(fam, sitio, barajadas),
            "museo": pureza(fam, museo, barajadas), "transcriptor": pureza(fam, transcriptor, barajadas),
        },
        "base": {
            "region": {k: round(v / sum(1 for r in region if r), 3) for k, v in Counter(r for r in region if r).items()},
            "transcriptor": {k: round(v / sum(1 for t in transcriptor if t), 3)
                             for k, v in Counter(t for t in transcriptor if t).most_common(6)},
        },
        "region_regla_literal": h(region_literal),
    }
    for clave in ("sitio", "museo"):
        vs = vis_sitio if clave == "sitio" else vis_museo
        control["homofilia"][clave]["por_etiqueta"] = vis(control["homofilia"][clave]["por_etiqueta"], vs)
    # Varias pruebas a la vez: q de BH sobre las 9 principales (5 de líneas y 4 de pureza)
    principales = [control["homofilia"][k] for k in control["homofilia"]] + \
        [v for v in control["pureza_familias"].values() if isinstance(v, dict)]
    for prueba, q in zip(principales, q_bh([x["p"] for x in principales])):
        prueba["q_bh_9_pruebas"] = q

    familias = []
    for j, f in enumerate(fam, start=1):
        rt, rf, rn = mas_frecuente(f, region)
        st, sf, sn = mas_frecuente(f, sitio, vis_sitio)
        mt, mf, mn = mas_frecuente(f, museo, vis_museo)
        tt, tf, tn = mas_frecuente(f, transcriptor)
        familias.append({"id": j, "n": len(f), "region_top": rt, "region_frac": rf, "n_con_region": rn,
                         "sitio_top": st, "sitio_frac": sf, "n_con_sitio": sn, "museo_top": mt, "museo_frac": mf,
                         "transcriptor_top": tt, "transcriptor_frac": tf, "externos": sum(externo[i] for i in f),
                         "top5": sorted(nodos[i]["top5"] for i in f if nodos[i]["top5"] is not None)})

    # Descripción de la red
    tri = S[np.triu_indices(n, 1)]
    tri = tri[~np.isnan(tri)]
    grados = np.array([G.degree(i) for i in range(n)])
    comp = sorted((len(c) for c in nx.connected_components(G) if len(c) > 1), reverse=True)
    N = n

    def comp_media(nombre):
        M = np.array([np.nan if x is None else x for x in pares[nombre]], dtype=float).reshape(N, N)
        v = [np.nanmean([M[a, b], M[b, a]]) if not (np.isnan(M[a, b]) and np.isnan(M[b, a])) else np.nan
             for a, b in aristas]
        v = np.array(v, dtype=float)
        return round(float(np.nanmean(v)), 1), int(np.sum(~np.isnan(v))), round(float(np.nanmean(M)), 1)

    solo_una = [sum(bool(x["entrada"][c]) for c in ("sumas", "prop", "grup")) <= 1 for x in nodos]
    tipo = Counter("KFG–KFG" if externo[a] and externo[b] else "reto–KFG" if externo[a] or externo[b] else "reto–reto"
                   for a, b in aristas)
    meta = {
        "generado_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "exploratorio": "No cambia el ranking, el top 5 ni ningún resultado del reto.",
        "n": n, "n_reto": int(n - sum(externo)), "n_externos": int(sum(externo)),
        "k_vecinos": K_VECINOS, "umbral": UMBRAL, "semilla": SEMILLA,
        "regla": f"cada khipu se une a sus {K_VECINOS} más parecidos si la similitud (promedio de los dos sentidos) "
                 f"es ≥ {UMBRAL:g}; familias de Louvain (peso = similitud); mapa spring_layout (peso = similitud/100)",
        "aristas": int(G.number_of_edges()), "familias": len(fam),
        "familias_de_5_o_mas": sum(1 for f in fam if len(f) >= MIN_FAMILIA),
        "sueltos": int(np.sum(grados == 0)), "sueltos_reto": int(sum(1 for i in range(n) if grados[i] == 0 and not externo[i])),
        "grado_medio": round(float(grados.mean()), 2), "grado_maximo": int(grados.max()),
        "componentes": len(comp), "componente_mayor": comp[0] if comp else 0,
        "modularidad": round(float(nx.community.modularity(G, [set(f) for f in fam] + [{i} for i in range(n) if grados[i] == 0],
                                                            weight="s")), 4),
        "pares": {"con_similitud": int(tri.size), "de_50_o_mas": int(np.sum(tri >= 50)), "de_75_o_mas": int(np.sum(tri >= 75)),
                  "mediana": round(float(np.median(tri)), 1)},
        "lineas_por_tipo": dict(tipo),
        "lineas_con_un_khipu_de_una_sola_comparacion": int(sum(1 for a, b in aristas if solo_una[a] or solo_una[b])),
        "khipus_de_una_sola_comparacion": int(sum(solo_una)),
        "media_en_las_lineas": {c: comp_media(c)[0] for c in ("sumas", "prop", "grup")},
        "lineas_con_cada_comparacion": {c: comp_media(c)[1] for c in ("sumas", "prop", "grup")},
        "media_en_todos_los_pares_dirigidos": {c: comp_media(c)[2] for c in ("sumas", "prop", "grup")},
        "grado_vs_cuerdas_spearman": round(spearman(grados, [x["n_cuerdas"] for x in nodos]), 3),
        "cuerdas_mediana": float(np.median([x["n_cuerdas"] for x in nodos])),
        "cuerdas_mediana_10_mas_conectados": float(np.median([nodos[i]["n_cuerdas"]
                                                              for i in np.argsort(-grados, kind="stable")[:10]])),
        "region_cambiada_a_sin_dato": int(sum(1 for a, b in zip(region, region_literal) if a is None and b is not None)),
        "tiempo_pares_ms": pares["meta"].get("tiempo_ms"), "us_por_par": pares["meta"].get("us_por_par"),
        "huellas_sha256": pares["meta"].get("huellas_sha256"),
        "pares_generado_utc": pares["meta"].get("generado_utc"),
    }
    salida_nodos = [{
        "id": x["id"], "x": round(float(P[i, 0]), 4), "y": round(float(P[i, 1]), 4), "familia": familia[i],
        "region": region[i], "sitio": vis_sitio.get(sitio[i]) if sitio[i] else None,
        "museo": vis_museo.get(museo[i]) if museo[i] else None, "n_cuerdas": x["n_cuerdas"], "top5": x["top5"],
        "externo": externo[i], "grado": int(grados[i]), "transcriptor": transcriptor[i],
    } for i, x in enumerate(nodos)]
    salida_aristas = [{"a": nodos[a]["id"], "b": nodos[b]["id"], "s": round(float(S[a, b]), 2)} for a, b in aristas]
    meta["tiempo_red_s"] = round(time.perf_counter() - t0, 1)
    return {"meta": meta, "nodos": salida_nodos, "aristas": salida_aristas, "familias": familias, "control": control}


def escribir(datos: dict, destino: Path = DESTINO) -> None:
    destino.mkdir(parents=True, exist_ok=True)
    texto = json.dumps(datos, ensure_ascii=False, separators=(",", ":"))
    (destino / "datos-red.json").write_text(texto, encoding="utf-8")
    (destino / "datos-red.js").write_text(
        "// Generado por herramientas/red_parecidos.py. No editar a mano (fuera de git: lleva códigos).\n"
        f"window.DATOS_RED = {texto};\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--barajadas", type=int, default=BARAJADAS)
    ap.add_argument("--pares", type=Path, default=PARES)
    a = ap.parse_args(argv)
    if not a.pares.exists():
        print(f"Falta {a.pares}: corre antes  node demo/red_pares.js")
        return 1
    pares = json.loads(a.pares.read_text(encoding="utf-8"))
    datos = armar(pares, a.barajadas)
    escribir(datos)
    m, c = datos["meta"], datos["control"]
    print(f"{m['n']} khipus, {m['aristas']} líneas, {m['familias']} familias ({m['familias_de_5_o_mas']} de 5 o más), "
          f"{m['sueltos']} sueltos; modularidad {m['modularidad']}; {m['tiempo_red_s']} s.")
    for k, v in c["homofilia"].items():
        print(f"  misma {k:13s}: {v['observada']:.3f} (azar {v['azar_media']:.3f}, x{v['razon']}) p = {v['p']}  "
              f"[{v['lineas_consideradas']} líneas, {v['khipus_con_etiqueta']} khipus]")
    for k, v in c["barajando_dentro_de"].items():
        print(f"  {k:38s}: {v['observada']:.3f} (azar {v['azar_media']:.3f}, x{v['razon']}) p = {v['p']}")
    for k, v in c["pureza_familias"].items():
        if isinstance(v, dict):
            print(f"  pureza {k:13s}: {v['observada']:.3f} (azar {v['azar_media']:.3f}) p = {v['p']}")
    print(f"Escrito: {DESTINO.relative_to(RAIZ)}/datos-red.json y .js")
    return 0


if __name__ == "__main__":
    sys.exit(main())
