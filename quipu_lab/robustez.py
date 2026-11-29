"""Etapa 5: robustez del ranking de CB-01 (nivel C). Piezas puras y el trabajador que puntúa un quipu.

Qué hace (hipótesis en una frase): un candidato del top 5 de la combinación CB-01 solo es un hallazgo si sigue arriba cuando
se cambia todo lo razonable (tolerancia, nulo, plantilla, parámetros, semilla, lectura, cuerdas sin nudos) y cuando se perturba
la medición (ruido de ±1 nudo y vacíos) o se quita una cuerda.

Cómo se calcula (igual que la etapa 4, con menos barajadas): para cada ficha elegible y cada entrada (N3-01, N0-02, N1-24) se
puntúa la lectura real (la mejor de las dos direcciones) y B barajadas con las mismas semillas del motor
(`nulos.semillas_barajadas(semilla, clave, 0, B)`), de modo que las primeras B barajadas son las primeras B de la corrida de la etapa 4.
Se saca p = (n_≥ + 1) / (B + 1) y z = (real − media nula) / desviación nula. La combinación es la de Cauchy con los p acotados
en [1e-15, 1 − 1/1001] (`combinar.cauchy_p`); el puntaje de orden es −log10 p_comb + 1e-6 · z̄ (z cortado en ±8), como en la etapa 4.

Cómo podría engañarnos: con B = 200 a 500 el p tiene piso 1/(B + 1) y muchas fichas empatan en él; el orden entre ellas lo
da z̄, que es más ruidoso. Por eso el orden por p y el orden por z se reportan los dos. Una configuración que cambia el corpus
(`ampliado`, `dariodemh`) pierde las fichas que no existen en él: se dice cuáles.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
import pandas as pd

from . import combinar, datos, detectores, ejecutar, nulos, plantillas, rutas
from .combinar import DESEMPATE, P_MAX, TOPE_Z

SEMILLA = 20261128
SEMILLAS_EXTRA = (20261201, 20261202, 20261203, 20261204)   # fijadas antes de correr (preregistro etapa_5)
ENTRADAS = ("N3-01", "N0-02", "N1-24")
DETECTOR = {"N3-01": ("cadena_con_huecos", {}), "N0-02": ("cadena_ordenada", {}),
            "N1-24": ("bordes_grupo", {"estadistico": "contraste"})}
NULO_BASE = nulos.NULO_BASE
PLANTILLAS = ("ficha_QU10001", "papel_1549")
DESV_MIN = ejecutar.DESV_MIN
PESOS_PRINCIPAL = (1.0, 1.0)     # (N0-02, N1-24); el núcleo N3-01 pesa 1


# ---------------------------------------------------------------------------------------------------------
# Componente: una entrada con una configuración completa de lo que cambia su puntaje
# ---------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Comp:
    entrada: str
    tol: str = "intervalo"
    nulo: str = NULO_BASE          # N1-24 usa siempre su nulo propio (el parámetro `nulo` no lo cambia, como en la etapa 4)
    params: tuple = ()             # pares (nombre, valor) que reemplazan los del detector
    corpus: str = "oficial"
    semilla: int = SEMILLA
    nudos: str = "vacio"           # vacio (principal) | cero (nunca principal) | rango

    def clave(self) -> str:
        t = json.dumps([self.entrada, self.tol, self.nulo, list(self.params), self.corpus, self.semilla, self.nudos])
        return hashlib.sha1(t.encode()).hexdigest()[:12]

    def nombre_corto(self) -> str:
        extra = ",".join(f"{k}={v}" for k, v in self.params)
        return f"{self.entrada}|{self.tol}|{self.nulo}|{extra}|{self.corpus}|{self.semilla}|{self.nudos}"


def _norm_params(d: dict | None) -> tuple:
    return tuple(sorted((d or {}).items()))


# ---------------------------------------------------------------------------------------------------------
# Datos: corpus, máscara de cuerdas sin nudos
# ---------------------------------------------------------------------------------------------------------

@lru_cache(maxsize=8)
def corpus_ordenado(nombre: str) -> tuple[datos.Quipu, ...]:
    return tuple(sorted(datos.cargar_quipus(nombre), key=lambda q: (q.codigo_qu, q.codigo_kh)))


@lru_cache(maxsize=8)
def _multificha(nombre: str) -> frozenset:
    return frozenset(c for c, n in ejecutar._contar_fichas(list(corpus_ordenado(nombre))).items() if n > 1)


def clave_de(q: datos.Quipu, corpus: str) -> str:
    return ejecutar.clave_semilla(q, set(_multificha(corpus)))


@lru_cache(maxsize=8)
def mascaras_sin_nudos(nombre: str) -> dict:
    """unidad_id → bool por cuerda (en el orden de `orden`) de las cuerdas «sin nudos registrados»."""
    if nombre == "oficial":
        t = datos.leer_limpios()
    else:
        t = datos._leer_tabla_externa(datos.TABLAS_CORPUS[nombre], None, nombre)
    t = t.sort_values(["codigo_qu", "codigo_kh", "orden"], kind="mergesort")
    return {f"{qu}/{kh}": (g["estado_valor"].to_numpy() == "sin_nudos_registrados")
            for (qu, kh), g in t.groupby(["codigo_qu", "codigo_kh"], sort=True)}


def aplicar_nudos(q: datos.Quipu, mascara: np.ndarray, modo: str) -> datos.Quipu:
    """NV-07: las cuerdas sin nudos como vacío (principal, rango [0, U] como el resto de los vacíos), como cero (valor 0 exacto;
    nunca es la principal) o como rango acotado [0, mediana de los valores del quipu] (vacío, pero con un tope más bajo)."""
    if modo == "vacio" or not mascara.any():
        return q
    if len(mascara) != q.n:
        raise ValueError("la máscara no calza con el quipu")
    if modo == "cero":
        v = q.valor.copy()
        v[mascara] = 0.0
        return q.con_valores(v)
    if modo == "rango":
        conocidos = q.valor[~np.isnan(q.valor)]
        tope = float(np.median(conocidos)) if len(conocidos) else 0.0
        vmax = q.vmax.copy()
        vmax[mascara] = np.minimum(vmax[mascara], tope)
        vmin = np.minimum(q.vmin, vmax)
        return replace(q, vmax=vmax, vmin=vmin)
    raise ValueError(f"modo de nudos desconocido: {modo}")


# ---------------------------------------------------------------------------------------------------------
# Perturbaciones
# ---------------------------------------------------------------------------------------------------------

def con_ruido(q: datos.Quipu, rng: np.random.Generator, p_nudo: float = 0.05, p_vacio: float = 0.05) -> datos.Quipu:
    """Ruido de medición bajo: a cada cuerda con valor, con probabilidad `p_nudo` se le suma o resta 1 nudo (al azar, sin bajar de 1)
    y con probabilidad `p_vacio` queda vacía. No se remuestrean cuerdas (rompería el orden). Las vacías no cambian."""
    v = q.valor.copy()
    u = rng.random(q.n)
    signo = np.where(rng.random(q.n) < 0.5, -1.0, 1.0)
    con = ~np.isnan(v)
    cambia = con & (u < p_nudo)
    v[cambia] = np.maximum(v[cambia] + signo[cambia], 1.0)
    v[con & (u >= p_nudo) & (u < p_nudo + p_vacio)] = np.nan
    return q.con_valores(v)


def sin_cuerda(q: datos.Quipu, i: int) -> datos.Quipu:
    """El quipu sin la cuerda `i` (0-basado). Las fronteras entre la anterior y la siguiente se funden (hay frontera si había alguna)."""
    n = q.n
    if not 0 <= i < n:
        raise IndexError(i)
    keep = np.arange(n) != i

    def por_cuerda(a):
        return np.asarray(a)[keep]

    def por_frontera(f):
        f = np.asarray(f)
        return np.concatenate([f[:i], [f[i] | f[i + 1]], f[i + 2:]])

    extra = {}
    for k, a in q.extra.items():
        a = np.asarray(a)
        extra[k] = por_cuerda(a) if len(a) == n else por_frontera(a) if len(a) == n + 1 else a
    return replace(q, valor=por_cuerda(q.valor), vmin=por_cuerda(q.vmin), vmax=por_cuerda(q.vmax),
                   frontera_color=por_frontera(q.frontera_color), frontera_grupo=por_frontera(q.frontera_grupo),
                   color_canon=por_cuerda(q.color_canon), grupo_ordinal=por_cuerda(q.grupo_ordinal),
                   grupo_inicio_cm=por_cuerda(q.grupo_inicio_cm), longitud_cm=por_cuerda(q.longitud_cm),
                   posicion=por_cuerda(q.posicion), extra=extra)


# ---------------------------------------------------------------------------------------------------------
# Puntuar un quipu con un componente
# ---------------------------------------------------------------------------------------------------------

_DET: dict = {}


def detector_de(c: Comp):
    k = (c.entrada, c.tol, c.params)
    if k not in _DET:
        nombre, base = DETECTOR[c.entrada]
        par = {**base, **dict(c.params)}
        tol, pct = ("relativa", 0.05) if c.tol == "relativa_5pct" else (c.tol, 0.05)
        _DET[k] = detectores.obtener(nombre, par, tolerancia=tol, tolerancia_pct=pct)
    return _DET[k]


def evaluar(q: datos.Quipu, clave: str, c: Comp, B: int, nombres_plantillas=PLANTILLAS) -> list[dict]:
    """Filas (una por plantilla) con el puntaje real, la media y desviación nulas, z y p de la dirección «mejor»."""
    det = detector_de(c)
    filas = []
    for nombre in nombres_plantillas:
        pl = plantillas.obtener(nombre)
        directa = det.puntuar(q, pl, "directa")
        invertida = det.puntuar(q, pl, "invertida")
        pts = [r.puntaje for r in (directa, invertida) if r.puntaje is not None]
        fila = {"unidad_id": q.unidad_id, "plantilla": nombre, "entrada": c.entrada, "evaluable": bool(directa.evaluable),
                "real": max(pts) if pts else np.nan, "media": np.nan, "desv": np.nan, "z": np.nan, "p": np.nan, "b": 0}
        if directa.evaluable and pts and B > 0:
            sem = nulos.semillas_barajadas(c.semilla, clave, 0, B)
            m = ejecutar._barajadas(det, q, pl, sem, c.nulo)
            nul = np.nanmax(m, axis=1)
            nul = nul[~np.isnan(nul)]
            if len(nul):
                real = fila["real"]
                ge = int(np.sum(nul >= real - 1e-12))
                media = float(np.mean(nul))
                desv = float(np.std(nul, ddof=1)) if len(nul) > 1 else 0.0
                desv = 0.0 if desv < DESV_MIN else desv
                fila.update(media=media, desv=desv, b=len(nul), p=(ge + 1) / (len(nul) + 1),
                            z=((real - media) / desv) if desv > 0 else (np.inf if real > media + 1e-9 else np.nan))
        filas.append(fila)
    return filas


# ---------------------------------------------------------------------------------------------------------
# Combinación y orden
# ---------------------------------------------------------------------------------------------------------

def puntaje_orden(P: np.ndarray, Z: np.ndarray, pesos: np.ndarray, orden: str = "p") -> tuple[np.ndarray, np.ndarray]:
    """P y Z: n × k (k = entradas; la primera es el núcleo). Devuelve (puntaje de orden, p combinado)."""
    P = np.asarray(P, dtype=float)
    Zc = np.clip(np.asarray(Z, dtype=float), -TOPE_Z, TOPE_Z)
    p = combinar.cauchy_p(P, np.asarray(pesos, dtype=float))
    p[np.isnan(P[:, 0])] = np.nan
    with np.errstate(invalid="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore", RuntimeWarning)
        zbar = np.nanmean(Zc, axis=1)
    zb = np.where(np.isnan(zbar), 0.0, zbar)
    if orden == "z":
        sc = np.where(np.isnan(p), np.nan, zb)
    else:
        sc = -np.log10(p) + DESEMPATE * zb
    return sc, p


def puestos(puntaje: np.ndarray) -> np.ndarray:
    """Puesto 1 = mayor puntaje; NaN → sin puesto. Los empates exactos se rompen por el orden de aparición."""
    out = np.full(len(puntaje), np.nan)
    ok = ~np.isnan(puntaje)
    idx = np.where(ok)[0]
    orden = idx[np.argsort(-puntaje[idx], kind="mergesort")]
    out[orden] = np.arange(1, len(orden) + 1)
    return out


def tabla_ancha(filas: list[dict], entradas=ENTRADAS) -> dict[str, pd.DataFrame]:
    """filas de `evaluar` (de todas las entradas) → por plantilla, DataFrame con índice unidad_id y columnas p_<e>, z_<e>."""
    d = pd.DataFrame(filas)
    res = {}
    for pl, g in d.groupby("plantilla"):
        w = None
        for e in entradas:
            x = g[g["entrada"] == e][["unidad_id", "p", "z"]].set_index("unidad_id")
            x = x.rename(columns={"p": f"p_{e}", "z": f"z_{e}"})
            x = x[~x.index.duplicated()]
            w = x if w is None else w.join(x, how="outer")
        res[pl] = w
    return res


def ranking(w: pd.DataFrame, entradas=ENTRADAS, pesos=PESOS_PRINCIPAL, orden: str = "p", nucleo: str | None = None) -> pd.DataFrame:
    """Orden de la combinación sobre la tabla ancha `w` (una plantilla). `nucleo` cambia la entrada que manda la evaluabilidad."""
    ent = list(entradas)
    if nucleo and nucleo != ent[0]:
        ent.remove(nucleo)
        ent.insert(0, nucleo)
    P = np.column_stack([w[f"p_{e}"].to_numpy(float) for e in ent])
    Z = np.column_stack([w[f"z_{e}"].to_numpy(float) for e in ent])
    pes = np.array([1.0, *pesos[:len(ent) - 1]])
    sc, p = puntaje_orden(P, Z, pes, orden)
    return pd.DataFrame({"puntaje": sc, "p_comb": p, "puesto": puestos(sc)}, index=w.index)


# ---------------------------------------------------------------------------------------------------------
# Acuerdo entre listas
# ---------------------------------------------------------------------------------------------------------

def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a or b) else 1.0


def rbo(a, b, p: float = 0.9) -> float:
    """Rank-biased overlap extrapolado (Webber y otros, 2010) de dos listas ordenadas sin repetidos y del mismo largo k."""
    k = min(len(a), len(b))
    if k == 0:
        return 1.0
    sa, sb = set(), set()
    suma = 0.0
    for d in range(1, k + 1):
        sa.add(a[d - 1]); sb.add(b[d - 1])
        suma += (len(sa & sb) / d) * p ** d
    x_k = len(set(a[:k]) & set(b[:k]))
    return float((1 - p) / p * suma + (x_k / k) * p ** k)


# ---------------------------------------------------------------------------------------------------------
# Multiverso: la lista de configuraciones (fijada en el preregistro antes de correr)
# ---------------------------------------------------------------------------------------------------------

# Revisión independiente (antes de leer resultados): estas dos configuraciones dan el ranking de la principal por construcción
# (con pesos iguales el núcleo no cambia la combinación; oficial_medium trae las mismas cuerdas con columnas que ninguna entrada lee).
# Se cuentan una sola vez; el análisis lo comprueba comparando los puntajes.
NO_INFORMATIVAS = ("nucleo-N0-02", "cuerdas-no-colgantes-dentro")

NULOS_ALT = {"dentro_de_grupo": "barajar_dentro_de_grupo", "orden_de_grupos": "barajar_orden_de_grupos",
             "generador_contable": "generador_contable"}


def _cfg(nombre, familia, **k) -> dict:
    base = {"nombre": nombre, "familia": familia, "tol": "intervalo", "nulo": NULO_BASE, "plantilla": "ficha_QU10001",
            "comb": "CB-01", "p301": {}, "p002": {}, "corpus": "oficial", "semilla": SEMILLA, "nudos": "vacio",
            "pesos": PESOS_PRINCIPAL, "nucleo": None, "orden": "p"}
    base.update(k)
    return base


def multiverso() -> list[dict]:
    """Todas las configuraciones. Primero la principal; luego un factor a la vez; luego el factorial mínimo de la N6-09
    (2 plantillas × 3 tolerancias × 2 nulos). Los nombres son estables."""
    L = [_cfg("P0-principal", "principal")]
    L.append(_cfg("plantilla-papel_1549", "plantilla", plantilla="papel_1549"))
    for t in ("exacta", "relativa_5pct"):
        L.append(_cfg(f"tolerancia-{t}", "tolerancia", tol=t))
    for k, v in NULOS_ALT.items():
        L.append(_cfg(f"nulo-{k}", "nulo", nulo=v))
    L.append(_cfg("combinacion-N1-12", "combinacion", comb="N1-12"))
    for h in (1, 3):
        L.append(_cfg(f"N3-01-hueco_entre_bloques-{h}", "N3-01", p301={"hueco_entre_bloques": h}))
    for m in (12, 20):
        L.append(_cfg(f"N3-01-max_cuerdas_por_bloque-{m}", "N3-01", p301={"max_cuerdas_por_bloque": m}))
    for h in (10, 30):
        L.append(_cfg(f"N0-02-hueco_max-{h}", "N0-02", p002={"hueco_max": h}))
    for c in (0.02, 0.10):
        L.append(_cfg(f"N0-02-costo_vacio-{c:g}", "N0-02", p002={"costo_vacio": c}))
    L.append(_cfg("cuerdas-no-colgantes-dentro", "corpus", corpus="oficial_medium"))
    for w in ((2.0, 0.5), (2.0, 1.5), (1.5, 1.0), (1.2, 1.2), (0.8, 0.8)):
        L.append(_cfg(f"pesos-{w[0]:g}-{w[1]:g}", "pesos", pesos=w))
    L.append(_cfg("nucleo-N0-02", "nucleo", nucleo="N0-02"))
    L.append(_cfg("orden-por-z", "orden", orden="z"))
    for s in SEMILLAS_EXTRA:
        L.append(_cfg(f"semilla-{s}", "semilla", semilla=s))
    for m in ("cero", "rango"):
        L.append(_cfg(f"sin-nudos-{m}", "sin_nudos", nudos=m))
    for c in ("ampliado", "dariodemh"):
        L.append(_cfg(f"lectura-{c}", "lectura", corpus=c))
    # factorial mínimo N6-09: 2 plantillas × 3 tolerancias × 2 nulos (N1-01 y dentro_de_grupo)
    for pl in PLANTILLAS:
        for t in ("intervalo", "exacta", "relativa_5pct"):
            for nk, nv in (("N1-01", NULO_BASE), ("dentro_de_grupo", "barajar_dentro_de_grupo")):
                L.append(_cfg(f"fact-{pl}-{t}-{nk}", "factorial", plantilla=pl, tol=t, nulo=nv))
    vistos: dict = {}
    res = []
    for c in L:   # el factorial repite configuraciones de arriba: misma definición, mismo resultado; se marca la repetida
        k = json.dumps({a: b for a, b in c.items() if a not in ("nombre", "familia")}, sort_keys=True, default=str)
        if k in vistos:
            c = dict(c, duplicada_de=vistos[k])
        else:
            vistos[k] = c["nombre"]
        res.append(c)
    return res


def comps_de(cfg: dict) -> list[Comp]:
    """Los componentes (una entrada cada uno) que necesita una configuración."""
    res = []
    for e in ENTRADAS:
        nulo = cfg["nulo"] if e != "N1-24" else NULO_BASE
        par = cfg["p301"] if e == "N3-01" else cfg["p002"] if e == "N0-02" else {}
        res.append(Comp(e, cfg["tol"], nulo, _norm_params(par), cfg["corpus"], cfg["semilla"], cfg["nudos"]))
    return res


def entradas_de(cfg: dict) -> tuple:
    return ("N3-01", "N0-02") if cfg["comb"] == "N1-12" else ENTRADAS


# ---------------------------------------------------------------------------------------------------------
# Trabajadores (viven aquí para que los procesos de Windows puedan importarlos)
# ---------------------------------------------------------------------------------------------------------

def indices_elegibles(corpus: str) -> list[int]:
    return [i for i, q in enumerate(corpus_ordenado(corpus)) if q.elegible]


def tarea_comp(args) -> list[dict]:
    """(corpus, índices, componente, B) → filas de `evaluar` para esas fichas (las dos plantillas)."""
    corpus, idxs, c, B = args
    cor = corpus_ordenado(corpus)
    masc = mascaras_sin_nudos(corpus) if c.nudos != "vacio" else {}
    filas = []
    for i in idxs:
        q = cor[i]
        if c.nudos != "vacio":
            q = aplicar_nudos(q, masc[q.unidad_id], c.nudos)
        filas += evaluar(q, clave_de(cor[i], corpus), c, B)
    return filas


def semilla_replica(r: int) -> int:
    return SEMILLA + 100000 * (r + 1)


def tarea_boot(args) -> list[dict]:
    """(réplica, índices, B) → filas de las tres entradas con la ficha, con ruido y la semilla de la réplica."""
    r, idxs, B = args
    cor = corpus_ordenado("oficial")
    sem = semilla_replica(r)
    filas = []
    for i in idxs:
        q0 = cor[i]
        clave = clave_de(q0, "oficial")
        rng = np.random.default_rng(rutas.semilla_para(sem, "ruido", clave, r) & ((1 << 63) - 1))
        q = con_ruido(q0, rng)
        for e in ENTRADAS:
            for f in evaluar(q, clave, Comp(e, semilla=sem), B, ("ficha_QU10001",)):
                f["rep"] = r
                filas.append(f)
    return filas


def tarea_fuera(args) -> list[dict]:
    """(índice de la ficha, cuerdas a quitar, B) → filas de las tres entradas sin cada una de esas cuerdas (ficha, semilla principal)."""
    idx, cuerdas, B = args
    cor = corpus_ordenado("oficial")
    q0 = cor[idx]
    clave = clave_de(q0, "oficial")
    filas = []
    for i in cuerdas:
        q = sin_cuerda(q0, i)
        for e in ENTRADAS:
            for f in evaluar(q, clave, Comp(e), B, ("ficha_QU10001",)):
                f["cuerda"] = i
                filas.append(f)
    return filas
