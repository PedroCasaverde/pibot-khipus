"""Núcleo numérico de los detectores de sumas (numba) y su versión de referencia en Python puro.

**Qué calcula.** Dado un quipu (los valores de sus cuerdas en orden, con los vacíos como intervalos) y una cadena de
objetivos (por ejemplo 800 → 700 → un 500 aparte), busca la mejor cadena de tramos de cuerdas vecinas y devuelve un
puntaje **continuo**: T = −Σ_b mín(error_b, 1), donde `error_b` es cuánto le falta o le sobra al bloque b respecto a su
objetivo, como fracción del objetivo (N0-05). Un bloque que no se encuentra cuesta 1. T va de −(número de bloques) a 0.

**Sumas acumuladas (N0-01).** Con P(j) = suma de las primeras j cuerdas, la suma de las cuerdas i…j es P(j+1) − P(i).
Se llevan dos sumas acumuladas, una con el mínimo de cada cuerda y otra con el máximo, para los vacíos como rangos
(N0-04): un vacío vale «cualquier cosa entre 0 y U», así que la suma de un tramo es un intervalo [Smin, Smax].

**Búsqueda (programación dinámica).** Para cada bloque k y cada inicio s se elige el mejor final e, sumando el mejor
resultado de los bloques siguientes. Los bloques siguientes empiezan justo después (hueco 0) o hasta `hueco` cuerdas más
allá (un bloque «aparte», como el 500). Cuesta O(K · n · (L + H)), con L cuerdas por bloque como máximo y H el hueco.

**Dos versiones.** Las funciones `*_nb` van en numba y son las que corren en las barajadas. Las `*_ref` están en Python
puro, escritas de otra forma (recursión con memoria), y las pruebas comprueban que dan lo mismo en 1000 quipus al azar.
"""
from __future__ import annotations

import numba
import numpy as np

from .aleatorio import SplitMix64, _siguiente, barajar_nb

MODOS = {"exacta": 0, "intervalo": 1, "relativa": 2, "binaria": 3, "difusa": 4}
INF = 1e18


# ---------------------------------------------------------------------------------------------------------
# Piezas comunes
# ---------------------------------------------------------------------------------------------------------

@numba.njit(cache=True)
def prefijos_nb(xmin, xmax, vacio):
    """Sumas acumuladas del mínimo, del máximo y del número de vacíos. Cada una con n + 1 posiciones."""
    n = len(xmin)
    pmin = np.zeros(n + 1)
    pmax = np.zeros(n + 1)
    pn = np.zeros(n + 1)
    for i in range(n):
        pmin[i + 1] = pmin[i] + xmin[i]
        pmax[i + 1] = pmax[i] + xmax[i]
        pn[i + 1] = pn[i] + (1.0 if vacio[i] else 0.0)
    return pmin, pmax, pn


def prefijos_ref(xmin, xmax, vacio):
    pmin, pmax, pn = [0.0], [0.0], [0.0]
    for a, b, v in zip(xmin, xmax, vacio):
        pmin.append(pmin[-1] + float(a))
        pmax.append(pmax[-1] + float(b))
        pn.append(pn[-1] + (1.0 if v else 0.0))
    return pmin, pmax, pn


@numba.njit(cache=True)
def error_bloque_nb(pmin, pmax, pn, fr, i, j, t, modo, pct, cvac):
    """Error del bloque de las cuerdas i…j respecto al objetivo t, entre 0 y 1.

    * `modo` 0 (exacta): solo tramos sin vacíos; error = |S − t| / t.
    * `modo` 1 (intervalo): 0 si el objetivo cae dentro de [Smin, Smax]; si no, la distancia al intervalo / t. Más
      `cvac` por cada vacío dentro del bloque, para que una coincidencia compatible valga menos que una exacta.
    * `modo` 2 (relativa): como el intervalo, pero se perdona `pct` · t de distancia.
    * `modo` 3 (binaria): como el intervalo, pero el error es 0 si es ≤ `pct` y 1 si no (puntaje de «acierta o no», sin
      residuo continuo; es la variante de N0-05 contra la que se mide el residuo).
    * `modo` 4 (difusa, N1-49): como el intervalo, pero la distancia se mide en unidades de δ·t, con δ = `pct`: el error es
      1 − μ, con μ = máx(0, 1 − d/(δ·t)) (pertenencia difusa a «aproximadamente t»).
    Si el bloque no empieza y termina en las fronteras exigidas (`fr`), vale 1. Un bloque hecho solo de vacíos
    tampoco vale (vale 1): no tiene ninguna cuerda con valor que lo sostenga, y un intervalo [0, U] «calza» con todo.
    """
    if (not fr[i]) or (not fr[j + 1]):
        return 1.0
    smin = pmin[j + 1] - pmin[i]
    smax = pmax[j + 1] - pmax[i]
    m = pn[j + 1] - pn[i]
    if m >= (j - i + 1):
        return 1.0
    if modo == 0:
        if m > 0:
            return 1.0
        e = abs(smin - t) / t
    else:
        if smin > t:
            d = smin - t
        elif smax < t:
            d = t - smax
        else:
            d = 0.0
        if modo == 2:
            d = d - pct * t
            if d < 0.0:
                d = 0.0
        if modo == 4:
            e = d / (pct * t) + cvac * m      # difusa (N1-49): 1 − μ, con μ = máx(0, 1 − d/(δ·t)) y δ = `pct`
        else:
            e = d / t + cvac * m
    if modo == 3:
        return 0.0 if e <= pct else 1.0
    if e > 1.0:
        return 1.0
    return e


def error_bloque_ref(pmin, pmax, pn, fr, i, j, t, modo, pct, cvac):
    if (not fr[i]) or (not fr[j + 1]):
        return 1.0
    smin = pmin[j + 1] - pmin[i]
    smax = pmax[j + 1] - pmax[i]
    m = pn[j + 1] - pn[i]
    if m >= (j - i + 1):
        return 1.0
    if modo == 0:
        if m > 0:
            return 1.0
        e = abs(smin - t) / t
    else:
        if smin > t:
            d = smin - t
        elif smax < t:
            d = t - smax
        else:
            d = 0.0
        if modo == 2:
            d = max(d - pct * t, 0.0)
        e = (d / (pct * t) if modo == 4 else d / t) + cvac * m
    if modo == 3:
        return 0.0 if e <= pct else 1.0
    return min(e, 1.0)


# ---------------------------------------------------------------------------------------------------------
# Cadena ordenada de bloques (N0-02, N0-03, N3-01 simplificado)
# ---------------------------------------------------------------------------------------------------------

@numba.njit(cache=True)
def mejor_cadena_nb(pmin, pmax, pn, fr, obj, hueco, L, modo, pct, cvac, reconstruir, desde, hasta, errb):
    """Mejor cadena de K bloques. Devuelve T = −(suma de errores). Si `reconstruir`, llena `desde`, `hasta` y
    `errb` (índices de cuerda 0-basados; `desde` = −1 si el bloque no se encontró).

    Un bloque que falta cuesta exactamente 1 y no ocupa cuerdas (así «no encontrado» vale 1 por bloque).

    Con `reconstruir`, los empates se resuelven a favor del bloque con menos cuerdas (se suma 1e-9 por cuerda
    solo para elegir; el T que se devuelve es la suma exacta de los errores). Así, con varios tramos de 500, se
    prefiere una cuerda sola de 500 a un tramo de tres cuerdas que también suma 500."""
    eps = 1e-9 if reconstruir else 0.0
    n = len(pmin) - 1
    K = len(obj)
    F = np.empty((K, n + 1))
    if reconstruir:
        E = np.empty((K, n + 1), dtype=np.int32)
        W = np.empty((K, n + 1), dtype=np.int32)
    else:
        E = np.empty((1, 1), dtype=np.int32)
        W = np.empty((1, 1), dtype=np.int32)
    G = np.empty(n + 1)  # mejor resultado de los bloques k…K−1 si el bloque k empieza entre p y p + hueco[k]
    for k in range(K - 1, -1, -1):
        F[k, n] = (K - k) * 1.0  # sin cuerdas: todos los bloques que faltan cuestan 1
        for s in range(n):
            mejor = INF
            mejor_e = -1
            emax = s + L - 1
            if emax > n - 1:
                emax = n - 1
            for e in range(s, emax + 1):
                c = error_bloque_nb(pmin, pmax, pn, fr, s, e, obj[k], modo, pct, cvac) + eps * (e - s + 1)
                if k < K - 1:
                    c += G[e + 1]
                if c < mejor:
                    mejor = c
                    mejor_e = e
            # el bloque k puede faltar sin ocupar ninguna cuerda: cuesta 1 y el siguiente empieza en la ventana de s
            falta = 1.0
            if k < K - 1:
                falta += G[s]
            if falta < mejor:
                mejor = falta
                mejor_e = -1
            F[k, s] = mejor
            if reconstruir:
                E[k, s] = mejor_e
        # ventana para el bloque anterior (k − 1): empieza entre p y p + hueco[k]
        if k > 0:
            h = hueco[k]
            for p in range(n + 1):
                top = p + h
                if top > n:
                    top = n
                mj = INF
                ms = -1
                for s2 in range(p, top + 1):
                    if F[k, s2] < mj:
                        mj = F[k, s2]
                        ms = s2
                G[p] = mj
                if reconstruir:
                    W[k, p] = ms
    # el primer bloque empieza donde convenga
    mejor = INF
    s0 = -1
    for s in range(n + 1):
        if F[0, s] < mejor:
            mejor = F[0, s]
            s0 = s
    if reconstruir:
        total = 0.0
        s = s0
        for k in range(K):
            desde[k] = -1
            hasta[k] = -1
            errb[k] = 1.0
            if s >= n:
                continue
            e = E[k, s]
            if e < 0:  # el bloque falta y no ocupa cuerdas: el siguiente empieza en la ventana desde s
                if k < K - 1:
                    s = W[k + 1, s]
                continue
            c = error_bloque_nb(pmin, pmax, pn, fr, s, e, obj[k], modo, pct, cvac)
            errb[k] = c
            if c < 1.0:
                desde[k] = s
                hasta[k] = e
            if k < K - 1:
                s = W[k + 1, e + 1]
        for k in range(K):
            total += errb[k]
        return -total
    return -mejor


def mejor_cadena_ref(pmin, pmax, pn, fr, obj, hueco, L, modo, pct, cvac):
    """Referencia en Python puro (recursión con memoria). Devuelve solo el puntaje T."""
    n = len(pmin) - 1
    K = len(obj)
    memo_f: dict = {}
    memo_g: dict = {}

    def f(k: int, s: int) -> float:
        if s >= n:
            return float(K - k)
        clave = (k, s)
        if clave in memo_f:
            return memo_f[clave]
        mejor = INF
        for e in range(s, min(s + L - 1, n - 1) + 1):
            c = error_bloque_ref(pmin, pmax, pn, fr, s, e, obj[k], modo, pct, cvac)
            if k < K - 1:
                c += g(k + 1, e + 1)
            if c < mejor:
                mejor = c
        falta = 1.0 + (g(k + 1, s) if k < K - 1 else 0.0)   # el bloque k falta y no ocupa cuerdas
        mejor = min(mejor, falta)
        memo_f[clave] = mejor
        return mejor

    def g(k: int, p: int) -> float:
        clave = (k, p)
        if clave in memo_g:
            return memo_g[clave]
        mejor = min(f(k, s2) for s2 in range(p, min(p + hueco[k], n) + 1))
        memo_g[clave] = mejor
        return mejor

    return -min(f(0, s) for s in range(n + 1))


# ---------------------------------------------------------------------------------------------------------
# Línea base: cualquier tramo que sume el objetivo (N0-21)
# ---------------------------------------------------------------------------------------------------------

@numba.njit(cache=True)
def mejor_tramo_nb(pmin, pmax, pn, t, modo, pct, cvac, reconstruir, salida):
    """Menor error de un tramo cualquiera (de cualquier largo) respecto al objetivo t. Devuelve −error.
    Como la suma mínima solo crece con j, se corta apenas el tramo ya se pasó del objetivo."""
    n = len(pmin) - 1
    fr = np.ones(n + 1, dtype=np.bool_)
    mejor = INF
    bi = -1
    bj = -1
    for i in range(n):
        for j in range(i, n):
            c = error_bloque_nb(pmin, pmax, pn, fr, i, j, t, modo, pct, cvac)
            if c < mejor:
                mejor = c
                bi = i
                bj = j
            if pmin[j + 1] - pmin[i] > t:
                break
    if reconstruir:
        salida[0] = bi
        salida[1] = bj
    return -mejor


def mejor_tramo_ref(pmin, pmax, pn, t, modo, pct, cvac):
    n = len(pmin) - 1
    fr = [True] * (n + 1)
    mejor = INF
    for i in range(n):
        for j in range(i, n):  # sin corte: es la fuerza bruta, para comparar con la versión rápida
            mejor = min(mejor, error_bloque_ref(pmin, pmax, pn, fr, i, j, t, modo, pct, cvac))
    return -mejor


# ---------------------------------------------------------------------------------------------------------
# Barajadas con el detector adentro (N1-01 + N1-02: la búsqueda completa se repite en cada barajada)
# ---------------------------------------------------------------------------------------------------------

@numba.njit(cache=True)
def _vectores(w, vlo, vhi, reverso, xmin, xmax, vacio):
    """Llena xmin, xmax y vacio para el quipu `w` (nan = vacío), en el sentido pedido."""
    n = len(w)
    for i in range(n):
        k = n - 1 - i if reverso else i
        if np.isnan(w[k]):
            xmin[i] = vlo[k]
            xmax[i] = vhi[k]
            vacio[i] = True
        else:
            xmin[i] = w[k]
            xmax[i] = w[k]
            vacio[i] = False


@numba.njit(cache=True)
def barajadas_cadena_nb(valor, vlo, vhi, fr_f, fr_r, semillas, objs, huecos, ks, L, modo, pct, cvac):
    """Puntaje de la mejor cadena en cada barajada, para los dos sentidos de lectura.

    `semillas[b]` es la semilla de la barajada b. Cada barajada parte del orden original y deja los vacíos en su
    lugar. Devuelve una matriz B × 2: columna 0 = lectura directa, columna 1 = lectura invertida. En cada lectura
    el puntaje es el de la mejor de las cadenas de `objs` (una fila por cadena, `ks[c]` bloques).
    """
    n = len(valor)
    B = len(semillas)
    nch = objs.shape[0]
    out = np.empty((B, 2))
    idx = np.where(~np.isnan(valor))[0]
    base = valor[idx].copy()
    w = valor.copy()
    xmin = np.empty(n)
    xmax = np.empty(n)
    vacio = np.empty(n, dtype=np.bool_)
    d = np.empty(8, dtype=np.int64)
    h = np.empty(8, dtype=np.int64)
    er = np.empty(8)
    for b in range(B):
        vals = base.copy()
        barajar_nb(vals, semillas[b])
        for q in range(len(idx)):
            w[idx[q]] = vals[q]
        for sentido in range(2):
            _vectores(w, vlo, vhi, sentido == 1, xmin, xmax, vacio)
            pmin, pmax, pn = prefijos_nb(xmin, xmax, vacio)
            fr = fr_r if sentido == 1 else fr_f
            mejor = -INF
            for c in range(nch):
                K = ks[c]
                t = mejor_cadena_nb(pmin, pmax, pn, fr, objs[c, :K], huecos[c, :K], L, modo, pct, cvac, False, d, h, er)
                if t > mejor:
                    mejor = t
            out[b, sentido] = mejor
    return out


@numba.njit(cache=True)
def barajadas_tramo_nb(valor, vlo, vhi, semillas, t, modo, pct, cvac):
    """Igual que `barajadas_cadena_nb`, para la línea base de un tramo cualquiera."""
    n = len(valor)
    B = len(semillas)
    out = np.empty((B, 2))
    idx = np.where(~np.isnan(valor))[0]
    base = valor[idx].copy()
    w = valor.copy()
    xmin = np.empty(n)
    xmax = np.empty(n)
    vacio = np.empty(n, dtype=np.bool_)
    sal = np.empty(2, dtype=np.int64)
    for b in range(B):
        vals = base.copy()
        barajar_nb(vals, semillas[b])
        for q in range(len(idx)):
            w[idx[q]] = vals[q]
        for sentido in range(2):
            _vectores(w, vlo, vhi, sentido == 1, xmin, xmax, vacio)
            pmin, pmax, pn = prefijos_nb(xmin, xmax, vacio)
            out[b, sentido] = mejor_tramo_nb(pmin, pmax, pn, t, modo, pct, cvac, False, sal)
    return out


# ---------------------------------------------------------------------------------------------------------
# Otros nulos dentro de las barajadas (O2): por grupo (N1-30) y generador contable (N4-06)
# ---------------------------------------------------------------------------------------------------------
# `tipo`: 1 = barajar los valores dentro de cada grupo; 2 = permutar el orden de los grupos enteros (las cuerdas viajan con
# su valor, su rango y sus vacíos); 3 = reemplazar cada valor por uno al azar de la reserva de su clase (N4-06). El tipo 0 es N1-01 y
# lo hacen las funciones de arriba (`barajadas_cadena_nb`), sin tocarlas: así la huella de lo que ya se calibró no cambia.
# Todo gasta el generador SplitMix64 en el mismo orden que las referencias de `nulos.py`; las pruebas lo comprueban.

@numba.njit(cache=True)
def _llenar_nulo_nb(tipo, valor, seg_ini, seg_fin, clase, pool, off, semilla, w, wlo, whi, vlo, vhi, buf, orden):
    """Escribe en w (y en wlo/whi, que solo cambian con el tipo 2) un quipu barajado con el nulo `tipo`."""
    n = len(valor)
    estado = np.empty(1, dtype=np.uint64)
    estado[0] = semilla
    if tipo == 1:
        for i in range(n):
            w[i] = valor[i]
        for g in range(len(seg_ini)):
            m = 0
            for k in range(seg_ini[g], seg_fin[g]):
                if not np.isnan(valor[k]):
                    buf[m] = valor[k]
                    m += 1
            for i in range(m - 1, 0, -1):
                j = np.int64(_siguiente(estado) % np.uint64(i + 1))
                t = buf[i]
                buf[i] = buf[j]
                buf[j] = t
            m = 0
            for k in range(seg_ini[g], seg_fin[g]):
                if not np.isnan(valor[k]):
                    w[k] = buf[m]
                    m += 1
    elif tipo == 2:
        G = len(seg_ini)
        for g in range(G):
            orden[g] = g
        for i in range(G - 1, 0, -1):
            j = np.int64(_siguiente(estado) % np.uint64(i + 1))
            t = orden[i]
            orden[i] = orden[j]
            orden[j] = t
        pos = 0
        for q in range(G):
            g = orden[q]
            for k in range(seg_ini[g], seg_fin[g]):
                w[pos] = valor[k]
                wlo[pos] = vlo[k]
                whi[pos] = vhi[k]
                pos += 1
    else:  # tipo 3
        for i in range(n):
            if np.isnan(valor[i]):
                w[i] = np.nan
            else:
                c = clase[i]
                tam = off[c + 1] - off[c]
                w[i] = pool[off[c] + np.int64(_siguiente(estado) % np.uint64(tam))]


@numba.njit(cache=True)
def barajadas_cadena_nulo_nb(valor, vlo, vhi, fr_f, fr_r, semillas, objs, huecos, ks, L, modo, pct, cvac,
                             tipo, seg_ini, seg_fin, clase, pool, off):
    """Como `barajadas_cadena_nb`, pero con otro nulo (`tipo` 1, 2 o 3). Con el tipo 2 las fronteras no se pueden usar."""
    n = len(valor)
    B = len(semillas)
    nch = objs.shape[0]
    out = np.empty((B, 2))
    w = valor.copy()
    wlo = vlo.copy()
    whi = vhi.copy()
    buf = np.empty(n)
    orden = np.empty(len(seg_ini), dtype=np.int64)
    xmin = np.empty(n)
    xmax = np.empty(n)
    vacio = np.empty(n, dtype=np.bool_)
    d = np.empty(8, dtype=np.int64)
    h = np.empty(8, dtype=np.int64)
    er = np.empty(8)
    for b in range(B):
        _llenar_nulo_nb(tipo, valor, seg_ini, seg_fin, clase, pool, off, semillas[b], w, wlo, whi, vlo, vhi, buf, orden)
        for sentido in range(2):
            _vectores(w, wlo, whi, sentido == 1, xmin, xmax, vacio)
            pmin, pmax, pn = prefijos_nb(xmin, xmax, vacio)
            fr = fr_r if sentido == 1 else fr_f
            mejor = -INF
            for c in range(nch):
                K = ks[c]
                t = mejor_cadena_nb(pmin, pmax, pn, fr, objs[c, :K], huecos[c, :K], L, modo, pct, cvac, False, d, h, er)
                if t > mejor:
                    mejor = t
            out[b, sentido] = mejor
    return out


@numba.njit(cache=True)
def barajadas_tramo_nulo_nb(valor, vlo, vhi, semillas, t, modo, pct, cvac, tipo, seg_ini, seg_fin, clase, pool, off):
    """Como `barajadas_tramo_nb`, con otro nulo."""
    n = len(valor)
    B = len(semillas)
    out = np.empty((B, 2))
    w = valor.copy()
    wlo = vlo.copy()
    whi = vhi.copy()
    buf = np.empty(n)
    orden = np.empty(len(seg_ini), dtype=np.int64)
    xmin = np.empty(n)
    xmax = np.empty(n)
    vacio = np.empty(n, dtype=np.bool_)
    sal = np.empty(2, dtype=np.int64)
    for b in range(B):
        _llenar_nulo_nb(tipo, valor, seg_ini, seg_fin, clase, pool, off, semillas[b], w, wlo, whi, vlo, vhi, buf, orden)
        for sentido in range(2):
            _vectores(w, wlo, whi, sentido == 1, xmin, xmax, vacio)
            pmin, pmax, pn = prefijos_nb(xmin, xmax, vacio)
            out[b, sentido] = mejor_tramo_nb(pmin, pmax, pn, t, modo, pct, cvac, False, sal)
    return out


def barajar_valores_ref(valor, semilla: int):
    """Referencia (Python puro) del nulo N1-01: baraja los valores entre las posiciones con valor y deja los vacíos."""
    valor = np.asarray(valor, dtype=np.float64)
    idx = [i for i in range(len(valor)) if not np.isnan(valor[i])]
    vals = SplitMix64(semilla).barajar([valor[i] for i in idx])
    w = valor.copy()
    for q, i in enumerate(idx):
        w[i] = vals[q]
    return w


# ---------------------------------------------------------------------------------------------------------
# N0-01: tramos de cuerdas seguidas que suman un objetivo (sin vacíos dentro)
# ---------------------------------------------------------------------------------------------------------

def tramos_que_suman(valor, objetivo: float, tolerancia: float = 0.0) -> list[tuple[int, int, float]]:
    """Todos los tramos de cuerdas seguidas, **sin vacíos dentro**, cuya suma está a menos de `tolerancia` del objetivo.

    Cada vacío (`nan`) corta el tramo: por eso no se inventan sumas. Devuelve tuplas `(desde, hasta, suma)` con
    índices 0-basados e inclusivos. Con sumas acumuladas, la suma del tramo i…j es P(j+1) − P(i), y como los valores
    son positivos, la acumulada crece y se busca el final con una búsqueda binaria.
    """
    v = np.asarray(valor, dtype=np.float64)
    res: list[tuple[int, int, float]] = []
    n = len(v)
    i = 0
    while i < n:
        if np.isnan(v[i]):
            i += 1
            continue
        j = i
        while j < n and not np.isnan(v[j]):
            j += 1
        seg = v[i:j]  # tramo sin vacíos, de i a j − 1
        P = np.concatenate([[0.0], np.cumsum(seg)])
        for a in range(len(seg)):
            lo = int(np.searchsorted(P, P[a] + objetivo - tolerancia - 1e-9, side="left"))
            hi = int(np.searchsorted(P, P[a] + objetivo + tolerancia + 1e-9, side="right"))
            for b in range(max(lo, a + 1), hi):
                res.append((i + a, i + b - 1, float(P[b] - P[a])))
        i = j
    return res


# ---------------------------------------------------------------------------------------------------------
# Bordes de la cadena (O3: N1-23, N1-24, N3-04). Con qué bordes de color y de grupo coinciden los bloques hallados.
# ---------------------------------------------------------------------------------------------------------

@numba.njit(cache=True)
def contar_bordes_nb(desde, hasta, errb, K, umbral, fc, fg, out):
    """Cuenta, en los bloques encontrados (error ≤ `umbral`), los **bordes distintos** y las **fronteras interiores** de los bloques,
    y cuántos de cada tipo caen en un cambio de color, de grupo o de cualquiera de los dos. `fc` y `fg` son las fronteras (n + 1)
    en el mismo sentido de lectura que la cadena.

    Un borde es un índice de frontera: el inicio `desde` y el fin `hasta + 1`. Los extremos del quipu (0 y n) no cuentan (son
    frontera siempre) y los bordes que dos bloques comparten se cuentan una sola vez. Las fronteras interiores de un bloque son
    las que hay entre sus cuerdas (`desde + 1` … `hasta`); son el **control del propio quipu**: dicen cuánto cambia el color
    (o el grupo) dentro de los mismos bloques, donde no debería cambiar tanto como en los bordes.

    Llena `out` = (m, aciertos de color, de grupo, de color o grupo; i, cambios interiores de color, de grupo, de color o grupo)."""
    n = len(fc) - 1
    vistos = np.empty(2 * K, dtype=np.int64)
    nv = 0
    for j in range(8):
        out[j] = 0
    for k in range(K):
        if desde[k] < 0 or errb[k] > umbral:
            continue
        for lado in range(2):
            idx = desde[k] if lado == 0 else hasta[k] + 1
            if idx <= 0 or idx >= n:
                continue
            ya = False
            for j in range(nv):
                if vistos[j] == idx:
                    ya = True
                    break
            if not ya:
                vistos[nv] = idx
                nv += 1
        for idx in range(desde[k] + 1, hasta[k] + 1):
            if idx <= 0 or idx >= n:
                continue
            out[4] += 1
            if fc[idx]:
                out[5] += 1
            if fg[idx]:
                out[6] += 1
            if fc[idx] or fg[idx]:
                out[7] += 1
    out[0] = nv
    for j in range(nv):
        i = vistos[j]
        if fc[i]:
            out[1] += 1
        if fg[i]:
            out[2] += 1
        if fc[i] or fg[i]:
            out[3] += 1


def contar_bordes_ref(desde, hasta, errb, umbral, fc, fg) -> tuple[int, ...]:
    """Referencia en Python puro de `contar_bordes_nb` (conjuntos en vez de arreglos)."""
    n = len(fc) - 1
    bordes = set()
    interior = []
    for d, h, e in zip(desde, hasta, errb):
        if d < 0 or e > umbral:
            continue
        for idx in (int(d), int(h) + 1):
            if 0 < idx < n:
                bordes.add(idx)
        interior += [idx for idx in range(int(d) + 1, int(h) + 1) if 0 < idx < n]
    return (len(bordes), sum(bool(fc[i]) for i in bordes), sum(bool(fg[i]) for i in bordes),
            sum(bool(fc[i] or fg[i]) for i in bordes),
            len(interior), sum(bool(fc[i]) for i in interior), sum(bool(fg[i]) for i in interior),
            sum(bool(fc[i] or fg[i]) for i in interior))


@numba.njit(cache=True)
def barajadas_bordes_nb(valor, vlo, vhi, fc_f, fc_r, fg_f, fg_r, semillas, objs, huecos, ks, L, modo, pct, cvac, umbral):
    """Como `barajadas_cadena_nb`, pero en cada barajada (y cada sentido) **reconstruye la mejor cadena** y devuelve los
    conteos de bordes e interiores: una matriz B × 2 × 8 (ver `contar_bordes_nb`). La cadena se elige solo por las sumas
    (sin mirar color ni grupos) y la búsqueda completa se repite en cada barajada (N1-02)."""
    n = len(valor)
    B = len(semillas)
    nch = objs.shape[0]
    out = np.zeros((B, 2, 8))
    idx = np.where(~np.isnan(valor))[0]
    base = valor[idx].copy()
    w = valor.copy()
    xmin = np.empty(n)
    xmax = np.empty(n)
    vacio = np.empty(n, dtype=np.bool_)
    todo = np.ones(n + 1, dtype=np.bool_)
    d = np.empty(8, dtype=np.int64)
    h = np.empty(8, dtype=np.int64)
    er = np.empty(8)
    mejor_d = np.empty(8, dtype=np.int64)
    mejor_h = np.empty(8, dtype=np.int64)
    mejor_e = np.empty(8)
    cuenta = np.empty(8, dtype=np.int64)
    for b in range(B):
        vals = base.copy()
        barajar_nb(vals, semillas[b])
        for q in range(len(idx)):
            w[idx[q]] = vals[q]
        for sentido in range(2):
            _vectores(w, vlo, vhi, sentido == 1, xmin, xmax, vacio)
            pmin, pmax, pn = prefijos_nb(xmin, xmax, vacio)
            mejor = -INF
            mk = 0
            for c in range(nch):
                K = ks[c]
                t = mejor_cadena_nb(pmin, pmax, pn, todo, objs[c, :K], huecos[c, :K], L, modo, pct, cvac, True, d, h, er)
                if t > mejor:
                    mejor = t
                    mk = K
                    for k in range(K):
                        mejor_d[k] = d[k]
                        mejor_h[k] = h[k]
                        mejor_e[k] = er[k]
            fc = fc_r if sentido == 1 else fc_f
            fg = fg_r if sentido == 1 else fg_f
            contar_bordes_nb(mejor_d, mejor_h, mejor_e, mk, umbral, fc, fg, cuenta)
            for j in range(8):
                out[b, sentido, j] = cuenta[j]
    return out
