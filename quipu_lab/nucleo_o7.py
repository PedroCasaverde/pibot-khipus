"""Núcleo numérico de la oleada O7 (numba) y sus versiones de referencia en Python puro.

Cada función `*_nb` va en numba y es la que corre dentro de las barajadas. Cada `*_ref` está escrita de otra forma (más lenta y
más directa) y las pruebas (`tests/test_o7_detectores.py`) comprueban que dan lo mismo en 1000 casos al azar.

Qué hay aquí, por idea:

* **N1-29 uShuffle** (`ushuffle_nb`): barajado de una secuencia de colores que conserva cuántas veces cada color va seguido de cada
  otro (los pares de vecinas) y deja fijos el primero y el último. Recorre un camino euleriano al azar: un árbol de «última salida»
  sorteado con el algoritmo de Wilson y, en cada color, el orden de las demás salidas al azar (Jiang et al., 2008).
* **N3-08 Baker** (`mejor_ventana_baker_nb`, `barajadas_baker_nb`): cada color se codifica con la distancia a su aparición anterior
  dentro de la ventana (0 si es la primera), de modo que dos secuencias que solo difieren en el nombre de los colores dan el mismo
  código; se cuentan las diferencias con el código de la plantilla en la mejor ventana.
* **N1-46 y N5-02** (`mejor_ventana_distribucion_nb`, `barajadas_distribucion_nb`): distancia entre la distribución de valores de la
  ventana y la de la plantilla (KS, Cramér–von Mises, energía; Hellinger, Bhattacharyya, Jensen–Shannon).
* **N0-08** (`proporciones_nb`): cuatro bloques seguidos con las proporciones de la plantilla y **la escala libre** (la fija el primer
  bloque).
* **N0-16** (`identidad_nb`): cuatro bloques seguidos con S₁ = S₃ y S₂ − S₄ = 120/800 · S₁, sin ningún objetivo absoluto.
* **N3-29** (`mejor_cadena_dur_nb`, `barajadas_cadena_dur_nb`): la cadena de N3-01 con un costo por duración de bloque.
* **N3-02** (`cortes_pelt_nb`, `barajadas_bordes_pelt_nb`): cortes de nivel de la serie de valores y conteo de los bordes de la
  cadena de sumas que caen en un corte.
"""
from __future__ import annotations

import math

import numba
import numpy as np

from . import nucleo
from .aleatorio import SplitMix64, _siguiente, barajar_nb
from .nucleo import INF, _vectores, contar_bordes_nb, error_bloque_nb, mejor_cadena_nb, prefijos_nb

# ---------------------------------------------------------------------------------------------------------
# N1-29: uShuffle con k = 2
# ---------------------------------------------------------------------------------------------------------


@numba.njit(cache=True)
def ushuffle_nb(s, V, semilla):
    """Baraja la secuencia de enteros `s` (con valores 0…V−1) conservando el conteo de cada par ordenado (a, b) de vecinas, la primera
    y la última. Es un camino euleriano al azar del multigrafo cuyos vértices son los símbolos y cuyas aristas son los pares de vecinas.

    1. Algoritmo de Wilson: a cada vértice distinto del último se le asigna una «última salida» formando un árbol dirigido hacia el
       último vértice (caminatas con borrado de lazos).
    2. En cada vértice, las demás salidas se ordenan al azar (Fisher–Yates) y la última salida va al final.
    3. Se recorre el grafo desde el primer símbolo tomando en cada vértice su siguiente salida.

    Las aristas paralelas se cuentan como distintas: todas las secuencias posibles salen con la misma probabilidad."""
    m = len(s)
    out = s.copy()
    if m <= 2:
        return out
    est = np.empty(1, dtype=np.uint64)
    est[0] = semilla
    deg = np.zeros(V, dtype=np.int64)
    for i in range(m - 1):
        deg[s[i]] += 1
    off = np.zeros(V + 1, dtype=np.int64)
    for v in range(V):
        off[v + 1] = off[v] + deg[v]
    tgt = np.empty(m - 1, dtype=np.int64)
    lleno = np.zeros(V, dtype=np.int64)
    for i in range(m - 1):
        u = s[i]
        tgt[off[u] + lleno[u]] = s[i + 1]
        lleno[u] += 1
    fin = s[m - 1]
    ultima = np.full(V, -1, dtype=np.int64)
    en_arbol = np.zeros(V, dtype=np.bool_)
    en_arbol[fin] = True
    for v in range(V):
        if deg[v] == 0:
            continue
        u = v
        while not en_arbol[u]:
            ultima[u] = np.int64(_siguiente(est) % np.uint64(deg[u]))
            u = tgt[off[u] + ultima[u]]
        u = v
        while not en_arbol[u]:
            en_arbol[u] = True
            u = tgt[off[u] + ultima[u]]
    orden = np.empty(m - 1, dtype=np.int64)
    for u in range(V):
        d = deg[u]
        if d == 0:
            continue
        k = 0
        for e in range(d):
            if e != ultima[u]:
                orden[off[u] + k] = e
                k += 1
        # el orden de las salidas que no son la última: Fisher–Yates
        for i in range(k - 1, 0, -1):
            j = np.int64(_siguiente(est) % np.uint64(i + 1))
            t = orden[off[u] + i]
            orden[off[u] + i] = orden[off[u] + j]
            orden[off[u] + j] = t
        if ultima[u] >= 0:
            orden[off[u] + k] = ultima[u]
    uso = np.zeros(V, dtype=np.int64)
    cur = s[0]
    out[0] = cur
    for i in range(1, m):
        e = orden[off[cur] + uso[cur]]
        uso[cur] += 1
        cur = tgt[off[cur] + e]
        out[i] = cur
    return out


def ushuffle_ref(s, V, semilla: int) -> np.ndarray:
    """Referencia en Python puro de `ushuffle_nb`, con el mismo orden de consumo del generador (SplitMix64)."""
    s = [int(x) for x in s]
    m = len(s)
    if m <= 2:
        return np.array(s, dtype=np.int64)
    rng = SplitMix64(semilla)
    salidas: dict[int, list[int]] = {v: [] for v in range(V)}
    for a, b in zip(s[:-1], s[1:]):
        salidas[a].append(b)
    fin = s[-1]
    ultima: dict[int, int] = {}
    en_arbol = {fin}
    for v in range(V):
        if not salidas[v]:
            continue
        u = v
        while u not in en_arbol:
            ultima[u] = rng.entero(len(salidas[u]))
            u = salidas[u][ultima[u]]
        u = v
        while u not in en_arbol:
            en_arbol.add(u)
            u = salidas[u][ultima[u]]
    orden: dict[int, list[int]] = {}
    for u in range(V):
        d = len(salidas[u])
        if d == 0:
            continue
        otras = [e for e in range(d) if e != ultima.get(u, -1)]
        for i in range(len(otras) - 1, 0, -1):
            j = rng.entero(i + 1)
            otras[i], otras[j] = otras[j], otras[i]
        orden[u] = otras + ([ultima[u]] if u in ultima else [])
    uso = {u: 0 for u in orden}
    res = [s[0]]
    cur = s[0]
    for _ in range(m - 1):
        e = orden[cur][uso[cur]]
        uso[cur] += 1
        cur = salidas[cur][e]
        res.append(cur)
    return np.array(res, dtype=np.int64)


# ---------------------------------------------------------------------------------------------------------
# N3-08: coincidencia parametrizada de Baker sobre los colores
# ---------------------------------------------------------------------------------------------------------

def codigo_prev_ref(c) -> list[int]:
    """Código «distancia a la aparición anterior» de una secuencia de colores canónicos: 0 si es la primera aparición en la
    secuencia, −1 si el color se desconoce (c < 0)."""
    ultimo: dict[int, int] = {}
    res = []
    for j, x in enumerate(c):
        x = int(x)
        if x < 0:
            res.append(-1)
            continue
        res.append(0 if x not in ultimo else j - ultimo[x])
        ultimo[x] = j
    return res


@numba.njit(cache=True)
def mejor_ventana_baker_nb(c, V, tp, salida):
    """Mejor ventana de len(tp) cuerdas: la que tiene menos posiciones con el código `prev` distinto del de la plantilla `tp`.
    `c` son colores canónicos (≥ 0; < 0 = se desconoce, siempre cuenta como diferencia). Devuelve −(diferencias)/m, o NaN si el quipu
    es más corto que la plantilla. `salida[0]` = inicio de la ventana y `salida[1]` = diferencias."""
    n = len(c)
    m = len(tp)
    if n < m:
        salida[0] = -1
        salida[1] = m
        return np.nan
    ultimo = np.empty(V, dtype=np.int64)
    mejor = m + 1
    bi = -1
    for s in range(n - m + 1):
        for k in range(V):
            ultimo[k] = -1
        dif = 0
        for j in range(m):
            x = c[s + j]
            if x < 0:
                cod = -1
            else:
                u = ultimo[x]
                cod = 0 if u < 0 else j - u
                ultimo[x] = j
            if cod != tp[j]:
                dif += 1
        if dif < mejor:
            mejor = dif
            bi = s
    salida[0] = bi
    salida[1] = mejor
    return -mejor / m


def mejor_ventana_baker_ref(c, tp):
    """Referencia: devuelve (−diferencias/m, inicio, diferencias) o (nan, −1, m) si no cabe la plantilla."""
    c = [int(x) for x in c]
    m = len(tp)
    if len(c) < m:
        return float("nan"), -1, m
    mejor, bi = m + 1, -1
    for s in range(len(c) - m + 1):
        cod = codigo_prev_ref(c[s:s + m])
        dif = sum(1 for a, b in zip(cod, tp) if a != b)
        if dif < mejor:
            mejor, bi = dif, s
    return -mejor / m, bi, mejor


@numba.njit(cache=True)
def barajadas_baker_nb(ids, V, desconocido, semillas, tp, nulo):
    """Puntaje de la mejor ventana de Baker en cada barajada del color. `ids` son los colores como enteros 0…V−1 (el color que se
    desconoce tiene el id `desconocido`, o −1 si no hay). `nulo`: 0 = uShuffle (N1-29), 1 = barajar los colores conocidos (N1-26),
    2 = rotar (N1-28). Matriz B × 2: lectura directa y lectura invertida del quipu."""
    n = len(ids)
    B = len(semillas)
    out = np.empty((B, 2))
    sal = np.empty(2, dtype=np.int64)
    c = np.empty(n, dtype=np.int64)
    cr = np.empty(n, dtype=np.int64)
    est = np.empty(1, dtype=np.uint64)
    for b in range(B):
        if nulo == 0:
            est[0] = semillas[b]
            nuevo = ushuffle_nb(ids, V, _siguiente(est))      # = SplitMix64(semilla).siguiente(): igual que la clase `UShuffle`
        elif nulo == 1:
            nuevo = ids.copy()
            conocidas = np.where(ids != desconocido)[0]
            k = len(conocidas)
            perm = np.arange(k)
            est[0] = semillas[b]
            for i in range(k - 1, 0, -1):
                j = np.int64(_siguiente(est) % np.uint64(i + 1))
                t = perm[i]
                perm[i] = perm[j]
                perm[j] = t
            for q in range(k):
                nuevo[conocidas[q]] = ids[conocidas[perm[q]]]
        else:
            est[0] = semillas[b]
            s0 = np.int64(_siguiente(est) % np.uint64(n))
            nuevo = np.empty(n, dtype=np.int64)
            for i in range(n):
                nuevo[i] = ids[(i + s0) % n]
        for i in range(n):
            c[i] = -1 if nuevo[i] == desconocido else nuevo[i]
            cr[n - 1 - i] = c[i]
        out[b, 0] = mejor_ventana_baker_nb(c, V, tp, sal)
        out[b, 1] = mejor_ventana_baker_nb(cr, V, tp, sal)
    return out


# ---------------------------------------------------------------------------------------------------------
# N1-46 y N5-02: distancia entre la distribución de la ventana y la de la plantilla
# ---------------------------------------------------------------------------------------------------------

KS, CVM, ENERGIA, HELLINGER, BHATTACHARYYA, JS = 0, 1, 2, 3, 4, 5
DISTANCIAS = {"ks": KS, "cvm": CVM, "energia": ENERGIA, "hellinger": HELLINGER, "bhattacharyya": BHATTACHARYYA, "js": JS}
# Cortes (valor máximo de cada clase) del histograma de N5-02: ≤20, ≤40, ≤80, ≤160, ≤320, ≤640 y más. Se fijaron antes de calibrar.
CORTES_HIST = np.array([20.0, 40.0, 80.0, 160.0, 320.0, 640.0])


@numba.njit(cache=True)
def _histograma_nb(x, cortes):
    p = np.zeros(len(cortes) + 1)
    for v in x:
        k = 0
        while k < len(cortes) and v > cortes[k]:
            k += 1
        p[k] += 1.0
    return p / len(x)


@numba.njit(cache=True)
def distancia_nb(x, t, kind, cortes, q, et):
    """Distancia entre la muestra `x` (la ventana, ordenada) y la plantilla `t` (ordenada). Para KS, CvM y energía ya vienen
    transformadas (log(1 + x) o lineal) y alineadas; para los histogramas vienen crudas. `q` es el histograma de la plantilla y
    `et` = E|T − T'| (la energía de la plantilla consigo misma)."""
    N = len(x)
    M = len(t)
    if kind == KS:
        i = 0
        j = 0
        d = 0.0
        while i < N and j < M:
            z = x[i] if x[i] <= t[j] else t[j]
            while i < N and x[i] <= z:
                i += 1
            while j < M and t[j] <= z:
                j += 1
            f = abs(i / N - j / M)
            if f > d:
                d = f
        return d
    if kind == CVM:
        s = 0.0
        i = 0
        j = 0
        for k in range(N + M):
            if i < N and (j >= M or x[i] <= t[j]):
                z = x[i]
            else:
                z = t[j]
            ii = 0
            while ii < N and x[ii] <= z:
                ii += 1
            jj = 0
            while jj < M and t[jj] <= z:
                jj += 1
            s += (ii / N - jj / M) ** 2
            if i < N and (j >= M or x[i] <= t[j]):
                i += 1
            else:
                j += 1
        return s / (N + M)
    if kind == ENERGIA:
        exy = 0.0
        for a in range(N):
            for b in range(M):
                exy += abs(x[a] - t[b])
        exx = 0.0
        for a in range(N):
            for b in range(N):
                exx += abs(x[a] - x[b])
        return 2.0 * exy / (N * M) - exx / (N * N) - et
    p = _histograma_nb(x, cortes)
    if kind == JS:
        js = 0.0
        for k in range(len(p)):
            mk = 0.5 * (p[k] + q[k])
            if p[k] > 0.0:
                js += 0.5 * p[k] * math.log(p[k] / mk)
            if q[k] > 0.0:
                js += 0.5 * q[k] * math.log(q[k] / mk)
        return js
    bc = 0.0
    for k in range(len(p)):
        bc += math.sqrt(p[k] * q[k])
    if kind == HELLINGER:
        return math.sqrt(max(0.0, 1.0 - bc))
    return -math.log(max(bc, 1e-12))      # Bhattacharyya


@numba.njit(cache=True)
def mejor_ventana_distribucion_nb(w, ancho, minimo, kind, log1p, escala_libre, tcrudo, tmed, cortes, q, et, salida):
    """Mínima distancia entre la distribución de los valores de una ventana de `ancho` cuerdas y la de la plantilla. `w` lleva NaN en
    los vacíos (que no cuentan). Devuelve la distancia mínima (NaN si ninguna ventana tiene `minimo` valores); `salida` = inicio y fin
    de la mejor ventana. `tcrudo` = valores de la plantilla ordenados (crudos); `tmed` = su mediana en la escala de trabajo."""
    n = len(w)
    W = ancho if ancho < n else n
    mejor = np.nan
    bi = -1
    buf = np.empty(W)
    if kind <= ENERGIA:
        if escala_libre:
            tt = np.log(np.maximum(tcrudo, 1.0))        # con la escala libre, log(x): multiplicar por s suma log s (el desplazamiento es exacto)
        elif log1p:
            tt = np.log1p(tcrudo)
        else:
            tt = tcrudo.copy()
    else:
        tt = tcrudo
    if kind <= ENERGIA:
        tt = np.round(tt, 9)     # los valores iguales deben seguir siendo iguales después de la transformación y del desplazamiento
    for s0 in range(n - W + 1):
        k = 0
        for i in range(s0, s0 + W):
            if not np.isnan(w[i]):
                buf[k] = w[i]
                k += 1
        if k < minimo:
            continue
        x = np.sort(buf[:k])
        if kind <= ENERGIA:
            if escala_libre:
                x = np.log(np.maximum(x, 1.0))
                med = np.median(x)
                x = x - (med - tmed)
            elif log1p:
                x = np.log1p(x)
            x = np.round(x, 9)
        d = distancia_nb(x, tt, kind, cortes, q, et)
        if np.isnan(mejor) or d < mejor:
            mejor = d
            bi = s0
    salida[0] = bi
    salida[1] = bi + W - 1 if bi >= 0 else -1
    return mejor


@numba.njit(cache=True)
def barajadas_distribucion_nb(valor, semillas, ancho, minimo, kind, log1p, escala_libre, tcrudo, tmed, cortes, q, et):
    """−distancia mínima en cada barajada de los valores (N1-01); la lectura invertida da lo mismo. Vector de largo B."""
    n = len(valor)
    B = len(semillas)
    out = np.empty(B)
    idx = np.where(~np.isnan(valor))[0]
    base = valor[idx].copy()
    w = valor.copy()
    sal = np.empty(2, dtype=np.int64)
    for b in range(B):
        vals = base.copy()
        barajar_nb(vals, semillas[b])
        for p in range(len(idx)):
            w[idx[p]] = vals[p]
        out[b] = -mejor_ventana_distribucion_nb(w, ancho, minimo, kind, log1p, escala_libre, tcrudo, tmed, cortes, q, et, sal)
    return out


def distancia_ref(x, t, kind: str, log1p: bool = True, escala_libre: bool = False) -> float:
    """Referencia en numpy puro (escrita de otra forma): distancia entre las muestras `x` (ventana) y `t` (plantilla)."""
    x = np.sort(np.asarray(x, dtype=float))
    t = np.sort(np.asarray(t, dtype=float))
    if kind in ("ks", "cvm", "energia"):
        if escala_libre:
            x, t = np.log(np.maximum(x, 1.0)), np.log(np.maximum(t, 1.0))
            x = x - (np.median(x) - np.median(t))
        elif log1p:
            x, t = np.log1p(x), np.log1p(t)
        x, t = np.round(x, 9), np.round(t, 9)
        if kind == "ks":
            z = np.union1d(x, t)
            f = np.searchsorted(x, z, side="right") / len(x)
            g = np.searchsorted(t, z, side="right") / len(t)
            return float(np.max(np.abs(f - g)))
        if kind == "cvm":
            z = np.sort(np.concatenate([x, t]))
            f = np.searchsorted(x, z, side="right") / len(x)
            g = np.searchsorted(t, z, side="right") / len(t)
            return float(np.mean((f - g) ** 2))
        d = lambda a, b: float(np.mean(np.abs(a[:, None] - b[None, :])))     # noqa: E731
        return 2 * d(x, t) - d(x, x) - d(t, t)
    cortes = CORTES_HIST

    def hist(v):
        k = np.searchsorted(cortes, v, side="left")      # v ≤ corte[k] → clase k
        return np.bincount(k, minlength=len(cortes) + 1) / len(v)

    p, q = hist(x), hist(t)
    if kind == "js":
        m = (p + q) / 2
        kl = lambda a: float(sum(ai * math.log(ai / mi) for ai, mi in zip(a, m) if ai > 0))     # noqa: E731
        return 0.5 * kl(p) + 0.5 * kl(q)
    bc = float(np.sum(np.sqrt(p * q)))
    return math.sqrt(max(0.0, 1 - bc)) if kind == "hellinger" else -math.log(max(bc, 1e-12))


def mejor_ventana_distribucion_ref(w, ancho, minimo, t, kind, log1p=True, escala_libre=False):
    """Referencia de `mejor_ventana_distribucion_nb`: (distancia mínima, inicio) o (nan, −1)."""
    w = np.asarray(w, dtype=float)
    n = len(w)
    W = min(ancho, n)
    mejor, bi = float("nan"), -1
    for s0 in range(n - W + 1):
        x = w[s0:s0 + W]
        x = x[~np.isnan(x)]
        if len(x) < minimo:
            continue
        d = distancia_ref(x, t, kind, log1p, escala_libre)
        if np.isnan(mejor) or d < mejor:
            mejor, bi = d, s0
    return mejor, bi


# ---------------------------------------------------------------------------------------------------------
# N0-08: proporciones entre cuatro bloques seguidos, con la escala libre
# ---------------------------------------------------------------------------------------------------------

@numba.njit(cache=True)
def proporciones_nb(pmin, pmax, pn, q, L, cvac, esc_min, esc_max, reconstruir, salida):
    """Mejor encaje de cuatro bloques seguidos con las proporciones q₁ : q₂ : q₃ : q₄ **y la escala libre**: la escala s la fija el
    primer bloque (s = S₁ / q₁, con S₁ el punto medio de su intervalo) y los otros tres se buscan con los objetivos s·q₂, s·q₃, s·q₄
    por programación dinámica. Solo valen escalas entre `esc_min` y `esc_max`. T = −(error₁ + error₂ + error₃ + error₄), con el error de
    N0-05 (el del primer bloque es solo el costo de sus vacíos). Un bloque que no cabe por falta de cuerdas cuesta 1. Si `reconstruir`,
    `salida` = [inicio₁, fin₁, …, inicio₄, fin₄, escala] (−1 si el bloque no cabe)."""
    n = len(pmin) - 1
    todo = np.ones(n + 1, dtype=np.bool_)
    mejor = 4.0
    for k in range(9):
        if reconstruir:
            salida[k] = -1.0
    H4 = np.empty(n + 2 * L + 2)
    H3 = np.empty(n + 2 * L + 2)
    for i in range(n):
        for l1 in range(1, L + 1):
            if i + l1 > n:
                break
            smin = pmin[i + l1] - pmin[i]
            smax = pmax[i + l1] - pmax[i]
            m1 = pn[i + l1] - pn[i]
            if m1 >= l1:
                continue
            s1 = 0.5 * (smin + smax)
            esc = s1 / q[0]
            if esc < esc_min or esc > esc_max:
                continue
            e1 = error_bloque_nb(pmin, pmax, pn, todo, i, i + l1 - 1, s1, 1, 0.0, cvac)
            p1 = i + l1
            # bloque 4 desde p, bloque 3 desde p, bloque 2 desde p1
            for p in range(p1 + 2, min(p1 + 2 * L, n) + 1):
                if p >= n:
                    H4[p] = 1.0
                    continue
                b4 = 1.0
                for l in range(1, L + 1):
                    if p + l > n:
                        break
                    e = error_bloque_nb(pmin, pmax, pn, todo, p, p + l - 1, esc * q[3], 1, 0.0, cvac)
                    if e < b4:
                        b4 = e
                H4[p] = b4
            for p in range(p1 + 1, min(p1 + L, n) + 1):
                if p >= n:
                    H3[p] = 2.0
                    continue
                b3 = 2.0
                for l in range(1, L + 1):
                    if p + l > n:
                        break
                    e = error_bloque_nb(pmin, pmax, pn, todo, p, p + l - 1, esc * q[2], 1, 0.0, cvac)
                    h = H4[p + l] if p + l >= p1 + 2 else 1.0
                    if p + l >= n:
                        h = 1.0
                    if e + h < b3:
                        b3 = e + h
                H3[p] = b3
            if p1 >= n:
                total = e1 + 3.0
            else:
                b2 = 3.0
                for l in range(1, L + 1):
                    if p1 + l > n:
                        break
                    e = error_bloque_nb(pmin, pmax, pn, todo, p1, p1 + l - 1, esc * q[1], 1, 0.0, cvac)
                    h = 2.0 if p1 + l >= n else H3[p1 + l]
                    if e + h < b2:
                        b2 = e + h
                total = e1 + b2
            if total < mejor:
                mejor = total
                if reconstruir:
                    salida[0] = i
                    salida[1] = i + l1 - 1
                    salida[8] = esc
    if reconstruir and salida[0] >= 0:
        # reconstrucción de los bloques 2 a 4 con la escala ganadora (se repite la búsqueda para esa sola escala)
        i = int(salida[0])
        p1 = int(salida[1]) + 1
        esc = salida[8]
        _completar_bloques_nb(pmin, pmax, pn, todo, q, esc, p1, L, cvac, salida)
    return -mejor


@numba.njit(cache=True)
def _completar_bloques_nb(pmin, pmax, pn, todo, q, esc, p1, L, cvac, salida):
    """Dado el primer bloque y la escala, encuentra los bloques 2, 3 y 4 seguidos que minimizan la suma de errores (por fuerza bruta,
    solo para la evidencia)."""
    n = len(pmin) - 1
    mejor = 1e18
    for k in range(2, 8):
        salida[k] = -1.0
    if p1 >= n:
        return
    for l2 in range(1, L + 1):
        if p1 + l2 > n:
            break
        e2 = error_bloque_nb(pmin, pmax, pn, todo, p1, p1 + l2 - 1, esc * q[1], 1, 0.0, cvac)
        p2 = p1 + l2
        if p2 >= n:
            tot = e2 + 2.0
            if tot < mejor:
                mejor = tot
                salida[2], salida[3], salida[4], salida[5], salida[6], salida[7] = p1, p2 - 1, -1.0, -1.0, -1.0, -1.0
            continue
        for l3 in range(1, L + 1):
            if p2 + l3 > n:
                break
            e3 = error_bloque_nb(pmin, pmax, pn, todo, p2, p2 + l3 - 1, esc * q[2], 1, 0.0, cvac)
            p3 = p2 + l3
            if p3 >= n:
                tot = e2 + e3 + 1.0
                if tot < mejor:
                    mejor = tot
                    salida[2], salida[3], salida[4], salida[5], salida[6], salida[7] = p1, p2 - 1, p2, p3 - 1, -1.0, -1.0
                continue
            for l4 in range(1, L + 1):
                if p3 + l4 > n:
                    break
                e4 = error_bloque_nb(pmin, pmax, pn, todo, p3, p3 + l4 - 1, esc * q[3], 1, 0.0, cvac)
                tot = e2 + e3 + e4
                if tot < mejor:
                    mejor = tot
                    salida[2], salida[3], salida[4], salida[5], salida[6], salida[7] = p1, p2 - 1, p2, p3 - 1, p3, p3 + l4 - 1


def proporciones_ref(pmin, pmax, pn, q, L, cvac, esc_min, esc_max):
    """Referencia de `proporciones_nb`: fuerza bruta sobre los cuatro bloques (sin programación dinámica). Devuelve T."""
    n = len(pmin) - 1
    todo = [True] * (n + 1)
    from .nucleo import error_bloque_ref
    mejor = 4.0
    for i in range(n):
        for l1 in range(1, L + 1):
            if i + l1 > n:
                break
            smin, smax = pmin[i + l1] - pmin[i], pmax[i + l1] - pmax[i]
            if pn[i + l1] - pn[i] >= l1:
                continue
            s1 = 0.5 * (smin + smax)
            esc = s1 / q[0]
            if esc < esc_min or esc > esc_max:
                continue
            e1 = error_bloque_ref(pmin, pmax, pn, todo, i, i + l1 - 1, s1, 1, 0.0, cvac)
            # los tres bloques que siguen, por recursión con memoria
            memo: dict = {}

            def resto(k: int, p: int) -> float:
                """Mínimo costo de los bloques k…3 (0-basados) empezando en la cuerda p; el que no cabe cuesta 1."""
                if k == 4:
                    return 0.0
                if p >= n:
                    return float(4 - k)
                if (k, p) in memo:
                    return memo[(k, p)]
                b = float(4 - k)
                for l in range(1, L + 1):
                    if p + l > n:
                        break
                    e = error_bloque_ref(pmin, pmax, pn, todo, p, p + l - 1, esc * q[k], 1, 0.0, cvac)
                    b = min(b, e + resto(k + 1, p + l))
                memo[(k, p)] = b
                return b

            mejor = min(mejor, e1 + resto(1, i + l1))
    return -mejor


@numba.njit(cache=True)
def barajadas_proporciones_nb(valor, vlo, vhi, semillas, q, L, cvac, esc_min, esc_max):
    """T de `proporciones_nb` en cada barajada (N1-01), para los dos sentidos de lectura. Matriz B × 2."""
    n = len(valor)
    B = len(semillas)
    out = np.empty((B, 2))
    idx = np.where(~np.isnan(valor))[0]
    base = valor[idx].copy()
    w = valor.copy()
    xmin = np.empty(n)
    xmax = np.empty(n)
    vacio = np.empty(n, dtype=np.bool_)
    sal = np.empty(9)
    for b in range(B):
        vals = base.copy()
        barajar_nb(vals, semillas[b])
        for p in range(len(idx)):
            w[idx[p]] = vals[p]
        for sentido in range(2):
            _vectores(w, vlo, vhi, sentido == 1, xmin, xmax, vacio)
            pmin, pmax, pn = prefijos_nb(xmin, xmax, vacio)
            out[b, sentido] = proporciones_nb(pmin, pmax, pn, q, L, cvac, esc_min, esc_max, False, sal)
    return out


# ---------------------------------------------------------------------------------------------------------
# N0-16: identidad diferencial (mismos extremos, otro bloque del medio), sin objetivos absolutos
# ---------------------------------------------------------------------------------------------------------

@numba.njit(cache=True)
def _dist_intervalo(lo, hi, c):
    """Distancia del punto c al intervalo [lo, hi] (0 si está dentro)."""
    if c < lo:
        return lo - c
    if c > hi:
        return c - hi
    return 0.0


@numba.njit(cache=True)
def identidad_nb(pmin, pmax, pn, q1, rho, L, cvac, esc_min, esc_max, reconstruir, salida):
    """Cuatro bloques seguidos B₁ B₂ B₃ B₄ con S₁ = S₃ y S₂ − S₄ = ρ·S₁ (ρ = (700 − 580)/800 = 0,15), sin ningún valor absoluto: solo
    la escala s = S₁/q₁ debe estar entre `esc_min` y `esc_max` (q₁ = 800). Errores: e_a = |S₃ − S₁|/S₁ y e_b = |S₂ − S₄ − ρ·S₁|/(ρ·S₁)
    (distancia al intervalo si hay vacíos), más `cvac` por cada vacío de los bloques que entran, cada uno con tope 1. T = −(e_a + e_b).
    Si `reconstruir`, `salida` = [inicio₁, fin₁, …, inicio₄, fin₄]."""
    n = len(pmin) - 1
    mejor = 2.0
    if reconstruir:
        for k in range(8):
            salida[k] = -1.0
    for i in range(n):
        for l1 in range(1, L + 1):
            p1 = i + l1
            if p1 > n:
                break
            lo1 = pmin[p1] - pmin[i]
            hi1 = pmax[p1] - pmax[i]
            m1 = pn[p1] - pn[i]
            if m1 >= l1:
                continue
            s1 = 0.5 * (lo1 + hi1)
            esc = s1 / q1
            if esc < esc_min or esc > esc_max:
                continue
            for l2 in range(1, L + 1):
                p2 = p1 + l2
                if p2 > n:
                    break
                lo2 = pmin[p2] - pmin[p1]
                hi2 = pmax[p2] - pmax[p1]
                m2 = pn[p2] - pn[p1]
                if m2 >= l2:
                    continue
                for l3 in range(1, L + 1):
                    p3 = p2 + l3
                    if p3 > n:
                        break
                    lo3 = pmin[p3] - pmin[p2]
                    hi3 = pmax[p3] - pmax[p2]
                    m3 = pn[p3] - pn[p2]
                    if m3 >= l3:
                        continue
                    ea = _dist_intervalo(lo3 - hi1, hi3 - lo1, 0.0) / s1 + cvac * (m1 + m3)
                    if ea > 1.0:
                        ea = 1.0
                    if ea >= mejor:
                        continue
                    for l4 in range(1, L + 1):
                        p4 = p3 + l4
                        if p4 > n:
                            break
                        lo4 = pmin[p4] - pmin[p3]
                        hi4 = pmax[p4] - pmax[p3]
                        m4 = pn[p4] - pn[p3]
                        if m4 >= l4:
                            continue
                        eb = _dist_intervalo(lo2 - hi4, hi2 - lo4, rho * s1) / (rho * s1) + cvac * (m2 + m4)
                        if eb > 1.0:
                            eb = 1.0
                        tot = ea + eb
                        if tot < mejor:
                            mejor = tot
                            if reconstruir:
                                salida[0], salida[1] = i, p1 - 1
                                salida[2], salida[3] = p1, p2 - 1
                                salida[4], salida[5] = p2, p3 - 1
                                salida[6], salida[7] = p3, p4 - 1
    return -mejor


def identidad_ref(pmin, pmax, pn, q1, rho, L, cvac, esc_min, esc_max):
    """Referencia de `identidad_nb`: fuerza bruta sin poda. Devuelve T."""
    n = len(pmin) - 1

    def bloque(a, b):
        return pmin[b] - pmin[a], pmax[b] - pmax[a], pn[b] - pn[a]

    def dist(lo, hi, c):
        return max(lo - c, c - hi, 0.0)

    mejor = 2.0
    for i in range(n):
        for l1 in range(1, L + 1):
            for l2 in range(1, L + 1):
                for l3 in range(1, L + 1):
                    for l4 in range(1, L + 1):
                        c = [i, i + l1, i + l1 + l2, i + l1 + l2 + l3, i + l1 + l2 + l3 + l4]
                        if c[4] > n:
                            continue
                        (lo1, hi1, m1), (lo2, hi2, m2), (lo3, hi3, m3), (lo4, hi4, m4) = [bloque(c[k], c[k + 1]) for k in range(4)]
                        if m1 >= l1 or m2 >= l2 or m3 >= l3 or m4 >= l4:
                            continue
                        s1 = 0.5 * (lo1 + hi1)
                        if not esc_min <= s1 / q1 <= esc_max:
                            continue
                        ea = min(1.0, dist(lo3 - hi1, hi3 - lo1, 0.0) / s1 + cvac * (m1 + m3))
                        eb = min(1.0, dist(lo2 - hi4, hi2 - lo4, rho * s1) / (rho * s1) + cvac * (m2 + m4))
                        mejor = min(mejor, ea + eb)
    return -mejor


@numba.njit(cache=True)
def barajadas_identidad_nb(valor, vlo, vhi, semillas, q1, rho, L, cvac, esc_min, esc_max):
    """T de `identidad_nb` en cada barajada (N1-01), para los dos sentidos de lectura. Matriz B × 2."""
    n = len(valor)
    B = len(semillas)
    out = np.empty((B, 2))
    idx = np.where(~np.isnan(valor))[0]
    base = valor[idx].copy()
    w = valor.copy()
    xmin = np.empty(n)
    xmax = np.empty(n)
    vacio = np.empty(n, dtype=np.bool_)
    sal = np.empty(8)
    for b in range(B):
        vals = base.copy()
        barajar_nb(vals, semillas[b])
        for p in range(len(idx)):
            w[idx[p]] = vals[p]
        for sentido in range(2):
            _vectores(w, vlo, vhi, sentido == 1, xmin, xmax, vacio)
            pmin, pmax, pn = prefijos_nb(xmin, xmax, vacio)
            out[b, sentido] = identidad_nb(pmin, pmax, pn, q1, rho, L, cvac, esc_min, esc_max, False, sal)
    return out


# ---------------------------------------------------------------------------------------------------------
# N3-29: cadena de N3-01 con un costo por duración de bloque (semi-Markov)
# ---------------------------------------------------------------------------------------------------------

@numba.njit(cache=True)
def _costo_bloque_dur(pmin, pmax, pn, fr, s, e, t, modo, pct, cvac, dur, kappa):
    c = error_bloque_nb(pmin, pmax, pn, fr, s, e, t, modo, pct, cvac) + kappa * abs((e - s + 1) - dur)
    return c if c < 1.0 else 1.0


@numba.njit(cache=True)
def mejor_cadena_dur_nb(pmin, pmax, pn, fr, obj, hueco, dur, kappa, L, modo, pct, cvac, reconstruir, desde, hasta, errb):
    """`mejor_cadena_nb` (N3-01) con un costo por duración: el error de un bloque de l cuerdas es
    mín(1, error de suma + κ·|l − d_k|), con d_k la duración (número de cuerdas) del bloque k en la plantilla. Con κ = 0 es N3-01.
    El bloque que falta cuesta 1. Si `reconstruir`, `errb` es el error de suma solo (sin la duración)."""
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
    G = np.empty(n + 1)
    for k in range(K - 1, -1, -1):
        F[k, n] = (K - k) * 1.0
        for s in range(n):
            mejor = INF
            mejor_e = -1
            emax = s + L - 1
            if emax > n - 1:
                emax = n - 1
            for e in range(s, emax + 1):
                c = _costo_bloque_dur(pmin, pmax, pn, fr, s, e, obj[k], modo, pct, cvac, dur[k], kappa) + eps * (e - s + 1)
                if k < K - 1:
                    c += G[e + 1]
                if c < mejor:
                    mejor = c
                    mejor_e = e
            falta = 1.0
            if k < K - 1:
                falta += G[s]
            if falta < mejor:
                mejor = falta
                mejor_e = -1
            F[k, s] = mejor
            if reconstruir:
                E[k, s] = mejor_e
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
    mejor = INF
    s0 = -1
    for s in range(n + 1):
        if F[0, s] < mejor:
            mejor = F[0, s]
            s0 = s
    if reconstruir:
        s = s0
        total = 0.0
        for k in range(K):
            desde[k] = -1
            hasta[k] = -1
            errb[k] = 1.0
            if s >= n:
                continue
            e = E[k, s]
            if e < 0:
                if k < K - 1:
                    s = W[k + 1, s]
                continue
            c = _costo_bloque_dur(pmin, pmax, pn, fr, s, e, obj[k], modo, pct, cvac, dur[k], kappa)
            errb[k] = error_bloque_nb(pmin, pmax, pn, fr, s, e, obj[k], modo, pct, cvac)
            if c < 1.0:
                desde[k] = s
                hasta[k] = e
            if k < K - 1:
                s = W[k + 1, e + 1]
        for k in range(K):
            total += 1.0 if desde[k] < 0 else _costo_bloque_dur(pmin, pmax, pn, fr, desde[k], hasta[k], obj[k], modo, pct, cvac,
                                                                dur[k], kappa)
        return -total
    return -mejor


def mejor_cadena_dur_ref(pmin, pmax, pn, fr, obj, hueco, dur, kappa, L, modo, pct, cvac):
    """Referencia en Python puro (recursión con memoria) de `mejor_cadena_dur_nb`. Devuelve solo T."""
    from .nucleo import error_bloque_ref
    n = len(pmin) - 1
    K = len(obj)
    memo_f: dict = {}
    memo_g: dict = {}

    def costo(s, e, k):
        return min(1.0, error_bloque_ref(pmin, pmax, pn, fr, s, e, obj[k], modo, pct, cvac) + kappa * abs((e - s + 1) - dur[k]))

    def f(k, s):
        if s >= n:
            return float(K - k)
        if (k, s) in memo_f:
            return memo_f[(k, s)]
        mejor = float("inf")
        for e in range(s, min(s + L - 1, n - 1) + 1):
            c = costo(s, e, k) + (g(k + 1, e + 1) if k < K - 1 else 0.0)
            mejor = min(mejor, c)
        mejor = min(mejor, 1.0 + (g(k + 1, s) if k < K - 1 else 0.0))
        memo_f[(k, s)] = mejor
        return mejor

    def g(k, p):
        if (k, p) in memo_g:
            return memo_g[(k, p)]
        mejor = min(f(k, s2) for s2 in range(p, min(p + hueco[k], n) + 1))
        memo_g[(k, p)] = mejor
        return mejor

    return -min(f(0, s) for s in range(n + 1))


@numba.njit(cache=True)
def barajadas_cadena_dur_nb(valor, vlo, vhi, fr_f, fr_r, semillas, objs, huecos, ks, durs, kappa, L, modo, pct, cvac):
    """Como `nucleo.barajadas_cadena_nb`, con el costo por duración. Matriz B × 2 (lectura directa e invertida)."""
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
        for p in range(len(idx)):
            w[idx[p]] = vals[p]
        for sentido in range(2):
            _vectores(w, vlo, vhi, sentido == 1, xmin, xmax, vacio)
            pmin, pmax, pn = prefijos_nb(xmin, xmax, vacio)
            fr = fr_r if sentido == 1 else fr_f
            mejor = -INF
            for c in range(nch):
                K = ks[c]
                t = mejor_cadena_dur_nb(pmin, pmax, pn, fr, objs[c, :K], huecos[c, :K], durs[c, :K], kappa, L, modo, pct, cvac,
                                        False, d, h, er)
                if t > mejor:
                    mejor = t
            out[b, sentido] = mejor
    return out


# ---------------------------------------------------------------------------------------------------------
# N3-02: cortes de nivel (partición óptima, que da lo mismo que Pelt) y bordes de la cadena de sumas que caen en un corte
# ---------------------------------------------------------------------------------------------------------

@numba.njit(cache=True)
def penalidad_pelt_nb(w, kappa):
    """β = κ · σ² · ln(n_valores), con σ² robusta: (1,4826 · MAD de las diferencias de log(1 + valor) entre cuerdas vecinas con valor)² / 2.
    Con menos de 3 diferencias, σ² sale de la varianza de todo el quipu. Nunca baja de 1e-9."""
    n = len(w)
    dif = np.empty(n)
    k = 0
    nv = 0
    for i in range(n):
        if not np.isnan(w[i]):
            nv += 1
            if i > 0 and not np.isnan(w[i - 1]):
                dif[k] = math.log1p(w[i]) - math.log1p(w[i - 1])
                k += 1
    if nv < 2:
        return 1e-9
    if k >= 3:
        d = dif[:k]
        med = np.median(d)
        mad = np.median(np.abs(d - med))
        s2 = (1.4826 * mad) ** 2 / 2.0
        if s2 <= 0.0:                 # más de la mitad de las vecinas son iguales: la MAD no dice nada; se usa la varianza de la serie
            y0 = np.empty(nv)
            j0 = 0
            for i in range(n):
                if not np.isnan(w[i]):
                    y0[j0] = math.log1p(w[i])
                    j0 += 1
            s2 = np.var(y0)
    else:
        y = np.empty(nv)
        j = 0
        for i in range(n):
            if not np.isnan(w[i]):
                y[j] = math.log1p(w[i])
                j += 1
        s2 = np.var(y)
    beta = kappa * s2 * math.log(nv)
    return beta if beta > 1e-9 else 1e-9


@numba.njit(cache=True)
def _cortes_tramo_nb(y, beta, min_size, corte):
    """Partición óptima de la serie `y` (sin vacíos) con costo L2 y penalidad β por segmento; marca en `corte[j]` = True si hay un corte
    entre y[j − 1] e y[j]. (Pelt poda candidatos pero llega a la misma partición óptima.)"""
    m = len(y)
    S1 = np.zeros(m + 1)
    S2 = np.zeros(m + 1)
    for i in range(m):
        S1[i + 1] = S1[i] + y[i]
        S2[i + 1] = S2[i] + y[i] * y[i]
    F = np.full(m + 1, INF)
    ant = np.zeros(m + 1, dtype=np.int64)
    F[0] = -beta
    for t in range(min_size, m + 1):
        for s in range(0, t - min_size + 1):
            if s != 0 and s < min_size:
                continue
            if F[s] >= INF:
                continue
            c = (S2[t] - S2[s]) - (S1[t] - S1[s]) ** 2 / (t - s)
            v = F[s] + c + beta
            if v < F[t]:
                F[t] = v
                ant[t] = s
    t = m
    while t > 0:
        s = ant[t]
        if s > 0:
            corte[s] = True
        t = s


@numba.njit(cache=True)
def cortes_pelt_nb(w, kappa, min_size, fp):
    """Llena `fp` (largo n + 1) con las fronteras de corte de nivel de la serie log(1 + valor): los extremos son siempre frontera; en el
    interior hay corte entre dos cuerdas vecinas **con valor** cuando la partición óptima de ese tramo sin vacíos corta ahí. Los vacíos son
    barreras: no se marcan cortes en sus bordes (con 34 % de vacíos, Pelt cortaría en cada uno)."""
    n = len(w)
    for i in range(n + 1):
        fp[i] = False
    fp[0] = True
    fp[n] = True
    beta = penalidad_pelt_nb(w, kappa)
    i = 0
    while i < n:
        if np.isnan(w[i]):
            i += 1
            continue
        j = i
        while j < n and not np.isnan(w[j]):
            j += 1
        m = j - i
        if m >= 2 * min_size:
            y = np.log1p(w[i:j])
            corte = np.zeros(m + 1, dtype=np.bool_)
            _cortes_tramo_nb(y, beta, min_size, corte)
            for s in range(1, m):
                if corte[s]:
                    fp[i + s] = True
        i = j


def cortes_optimos_ref(y, beta, min_size):
    """Referencia: la partición de menor costo L2 + β·(segmentos) por enumeración de todas las particiones (solo para tramos cortos).
    Devuelve el conjunto de cortes (posiciones 1…m−1)."""
    m = len(y)
    y = np.asarray(y, dtype=float)

    def costo(s, t):
        seg = y[s:t]
        return float(np.sum((seg - seg.mean()) ** 2))

    mejor = (float("inf"), ())

    def rec(pos, cortes, acum):
        nonlocal mejor
        if pos == m:
            v = acum + beta * (len(cortes) + 1)
            if v < mejor[0] - 1e-12:
                mejor = (v, tuple(cortes))
            return
        for fin in range(pos + min_size, m + 1):
            if 0 < m - fin < min_size:
                continue
            rec(fin, cortes + ([fin] if fin < m else []), acum + costo(pos, fin))

    rec(0, [], 0.0)
    return set(mejor[1])


@numba.njit(cache=True)
def barajadas_bordes_pelt_nb(valor, vlo, vhi, semillas, objs, huecos, ks, L, modo, pct, cvac, umbral, kappa, min_size):
    """Como `nucleo.barajadas_bordes_nb`, pero el canal de bordes son los cortes de nivel de los propios valores barajados: en cada
    barajada se vuelven a calcular los cortes **y** la mejor cadena de sumas (N1-02). Matriz B × 2 × 8 de conteos (ver
    `nucleo.contar_bordes_nb`; las columnas de color y de grupo son el mismo canal)."""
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
    fp = np.empty(n + 1, dtype=np.bool_)
    for b in range(B):
        vals = base.copy()
        barajar_nb(vals, semillas[b])
        for p in range(len(idx)):
            w[idx[p]] = vals[p]
        cortes_pelt_nb(w, kappa, min_size, fp)
        fp_r = fp[::-1].copy()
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
            f = fp_r if sentido == 1 else fp
            contar_bordes_nb(mejor_d, mejor_h, mejor_e, mk, umbral, f, f, cuenta)
            for j in range(8):
                out[b, sentido, j] = cuenta[j]
    return out
