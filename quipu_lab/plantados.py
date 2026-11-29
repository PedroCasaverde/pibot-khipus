"""Generador de Huánucos plantados (N6-10, que absorbió a N4-05 y NV-10). Diseño §2bis.1.

Un **plantado** es un quipu real (el anfitrión), barajado, al que se le pega un tramo con la estructura del modelo
para comprobar que el detector lo encuentra. Es el control positivo de la calibración. Se estropea con ruido para que
la prueba sea realista (vacíos en rachas, ±1 nudo, decenas por centenas, color cambiado, cuerda insertada o borrada).

Tipos (cada ensayo usa uno solo y se reportan por separado):

* `copia`: la plantilla tal cual (con sus colores y grupos), más el ruido.
* `homologo`: **la prueba principal.** Las mismas sumas de bloque (800 · 700 y 800 · 580, más dos 500), con cada
  bloque relleno por una partición **al azar** en valores múltiplos de 10, de 2 a 9 cuerdas (el 500 puede ser un tramo
  de 1 a 5 cuerdas). Los valores son otros: lo que se conserva es la estructura de sumas.
* `escalado`: un `homologo` multiplicado por 0,5 o por 2 y redondeado a enteros.
* `parcial`: solo una de las dos listas (Estado o comunidad), con cuerdas de relleno antes del 500.
* `copia_escalada` (O8): la plantilla tal cual, con sus valores multiplicados por 0,5 o por 2 (redondeados, mínimo 1), sus colores
  y sus grupos. Es la «copia a otra escala» que piden N3-07, N3-09 y N3-20: el `escalado` de arriba es un homólogo multiplicado y
  no se parece cuerda por cuerda a la ficha.
* `copia_sin_color` (O8): los valores de la ficha, pero con los colores del anfitrión (control sin señal de color: un detector de
  colores no debe encontrarla por sus colores).
* `copia_color_unico` (O8): los valores de la ficha con todo el tramo de **un solo color nuevo** (sin estructura de color, pero con un
  alfabeto que el anfitrión no tiene). Separa «el detector de color ve la estructura» de «ve el cambio de alfabeto en el borde del tramo»
  (revisión independiente de la O8). Como `copia_sin_color`, conserva los bordes de grupo de la ficha.
* `gemelo`: una copia de un quipu **real** (sin barajar) con ruido del 10 %, cortada a la mitad o leída al revés. Lo
  usa la oleada de duplicados (O5); aquí solo está el generador.

**Todo el azar sale de `SplitMix64`** (no de `numpy.random`): los ensayos dan lo mismo en cualquier máquina y versión.
Cada ensayo tiene su propia semilla, derivada de la semilla de los ensayos y de su número, así que generar un ensayo
no depende de haber generado los demás.

**Supuestos de color y de grupo (son supuestos, no datos).** Si cada bloque llevara siempre un color y un grupo
propios, los detectores de color y de grupos saldrían altos *por construcción*. Por eso `Supuestos` tiene
`p_borde` = 0,8 (el color cambia en el borde de un bloque con esa probabilidad; dentro del bloque, con 0,35) y
`p_grupo` = 0,5 (cada bloque es un grupo propio con esa probabilidad; si no, hereda los bordes de grupo del
anfitrión, y en el 30 % de esos casos se une con el grupo vecino). Variantes **sin señal**: `p_borde` = 0,5 y
`p_grupo` = 0. Un detector de color o de grupos solo se aprueba si en esas variantes da AUC ≈ 0,5.

**Cómo podría engañarnos:** los valores de una partición uniforme no se parecen a los de un quipu real (más
repartidos); las pruebas miden esa diferencia (`prueba de realismo`). Y los colores del tramo plantado nunca coinciden
con los del anfitrión (tienen otro alfabeto), lo que solo afecta a la forma canónica, no a los bordes.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import datos, nulos, plantillas, rutas
from .aleatorio import SplitMix64
from .datos import Quipu

TIPOS = ("copia", "homologo", "escalado", "parcial", "gemelo", "copia_escalada", "copia_sin_color", "copia_color_unico")
# Tipos de la O8 (alineamiento): los ensayos de los tipos de la O1 no cambian al agregarlos (cada especificación de tipos tiene su carpeta).
TIPOS_COPIA = ("copia", "copia_escalada", "copia_sin_color", "copia_color_unico")
NIVELES_RUIDO = (0.0, 0.1, 0.2, 0.3)
ESCALAS = (0.5, 2.0)
# Los 20 colores más frecuentes del corpus oficial (conteo con color completo, 27-nov-2026). Se fijan aquí para que
# los ensayos no cambien si cambia el corpus.
COLORES_FRECUENTES = ("W", "AB", "MB", "B", "YB", "LB", "AB:W", "KB", "MB:W", "NB", "KB:W", "RB", "HB", "MB:AB", "DB",
                      "GG", "RL", "BG", "GG:AB", "YG")
PESOS_COLORES = (9591, 4766, 3569, 1625, 1335, 876, 820, 750, 606, 590, 489, 395, 393, 372, 369, 338, 225, 193, 193, 192)
# Largo de una racha de vacíos: mediana 1, p75 = 2, p95 = 9 (perfil de datos §«Rachas de vacíos»).
_LARGO_RACHA = ((1, .56), (2, .20), (3, .07), (4, .04), (5, .03), (6, .02), (7, .015), (8, .01), (9, .015),
                (10, .01), (11, .01), (12, .01), (15, .005), (20, .005))
_LARGO_MEDIO = sum(l * p for l, p in _LARGO_RACHA) / sum(p for _, p in _LARGO_RACHA)
# El diseño dice: «cada cuerda plantada se daña con probabilidad ℓ», y de las cuerdas dañadas el 50 % queda vacía (en rachas).
# Una racha daña varias cuerdas de golpe; para que la fracción de cuerdas dañadas sea ℓ, el evento «vacío» se sortea con
# probabilidad 1/(1 + largo medio) (así la mitad de las cuerdas dañadas son vacías) y el evento empieza en una cuerda con
# probabilidad ℓ dividido entre las cuerdas que daña un evento en promedio.
_P_EVENTO_VACIO = 1.0 / (1.0 + _LARGO_MEDIO)
_CUERDAS_POR_EVENTO = _P_EVENTO_VACIO * _LARGO_MEDIO + (1.0 - _P_EVENTO_VACIO)
# Proporción de vacíos por posición relativa: 0,31 en el primer décimo y 0,41–0,43 en el último (perfil de datos).
_VACIO_INICIO, _VACIO_FINAL = 0.31, 0.43
MIN_CUERDAS_ANFITRION = 30
# Se sube si cambia cualquier regla del generador: entra en la huella de la carpeta de ensayos, así un cambio de código
# nunca deja ensayos viejos pasando por nuevos.
VERSION_GENERADOR = 2


@dataclass
class Supuestos:
    """Supuestos de color y de grupo del plantado (diseño §2bis.1). Los valores por defecto son los principales."""
    p_borde: float = 0.8
    p_interno: float = 0.35
    p_grupo: float = 0.5
    p_une: float = 0.3

    def como_dict(self) -> dict:
        return {"p_borde": self.p_borde, "p_interno": self.p_interno, "p_grupo": self.p_grupo, "p_une": self.p_une}


@dataclass
class Plantado:
    """Una unidad plantada: el quipu resultante y la verdad de dónde quedó cada bloque."""
    unidad_id: str                 # P-<ensayo>-<k>
    quipu: Quipu
    tipo: str                      # copia | homologo | escalado | parcial | gemelo
    plantilla: str
    nivel_ruido: float
    escala: float
    anfitrion: str
    inicio: int
    largo: int
    bloques_verdad: list[dict] = field(default_factory=list)
    danos: list[dict] = field(default_factory=list)
    semilla: int = 0
    id_ensayo: int = 0
    variante: str = ""             # parcial: «estado» o «comunidad»; gemelo: «ruido», «fragmento» o «invertido»


# ---------------------------------------------------------------------------------------------------------
# Piezas del azar
# ---------------------------------------------------------------------------------------------------------

def _sorteo(rng: SplitMix64, opciones: tuple) -> object:
    """Elige entre pares (valor, probabilidad) con una sola extracción."""
    u = rng.uniforme() * sum(p for _, p in opciones)
    acum = 0.0
    for v, p in opciones:
        acum += p
        if u < acum:
            return v
    return opciones[-1][0]


def _color_frecuente(rng: SplitMix64, distinto_de: str | None = None) -> str:
    opciones = tuple(zip(COLORES_FRECUENTES, PESOS_COLORES))
    for _ in range(50):
        c = _sorteo(rng, opciones)
        if c != distinto_de:
            return c
    return COLORES_FRECUENTES[0]


def particion(rng: SplitMix64, total: int, k: int, unidad: int = 10) -> list[int]:
    """Parte `total` en `k` valores positivos que son múltiplos de `unidad` (cortes al azar, sin repetir)."""
    u = total // unidad
    if u < k:
        k = max(1, u)
    cortes = sorted(rng.barajar(list(range(1, u)))[: k - 1])
    bordes = [0] + cortes + [u]
    return [(bordes[i + 1] - bordes[i]) * unidad for i in range(k)]


def _unidad_particion(total: int) -> int:
    return 10 if total % 10 == 0 else 1


def particion_mixta(rng: SplitMix64, total: int, k: int, p_corte_redondo: float) -> list[int]:
    """Parte `total` en `k` enteros positivos donde cada corte cae, con probabilidad `p_corte_redondo`, en un múltiplo de 10 y, si
    no, en cualquier entero. Con p = 1 casi todo es múltiplo de 10 (como `particion`); con p ≈ 0,32 la fracción de valores redondos
    sale cerca de la del corpus (0,19): es la variante **sin señal de redondez** de la O4 (N0-13, NV-03)."""
    k = max(1, min(k, total))
    usados: set[int] = set()
    for _ in range(k - 1):
        for _ in range(20):
            if rng.uniforme() < p_corte_redondo and total >= 20:
                c = min(10 * (1 + rng.entero(max(1, (total - 1) // 10))), total - 1)
            else:
                c = 1 + rng.entero(total - 1)
            if c not in usados:
                usados.add(c)
                break
        else:
            libres = [x for x in range(1, total) if x not in usados]
            usados.add(libres[rng.entero(len(libres))])
    bordes = [0] + sorted(usados) + [total]
    return [bordes[i + 1] - bordes[i] for i in range(len(bordes) - 1)]


# ---------------------------------------------------------------------------------------------------------
# El tramo: cuerdas con su valor, su bloque y su color
# ---------------------------------------------------------------------------------------------------------

# Orden en que las dos listas van en la ficha: 1–6 (Estado), 7–21 (comunidad), 22–24 (relleno), 25 y 26 (los 500).
_ORDEN_COMPLETO = ("estatal-1", "estatal-2", "local-1", "local-2", "relleno", "estatal-aparte", "local-aparte")
_ORDEN_PARCIAL = {"estado": ("estatal-1", "estatal-2", "relleno", "estatal-aparte"),
                  "comunidad": ("local-1", "local-2", "relleno", "local-aparte")}
HUECO_FICHA = 18   # cuerdas entre el bloque 3–6 y su 500 en la ficha; el tope de huecos del detector es 20


def _tamanos(rng: SplitMix64, orden: tuple, n_anfitrion: int, tipo: str, hueco_max: int) -> dict[str, int]:
    """Cuántas cuerdas tiene cada bloque. Los bloques de suma llevan de 2 a 9; los 500, de 1 a 5; el relleno completo, 3.
    Se vuelve a sortear hasta que el tramo quepa en el anfitrión y el hueco hasta el 500 no pase el del detector."""
    for _ in range(500):
        t = {}
        for b in orden:
            if b == "relleno":
                t[b] = 3 if tipo != "parcial" else 1 + rng.entero(min(15, hueco_max - 3))
            elif b.endswith("aparte"):
                t[b] = 1 + rng.entero(5)
            else:
                t[b] = 2 + rng.entero(8)
        total = sum(t.values())
        if total > n_anfitrion - 2:
            continue
        # hueco entre el último bloque de suma de cada lista y su 500
        ok = True
        for lista, ultimo, aparte in (("estatal", "estatal-2", "estatal-aparte"), ("local", "local-2", "local-aparte")):
            if ultimo in orden and aparte in orden:
                i, j = orden.index(ultimo), orden.index(aparte)
                if sum(t[b] for b in orden[i + 1:j]) > hueco_max - 2:
                    ok = False
        if ok:
            return t
    # último recurso: bloques mínimos
    return {b: (3 if b == "relleno" else (1 if b.endswith("aparte") else 2)) for b in orden}


def _tramo_homologo(rng: SplitMix64, pl: plantillas.Plantilla, orden: tuple, tam: dict[str, int], escala: float,
                    p_corte_redondo: float | None = None) -> list[dict]:
    """`p_corte_redondo` = None es el generador principal (todo múltiplo de 10). Con un número, la variante sin señal de redondez."""
    objetivo = {b.nombre: b.objetivo for b in pl.bloques}
    cuerdas = []
    for b in orden:
        if b == "relleno":
            if p_corte_redondo is None:
                vals = [10 * (1 + rng.entero(10)) for _ in range(tam[b])]
            else:
                vals = [1 + rng.entero(100) for _ in range(tam[b])]
        else:
            total = int(objetivo[b])
            if p_corte_redondo is None:
                vals = particion(rng, total, tam[b], _unidad_particion(total))
            else:
                vals = particion_mixta(rng, total, tam[b], float(p_corte_redondo))
        for v in vals:
            cuerdas.append({"valor": float(max(1, round(v * escala))) if escala != 1 else float(v), "bloque": b})
    return cuerdas


def _tramo_copia(pl: plantillas.Plantilla, grupos_ficha: str | None = None) -> list[dict]:
    """El tramo de una copia. `grupos_ficha` = None usa los grupos físicos de la lámina (2 grupos: 1–6 y 7–21, los de los
    ensayos fijos de la O1); `web_7`, los 7 grupos de la web oficial (`plantillas.GRUPOS_WEB_7`, etapa 3C)."""
    if grupos_ficha not in (None, "lamina", "web_7"):
        raise ValueError(f"grupos_ficha desconocido: {grupos_ficha}")
    bloque_de = {}
    for b in pl.bloques:
        for c in b.cuerdas:
            bloque_de[c] = b.nombre
    cuerdas = []
    grupo_ant = None
    for c in pl.cuerdas:
        if "." in c.numero:
            continue
        cuerdas.append({"valor": float(c.valor), "bloque": bloque_de.get(c.numero, "relleno"),
                        "token": "p:" + c.color_ascher,
                        "grupo_fisico": plantillas.grupo_web_7(c.numero) if grupos_ficha == "web_7" else c.grupo_fisico})
    return cuerdas


def _asignar_colores(rng: SplitMix64, tramo: list[dict], anterior: str | None, siguiente: str | None, sup: Supuestos) -> None:
    """Pone un `token` de color a cada cuerda del tramo. Cambia de color con p_borde en el borde de un bloque (también
    en la entrada y la salida del tramo) y con p_interno dentro de un bloque."""
    previo = anterior
    for i, c in enumerate(tramo):
        borde = (i == 0) or (tramo[i - 1]["bloque"] != c["bloque"])
        p = sup.p_borde if borde else sup.p_interno
        if previo is None or rng.uniforme() < p:
            c["token"] = "p:" + _color_frecuente(rng, None if previo is None else previo.removeprefix("p:"))
        else:
            c["token"] = previo
        previo = c["token"]
    if siguiente is not None and tramo:
        # salida del tramo: con p_borde difiere del color del anfitrión, y si no, lo iguala
        if rng.uniforme() >= sup.p_borde:
            tramo[-1]["token"] = siguiente


# ---------------------------------------------------------------------------------------------------------
# Daños
# ---------------------------------------------------------------------------------------------------------

def _multiplicador_posicion(r: float) -> float:
    """Más daño hacia el final del quipu: la fracción de vacíos sube de 0,31 a 0,43 (media ≈ 0,37)."""
    return (_VACIO_INICIO + (_VACIO_FINAL - _VACIO_INICIO) * r) / ((_VACIO_INICIO + _VACIO_FINAL) / 2)


def _parametros_danos(perfil: dict | None) -> tuple[float, float, tuple[float, float, float]]:
    """(probabilidad de que un evento sea un vacío, cuerdas dañadas por evento, umbrales acumulados de los otros daños).
    Sin perfil son las constantes del generador principal. El **segundo generador** (O4, circularidad de N3-21) da otro perfil:
    `{"frac_vacio": 0.3, "nudo": 0.4, "decimal": 0.143, "color": 0.2, "indel": 0.257}` (la fracción de cuerdas dañadas que quedan
    vacías y el reparto del resto, que se normaliza; este ejemplo deja la **misma tasa de deslices decimales por cuerda** que el
    generador principal, 0,02 con ruido del 20 %, y cambia el resto)."""
    if not perfil:
        return _P_EVENTO_VACIO, _CUERDAS_POR_EVENTO, (0.4, 0.6, 0.8)
    f = float(perfil["frac_vacio"])
    q = f / (_LARGO_MEDIO * (1.0 - f) + f)      # probabilidad de evento vacío para que la fracción de cuerdas vacías sea f
    otros = [float(perfil[k]) for k in ("nudo", "decimal", "color", "indel")]
    a = np.cumsum([x / sum(otros) for x in otros])
    return q, q * _LARGO_MEDIO + (1.0 - q), (float(a[0]), float(a[1]), float(a[2]))


def estropear(rng: SplitMix64, tramo: list[dict], nivel: float, inicio: int, n_total: int,
              perfil: dict | None = None) -> tuple[list[dict], list[dict]]:
    """Aplica el ruido de §2bis.1 al tramo. Cada cuerda se daña con probabilidad `nivel` (más al final del quipu).
    Devuelve el tramo dañado y la lista de daños (qué, dónde, antes y después). `perfil` = None es el generador principal."""
    if nivel <= 0:
        return [dict(c) for c in tramo], []
    p_vacio, por_evento, (u1, u2, u3) = _parametros_danos(perfil)
    nuevo: list[dict] = []
    danos: list[dict] = []
    i = 0
    while i < len(tramo):
        c = tramo[i]
        r = (inicio + len(nuevo)) / max(1, n_total - 1)
        if rng.uniforme() >= nivel * _multiplicador_posicion(min(1.0, r)) / por_evento:
            nuevo.append(dict(c))
            i += 1
            continue
        u = rng.uniforme()
        resto = (u - p_vacio) / (1.0 - p_vacio)   # 0–1 dentro de los otros daños (40/20/20/20 %)
        if u < p_vacio:   # vacío en racha
            largo = int(_sorteo(rng, _LARGO_RACHA))
            largo = min(largo, len(tramo) - i)
            for j in range(largo):
                d = dict(tramo[i + j])
                d["valor"] = float("nan")
                nuevo.append(d)
            danos.append({"tipo": "vacio", "en": len(nuevo) - largo, "largo": largo})
            i += largo
            continue
        d = dict(c)
        if resto < u1:   # ±1 nudo en una posición decimal
            v = c["valor"]
            if not np.isnan(v):
                pos = [p for p in (1, 10, 100) if p <= max(v, 1)]
                p = pos[rng.entero(len(pos))]
                signo = 1 if rng.entero(2) else -1
                nv = v + signo * p
                if nv <= 0:
                    nv = v + p
                d["valor"] = float(nv)
                danos.append({"tipo": "nudo", "en": len(nuevo), "antes": v, "despues": float(nv)})
            nuevo.append(d)
        elif resto < u2:   # decenas con centenas
            v = c["valor"]
            if not np.isnan(v):
                nv = v * 10 if rng.entero(2) else max(1.0, float(round(v / 10)))
                d["valor"] = float(nv)
                danos.append({"tipo": "decimal", "en": len(nuevo), "antes": v, "despues": float(nv)})
            nuevo.append(d)
        elif resto < u3:   # color cambiado
            d["token"] = "p:" + _color_frecuente(rng, str(c.get("token", "")).removeprefix("p:"))
            danos.append({"tipo": "color", "en": len(nuevo)})
            nuevo.append(d)
        elif rng.entero(2):   # cuerda insertada (antes de la actual)
            ins = {"valor": float(10 * (1 + rng.entero(20))), "bloque": c["bloque"], "token": c.get("token")}
            danos.append({"tipo": "inserta", "en": len(nuevo), "valor": ins["valor"]})
            nuevo.append(ins)
            nuevo.append(d)
        else:   # cuerda borrada
            danos.append({"tipo": "borra", "en": len(nuevo), "valor": c["valor"]})
        i += 1
    return nuevo, danos


# ---------------------------------------------------------------------------------------------------------
# Nudos derivados del valor (sistema decimal de Locke)
# ---------------------------------------------------------------------------------------------------------

def nudos_locke(valor: np.ndarray) -> np.ndarray:
    """Nudos de cada cuerda, derivados de su valor con el sistema decimal de Locke: matriz n × 3 con (S, L, E).

    Las decenas y las posiciones mayores llevan nudos simples (S), uno por unidad de cada dígito; las unidades llevan un
    nudo largo (L) si valen de 2 a 9 y un nudo de ocho (E) si valen 1. Un vacío da (NaN, NaN, NaN). Así las ideas de tipo
    de nudo (NV-03) se pueden calibrar con los plantados. Es una **derivación del modelo**, no un dato medido."""
    v = np.asarray(valor, dtype=np.float64)
    out = np.full((len(v), 3), np.nan)
    ok = ~np.isnan(v)
    x = np.floor(v[ok]).astype(np.int64)
    s = np.zeros(len(x), dtype=np.int64)
    r = x // 10
    while r.any():
        s += r % 10
        r //= 10
    u = x % 10
    out[ok, 0] = s
    out[ok, 1] = ((u >= 2) & (u <= 9)).astype(float)
    out[ok, 2] = (u == 1).astype(float)
    return out


# ---------------------------------------------------------------------------------------------------------
# Ensamblar el quipu plantado
# ---------------------------------------------------------------------------------------------------------

def _tokens_anfitrion(q: Quipu) -> list[str | None]:
    return [None if int(c) < 0 else f"h{int(c)}" for c in q.color_canon]


def _ensamblar(rng: SplitMix64, host: Quipu, s: int, tramo: list[dict], sup: Supuestos, unidad_id: str,
               grupos_ficha: bool = False) -> Quipu:
    """Pega `tramo` en `host` desde la posición `s`, reemplazando `len(tramo)` cuerdas. Reconstruye valores, rangos,
    colores y fronteras de color y de grupo."""
    m = len(tramo)
    n = host.n
    tv = np.array([c["valor"] for c in tramo], dtype=np.float64)
    vacio = np.isnan(tv)
    valor = np.concatenate([host.valor[:s], tv, host.valor[s + m:]])
    # Tope U de los vacíos: el p99 de los valores **de la ficha ya plantada** (misma regla que `datos.limpiar`). Con el U del
    # anfitrión, los vacíos del tramo no podían alcanzar el objetivo de su bloque (los valores plantados son más grandes).
    con_valor = valor[~np.isnan(valor)]
    u = float(np.ceil(np.percentile(con_valor, 99, method="higher"))) if len(con_valor) else 0.0
    ya_vacio = np.isnan(valor)
    vmin = np.concatenate([host.vmin[:s], np.where(vacio, 0.0, tv), host.vmin[s + m:]])
    vmax = np.where(ya_vacio, u, valor)
    toks_h = _tokens_anfitrion(host)
    tokens = toks_h[:s] + [c.get("token") for c in tramo] + toks_h[s + m:]
    # --- fronteras de color ---
    fc = np.zeros(n + 1, dtype=bool)
    fc[0] = fc[n] = True
    for k in range(1, n):
        if k <= s - 1 or k >= s + m + 1:
            fc[k] = host.frontera_color[k]
        else:
            a, b = tokens[k - 1], tokens[k]
            fc[k] = a is not None and b is not None and a != b
    # --- fronteras de grupo ---
    fg = np.zeros(n + 1, dtype=bool)
    fg[0] = fg[n] = True
    bloques = [c["bloque"] for c in tramo]
    # una decisión por bloque (por aparición seguida): ¿es un grupo propio?
    propio: list[bool] = []
    previo = None
    for b in bloques:
        if b != previo:
            propio.append(bool(rng.uniforme() < sup.p_grupo))
        previo = b
    # índice de bloque de cada cuerda
    idx_bloque = []
    k_b = -1
    previo = None
    for b in bloques:
        if b != previo:
            k_b += 1
        idx_bloque.append(k_b)
        previo = b
    for k in range(1, n):
        if k <= s - 1 or k >= s + m + 1:
            fg[k] = host.frontera_grupo[k]
            continue
        j = k - s  # frontera entre la cuerda j − 1 y la j del tramo (j = 0: entrada; j = m: salida)
        izq = idx_bloque[j - 1] if j >= 1 else None
        der = idx_bloque[j] if j < m else None
        if izq is not None and der is not None and izq == der:      # dentro de un bloque
            fg[k] = False if propio[izq] else bool(host.frontera_grupo[k])
        else:                                                      # en el borde de un bloque
            es_propio = (izq is not None and propio[izq]) or (der is not None and propio[der])
            if es_propio:
                fg[k] = True
            else:
                fg[k] = bool(host.frontera_grupo[k]) and not (rng.uniforme() < sup.p_une)
    if grupos_ficha:   # copia: bordes de grupo de la ficha donde se conocen
        for j in range(1, m):
            ga, gb = tramo[j - 1].get("grupo_fisico"), tramo[j].get("grupo_fisico")
            if ga is not None and gb is not None:
                fg[s + j] = ga != gb
    canon = np.array(datos.canonicos_colores(tokens, "literal"), dtype=np.int32)
    ordinal = np.concatenate([[0], np.cumsum(fg[1:n])])[:n].astype(np.int32)
    # Las medidas en cm del anfitrión (inicio de grupo, longitud de cuerda) se pierden en todos los plantados, también al
    # leerlos de disco: así la primera corrida y las siguientes dan lo mismo.
    inicio_cm = np.full(n, np.nan)
    largo_cm = np.full(n, np.nan)
    return Quipu(unidad_id, unidad_id, "KHP", valor, vmin, vmax, fc, fg, canon, ordinal, inicio_cm, largo_cm,
                 np.arange(1, n + 1, dtype=np.int32), True, None, {}, u)


# ---------------------------------------------------------------------------------------------------------
# Plan de ensayos y generación
# ---------------------------------------------------------------------------------------------------------

def plan_ensayos(spec: dict) -> list[dict]:
    """Lista de ensayos, en orden fijo: uno por (plantilla, tipo, nivel de ruido, número). Su posición es `id_ensayo`
    (desde 1). `spec` es el campo `plantados` del YAML."""
    plan = []
    n = int(spec["ensayos"])
    for pl in spec["plantillas_origen"]:
        for tipo in spec["tipos"]:
            for nivel in spec["niveles_ruido"]:
                for e in range(n):
                    esc, var = 1.0, ""
                    if tipo in ("escalado", "copia_escalada"):
                        esc = float(spec.get("escalas", ESCALAS)[e % len(spec.get("escalas", ESCALAS))])
                    if tipo == "parcial":
                        var = ("estado", "comunidad")[e % 2]
                    if tipo == "gemelo":
                        var = ("ruido", "fragmento", "invertido")[e % 3]
                    plan.append({"id_ensayo": len(plan) + 1, "plantilla": pl, "tipo": tipo, "nivel": float(nivel),
                                 "escala": esc, "variante": var, "numero": e})
    # plantados hechos con plantillas señuelo (prueba de especificidad inversa)
    sen = spec.get("senuelos_origen")
    if sen:
        for k in range(int(sen["n"])):
            for e in range(int(sen["por_senuelo"])):
                plan.append({"id_ensayo": len(plan) + 1, "plantilla": f"senuelo_{k}", "tipo": "homologo",
                             "nivel": float(sen["ruido"]), "escala": 1.0, "variante": "", "numero": e})
    return plan


def _supuestos(spec: dict) -> Supuestos:
    """Supuestos de color y de grupo. En la variante **sin señal** (`p_borde` = 0,5, la tasa base del corpus) el color también
    cambia con 0,5 dentro de un bloque: si no, quedaría un contraste borde/interior (0,5 contra 0,35) que un detector de color
    correcto vería (revisión Opus, punto 9). Con `p_borde` = 0,8 el interior vale 0,35, la tasa de la ficha."""
    p_borde = float(spec.get("p_borde", 0.8))
    p_interno = spec.get("p_interno")
    p_interno = (0.5 if abs(p_borde - 0.5) < 1e-9 else 0.35) if p_interno is None else float(p_interno)
    # `p_une` (que un borde de bloque que hereda los grupos del anfitrión se una con el grupo vecino) vale 0,3 en el principal. En la
    # variante **sin señal** de grupos (`p_grupo` = 0) el 0,3 deja un contraste negativo en los bordes (menos fronteras de grupo en
    # los bordes de bloque que en el resto), así que esa variante lo pone en 0 (O3).
    p_une = spec.get("p_une")
    return Supuestos(p_borde, p_interno, float(spec.get("p_grupo", 0.5)), 0.3 if p_une is None else float(p_une))


def anfitriones_validos(corpus: list[Quipu]) -> list[Quipu]:
    """Quipus elegibles con al menos 30 cuerdas, en orden fijo (por unidad)."""
    return sorted([q for q in corpus if q.elegible and q.n >= MIN_CUERDAS_ANFITRION], key=lambda q: q.unidad_id)


def _plantar(corpus_ok: list[Quipu], e: dict, spec: dict, semilla_ens: int, hueco_max: int = 20) -> Plantado:
    id_e = e["id_ensayo"]
    sem = rutas.semilla_para(semilla_ens, "ensayo", id_e)
    rng = SplitMix64(sem)
    sup = _supuestos(spec)
    host = corpus_ok[rng.entero(len(corpus_ok))]
    uid = f"P-{id_e}-0"
    if e["tipo"] == "gemelo":
        return _gemelo(rng, host, e, uid, sem)
    pl = plantillas.obtener(e["plantilla"])
    host_b = nulos.obtener("barajar_valores_vacios_fijos").generar(host, SplitMix64(rng.siguiente()))
    tipo = e["tipo"]
    if tipo in TIPOS_COPIA:
        tramo = _tramo_copia(pl, spec.get("grupos_ficha"))
        if tipo == "copia_escalada":     # la copia a otra escala: los valores de la ficha por 0,5 o por 2
            for c in tramo:
                c["valor"] = float(max(1, round(c["valor"] * e["escala"])))
        orden = None
    else:
        orden = _ORDEN_COMPLETO if tipo in ("homologo", "escalado") else _ORDEN_PARCIAL[e["variante"]]
        tam = _tamanos(rng, orden, host.n, tipo, hueco_max)
        tramo = _tramo_homologo(rng, pl, orden, tam, e["escala"] if tipo == "escalado" else 1.0,
                                spec.get("p_corte_redondo"))
    if len(tramo) > host.n - 2:
        tramo = tramo[: host.n - 2]
    s = rng.entero(host.n - len(tramo) + 1)
    # Los colores se sortean antes de dañar; el daño de color los cambia después.
    toks = _tokens_anfitrion(host)
    ant = toks[s - 1] if s > 0 else None
    if tipo == "copia_color_unico":   # un solo color nuevo en todo el tramo
        for c in tramo:
            c["token"] = "p:UNICO"
    elif tipo == "copia_sin_color":   # los colores son los del anfitrión (no hay señal de color)
        for j, c in enumerate(tramo):
            c["token"] = toks[s + j] if s + j < host.n else None
    elif tipo not in TIPOS_COPIA:
        sig = toks[s + len(tramo)] if s + len(tramo) < host.n else None
        _asignar_colores(rng, tramo, ant, sig, sup)
    tramo_d, danos = estropear(rng, tramo, e["nivel"], s, host.n, spec.get("perfil_danos"))
    # el tramo puede haber cambiado de largo (inserciones y borrados): se recorta y se mueve para no salirse del anfitrión
    if len(tramo_d) > host.n:
        tramo_d = tramo_d[: host.n]
    if s + len(tramo_d) > host.n:
        s = host.n - len(tramo_d)
    q = _ensamblar(rng, host_b, s, tramo_d, sup, uid, grupos_ficha=(tipo in TIPOS_COPIA))
    objetivo = {b.nombre: b.objetivo for b in pl.bloques}
    esc = e["escala"] if tipo in ("escalado", "copia_escalada") else 1.0
    verdad = []
    for b in dict.fromkeys(c["bloque"] for c in tramo_d):
        if b == "relleno":
            continue
        pos = [i for i, c in enumerate(tramo_d) if c["bloque"] == b]
        desde, hasta = s + min(pos), s + max(pos)
        suma = float(np.nansum(q.valor[desde:hasta + 1]))
        verdad.append({"bloque": b, "desde": desde, "hasta": hasta, "objetivo": float(objetivo[b]) * esc,
                       "suma": suma, "n_vacios": int(np.isnan(q.valor[desde:hasta + 1]).sum())})
    return Plantado(uid, q, tipo, e["plantilla"], e["nivel"], esc, host.unidad_id, s, len(tramo_d), verdad, danos, sem,
                    id_e, e["variante"])


def _gemelo(rng: SplitMix64, host: Quipu, e: dict, uid: str, sem: int) -> Plantado:
    """Gemelo sintético de un quipu real: copia con ruido (del nivel del ensayo), o cortada a la mitad, o invertida."""
    n = host.n
    tramo = [{"valor": float(host.valor[i]), "bloque": "gemelo", "token": None} for i in range(n)]
    var = e["variante"] or "ruido"
    ini, largo = 0, n
    if var == "fragmento":
        largo = max(2, n // 2)
        ini = rng.entero(n - largo + 1)
        tramo = tramo[ini:ini + largo]
    elif var == "invertido":
        tramo = tramo[::-1]
    tramo_d, danos = estropear(rng, tramo, e["nivel"], 0, len(tramo))
    v = np.array([c["valor"] for c in tramo_d], dtype=np.float64)
    vacio = np.isnan(v)
    u = host.tope_u
    # Todos los vacíos del gemelo (también los que ya lo eran en el original) llevan el rango [0, U] del anfitrión.
    m = len(v)
    f1 = np.ones(m + 1, dtype=bool)
    q = Quipu(uid, uid, "KHP", v, np.where(vacio, 0.0, v), np.where(vacio, u, v), f1.copy(), f1.copy(),
              np.full(m, -1, dtype=np.int32), np.zeros(m, dtype=np.int32), np.full(m, np.nan), np.full(m, np.nan),
              np.arange(1, m + 1, dtype=np.int32), True, host.marca_duplicado, {}, u)
    return Plantado(uid, q, "gemelo", host.unidad_id, e["nivel"], 1.0, host.unidad_id, ini, largo, [], danos, sem,
                    e["id_ensayo"], var)


def generar(cfg, corpus: list[Quipu], id_ensayo: int) -> list[Plantado]:
    """Genera los plantados del ensayo `id_ensayo` (1, 2, …) del plan de `cfg["plantados"]`. Un ensayo = un plantado.

    `cfg` es la configuración (`config.Config`) o un diccionario con el campo `plantados`. Es determinista: la misma
    configuración, el mismo corpus y el mismo `id_ensayo` dan siempre el mismo quipu, sin importar qué otros ensayos se
    hayan generado antes o después."""
    d = cfg.d if hasattr(cfg, "d") else cfg
    spec = d["plantados"]
    plan = plan_ensayos(spec)
    if not 1 <= id_ensayo <= len(plan):
        raise IndexError(f"El ensayo {id_ensayo} no existe: hay {len(plan)}")
    return [_plantar(anfitriones_validos(corpus), plan[id_ensayo - 1], spec, int(spec["semilla_ensayos"]))]


def generar_todos(spec: dict, corpus: list[Quipu], solo: set[int] | None = None) -> list[Plantado]:
    ok = anfitriones_validos(corpus)
    sem = int(spec["semilla_ensayos"])
    return [_plantar(ok, e, spec, sem) for e in plan_ensayos(spec) if solo is None or e["id_ensayo"] in solo]


# ---------------------------------------------------------------------------------------------------------
# Guardar y leer los ensayos (se generan una sola vez; todas las oleadas usan los mismos)
# ---------------------------------------------------------------------------------------------------------

def huella_plantado(p: Plantado) -> str:
    h = hashlib.sha256()
    q = p.quipu
    for a in (q.valor, q.vmin, q.vmax, q.frontera_color.astype(np.int8), q.frontera_grupo.astype(np.int8), q.color_canon,
              q.grupo_ordinal):
        h.update(np.ascontiguousarray(np.nan_to_num(np.asarray(a, dtype=np.float64), nan=-12345.0)).tobytes())
    h.update(p.unidad_id.encode())
    # y la verdad y el lugar del tramo: si cambian, el ensayo es otro aunque el quipu salga igual
    h.update(f"{p.inicio}|{p.largo}|{q.tope_u!r}|{p.tipo}|{p.plantilla}|{p.escala!r}|"
             f"{p.nivel_ruido!r}|{p.variante}|{p.anfitrion}".encode())
    h.update(rutas.json_compacto(p.bloques_verdad).encode())
    return h.hexdigest()


def huella_ensayos(lista: list[Plantado]) -> str:
    h = hashlib.sha256()
    for p in sorted(lista, key=lambda p: p.id_ensayo):
        h.update(huella_plantado(p).encode())
    return h.hexdigest()


def a_filas_tabla(lista: list[Plantado], id_experimento: str = "") -> list[dict]:
    """Filas de la tabla `plantados` (esquemas.PLANTADOS) sin las columnas de resultado (puesto, z, p…)."""
    return [{"id_experimento": id_experimento, "id_ensayo": p.id_ensayo, "id_plantado": p.unidad_id, "tipo": p.tipo,
             "plantilla": p.plantilla, "nivel_ruido": p.nivel_ruido, "escala": p.escala, "anfitrion": p.anfitrion,
             "inicio": p.inicio, "largo": p.largo, "bloques_verdad_json": rutas.json_compacto(p.bloques_verdad),
             "danos_json": rutas.json_compacto(p.danos), "semilla": p.semilla & ((1 << 63) - 1)} for p in lista]


def guardar_ensayos(lista: list[Plantado], carpeta: Path) -> Path:
    """Escribe `carpeta/ensayos.parquet` con los arreglos de cada plantado y la verdad. Devuelve la ruta."""
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    filas = []
    for p in sorted(lista, key=lambda p: p.id_ensayo):
        q = p.quipu
        filas.append({
            "id_ensayo": p.id_ensayo, "unidad_id": p.unidad_id, "tipo": p.tipo, "plantilla": p.plantilla,
            "nivel_ruido": p.nivel_ruido, "escala": p.escala, "variante": p.variante, "anfitrion": p.anfitrion,
            "inicio": p.inicio, "largo": p.largo, "semilla": str(p.semilla), "tope_u": q.tope_u,
            "valor": q.valor.tolist(), "vmin": q.vmin.tolist(), "vmax": q.vmax.tolist(),
            "frontera_color": q.frontera_color.astype(int).tolist(), "frontera_grupo": q.frontera_grupo.astype(int).tolist(),
            "color_canon": q.color_canon.tolist(), "grupo_ordinal": q.grupo_ordinal.tolist(),
            "bloques_verdad_json": rutas.json_compacto(p.bloques_verdad), "danos_json": rutas.json_compacto(p.danos),
            "huella": huella_plantado(p)})
    ruta = carpeta / "ensayos.parquet"
    # Se escribe en un archivo temporal y se renombra: dos partes o dos copias del repositorio no se pisan a medias.
    tmp = carpeta / f"ensayos.{os.getpid()}.tmp"
    pd.DataFrame(filas).to_parquet(tmp, index=False)
    os.replace(tmp, ruta)
    (carpeta / "huella.json").write_text(json.dumps({"huella": huella_ensayos(lista), "n": len(lista)}, indent=2),
                                         encoding="utf-8")
    return ruta


def leer_ensayos(carpeta: Path) -> list[Plantado]:
    df = pd.read_parquet(Path(carpeta) / "ensayos.parquet")
    res = []
    for r in df.itertuples(index=False):
        valor = np.array(r.valor, dtype=np.float64)
        m = len(valor)
        q = Quipu(r.unidad_id, r.unidad_id, "KHP", valor, np.array(r.vmin, dtype=np.float64),
                  np.array(r.vmax, dtype=np.float64), np.array(r.frontera_color, dtype=bool),
                  np.array(r.frontera_grupo, dtype=bool), np.array(r.color_canon, dtype=np.int32),
                  np.array(r.grupo_ordinal, dtype=np.int32), np.full(m, np.nan), np.full(m, np.nan),
                  np.arange(1, m + 1, dtype=np.int32), True, None, {}, float(r.tope_u))
        p = Plantado(r.unidad_id, q, r.tipo, r.plantilla, float(r.nivel_ruido), float(r.escala), r.anfitrion,
                     int(r.inicio), int(r.largo), json.loads(r.bloques_verdad_json), json.loads(r.danos_json),
                     int(r.semilla), int(r.id_ensayo), r.variante)
        if huella_plantado(p) != r.huella:
            raise ValueError(f"El ensayo {r.id_ensayo} guardado no coincide con su huella: el archivo se dañó")
        res.append(p)
    return res


# Campos de `plantados` que definen los ensayos. El resto (fondo, controles, subconjunto…) son opciones de la corrida y
# no cambian los quipus guardados.
CAMPOS_ENSAYOS = ("tipos", "niveles_ruido", "ensayos", "escalas", "semilla_ensayos", "p_borde", "p_interno", "p_grupo", "p_une",
                  "plantillas_origen", "senuelos_origen", "p_corte_redondo", "perfil_danos",
                  "grupos_ficha")   # grupos_ficha (3C): solo entra en la huella si se pone, así los ensayos viejos no cambian


def spec_ensayos(plantados_cfg: dict) -> dict:
    """La parte de `plantados` que define los ensayos (y entra en su huella)."""
    return {k: plantados_cfg[k] for k in CAMPOS_ENSAYOS if plantados_cfg.get(k) is not None}


def _normalizar(x):
    """Los números iguales dan la misma clave: 0 y 0.0, 2 y 2.0."""
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return x
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, (list, tuple)):
        return [_normalizar(v) for v in x]
    if isinstance(x, dict):
        return {k: _normalizar(v) for k, v in sorted(x.items())}
    return x


def ruta_ensayos(spec: dict) -> Path:
    """Carpeta donde se guardan los ensayos de esta especificación. La huella de la especificación (con los números
    normalizados) y la versión del generador van en el nombre; el campo `nombre` no cuenta, así todas las funciones
    encuentran la misma carpeta."""
    clave = rutas.sha256_texto(rutas.json_compacto({**_normalizar(spec_ensayos(spec)), "_version_generador": VERSION_GENERADOR}))[:10]
    return rutas.SALIDAS / "ensayos" / f"ensayos-{clave}"


def ids_de_control(spec: dict) -> list[int]:
    """Seis ensayos repartidos por todo el plan, más el primero de los hechos con señuelo: se regeneran al leer."""
    plan = plan_ensayos(spec_ensayos(spec))
    n = len(plan)
    ids = {plan[min(n - 1, k * n // 5)]["id_ensayo"] for k in range(6)}
    sen = [e["id_ensayo"] for e in plan if e["plantilla"].startswith("senuelo_")]
    if sen:
        ids.add(sen[0])
    return sorted(ids)


def cargar_o_crear(spec: dict, corpus: list[Quipu]) -> list[Plantado]:
    """Los ensayos de la especificación: si ya están guardados, se leen (y se comprueba su huella); si no, se generan
    una sola vez y se guardan. Así todas las oleadas puntúan **los mismos** quipus."""
    carpeta = ruta_ensayos(spec)
    if (carpeta / "ensayos.parquet").exists():
        lista = leer_ensayos(carpeta)
        verificar_muestra(spec, corpus, lista)
        return lista
    lista = generar_todos(spec, corpus)
    guardar_ensayos(lista, carpeta)
    return lista


def verificar_muestra(spec: dict, corpus: list[Quipu], lista: list[Plantado]) -> None:
    """Regenera unos pocos ensayos y comprueba que dan lo mismo que lo guardado. Si el generador, las plantillas, el nulo, el
    corpus de anfitriones o la versión de numpy cambiaron, los ensayos guardados ya no son los que este código haría, y puntuar
    unos y otros mezclaría ensayos distintos sin avisar: se detiene con un mensaje claro."""
    por_id = {p.id_ensayo: p for p in lista}
    ok = anfitriones_validos(corpus)
    plan = {e["id_ensayo"]: e for e in plan_ensayos(spec_ensayos(spec))}
    sem = int(spec["semilla_ensayos"])
    for i in ids_de_control(spec):
        nuevo = _plantar(ok, plan[i], spec_ensayos(spec), sem)
        if huella_plantado(nuevo) != huella_plantado(por_id[i]):
            raise ValueError(f"Los ensayos guardados en {ruta_ensayos(spec)} ya no coinciden con lo que genera este código "
                             f"(ensayo {i}). Si el cambio del generador fue a propósito, sube VERSION_GENERADOR en "
                             f"quipu_lab/plantados.py y se generarán otros ensayos; si no, revisa qué cambió (plantillas, nulo, "
                             f"corpus o numpy).")


def tabla_ensayos(spec: dict) -> pd.DataFrame:
    """Una fila por ensayo guardado, sin los arreglos: `id_ensayo`, `unidad_id`, `tipo`, `plantilla` (de origen),
    `nivel_ruido`, `escala`, `variante`, `anfitrion`, `inicio`, `largo`, `bloques_verdad_json`, `danos_json`, `semilla`
    y `numero` (el número del ensayo dentro de su combinación)."""
    cols = ["id_ensayo", "unidad_id", "tipo", "plantilla", "nivel_ruido", "escala", "variante", "anfitrion", "inicio",
            "largo", "semilla", "bloques_verdad_json", "danos_json"]
    df = pd.read_parquet(ruta_ensayos(spec) / "ensayos.parquet", columns=cols)
    plan = pd.DataFrame(plan_ensayos(spec_ensayos(spec)))[["id_ensayo", "numero"]]
    return df.merge(plan, on="id_ensayo", how="left")
