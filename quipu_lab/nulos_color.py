"""Nulos del canal de color y de grupos (oleada O3): N1-28 (rotación), N1-26 (barajar los colores uno por uno) y la
rotación de los bordes de grupo (apoyo de N1-24).

Un nulo de **canal** deja los valores y la cadena de sumas donde están y mueve solo la secuencia de colores (o de bordes
de grupo). Responde «dado el tramo que suma, ¿los cambios de color caen en sus bordes más de lo que caería al azar?».

* **N1-28 `rotar_colores`:** colorᵢ′ = color₍ᵢ₊ₛ₎ mod n con s al azar. Conserva las rachas de color (las bandas), salvo en
  el punto de corte, y destruye solo la relación entre el color y la posición de los números. Un quipu de n cuerdas solo
  tiene n rotaciones distintas, así que el valor p mínimo es 1/n (se reporta).
* **N1-26 `barajar_colores`:** permuta los colores conocidos entre las cuerdas con color. Conserva el multiconjunto de
  colores y los valores, pero **rompe las bandas** (W → W aparece 5914 veces en el corpus): el barajado tiene muchos más
  cambios de color que un quipu real. Por eso sirve para medir «cuánto aporta el color» y no para dar el valor p
  principal; la ficha pide compararlo con N1-28.
* **`rotar_grupos`:** la misma rotación sobre los bordes de grupo.

* **N1-29 `ushuffle`** (oleada O7): conserva los pares de vecinas de color (uShuffle con k = 2).

Los nulos devuelven un `Quipu` nuevo con `frontera_color` (y su par `sin_orden`, NV-06) o `frontera_grupo` cambiadas.
Barajan con `SplitMix64`, no con `numpy.random`.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import nulos
from .aleatorio import SplitMix64
from .datos import Quipu, canonicos_colores


def fronteras_de_canon(canon: np.ndarray) -> np.ndarray:
    """Fronteras (n + 1) a partir de una secuencia de colores canónicos (−1 = color que falta): hay frontera donde
    los dos colores vecinos se conocen y son distintos; los extremos del quipu cuentan siempre."""
    n = len(canon)
    f = np.zeros(n + 1, dtype=bool)
    f[0] = f[n] = True
    if n > 1:
        f[1:n] = (canon[1:] >= 0) & (canon[:-1] >= 0) & (canon[1:] != canon[:-1])
    return f


def recanonizar(canon: np.ndarray) -> np.ndarray:
    """Vuelve a poner una secuencia de colores en su forma canónica (primera aparición = 0, 1, 2…)."""
    texto = [None if int(c) < 0 else f"c{int(c)}" for c in canon]
    return np.array(canonicos_colores(texto, "literal"), dtype=np.int32)


def rotar_frontera(fr: np.ndarray, s: int, union: bool) -> np.ndarray:
    """Rota las n − 1 fronteras interiores de `fr` en `s` cuerdas, con el punto de corte como frontera cíclica
    (`union`: ¿hay cambio entre la última cuerda y la primera?). Los extremos siguen siendo frontera."""
    n = len(fr) - 1
    nueva = np.ones(n + 1, dtype=bool)
    if n > 1:
        completa = np.concatenate([[bool(union)], fr[1:n]])          # completa[j] = frontera entre la cuerda j − 1 y la j (cíclica)
        nueva[1:n] = completa[(np.arange(1, n) + int(s)) % n]
    return nueva


def _con_color(q: Quipu, canon: np.ndarray, canon_sim: np.ndarray | None) -> Quipu:
    extra = dict(q.extra)
    if canon_sim is not None:
        extra["color_canon_simetrico"] = canon_sim
        extra["frontera_color_simetrico"] = fronteras_de_canon(canon_sim)
    return replace(q, frontera_color=fronteras_de_canon(canon), color_canon=recanonizar(canon), extra=extra)


class RotarColores(nulos.Nulo):
    """N1-28: rota la secuencia de colores (y su versión `sin_orden`) la misma cantidad de cuerdas."""
    nombre = "rotar_colores"
    idea_id = "N1-28"

    def generar(self, quipu: Quipu, rng: SplitMix64) -> Quipu:
        n = quipu.n
        if n < 2:
            return quipu
        s = rng.entero(n)
        canon = np.roll(quipu.color_canon, -s)
        sim = quipu.extra.get("color_canon_simetrico")
        return _con_color(quipu, canon, None if sim is None else np.roll(np.asarray(sim), -s))


class BarajarColores(nulos.Nulo):
    """N1-26: permuta los colores conocidos entre las cuerdas que tienen color; las que no tienen quedan igual."""
    nombre = "barajar_colores"
    idea_id = "N1-26"

    def generar(self, quipu: Quipu, rng: SplitMix64) -> Quipu:
        canon = quipu.color_canon.copy()
        conocidas = np.flatnonzero(canon >= 0)
        if len(conocidas) < 2:
            return quipu
        orden = np.array(rng.barajar([int(i) for i in range(len(conocidas))]))
        canon[conocidas] = quipu.color_canon[conocidas][orden]
        sim = quipu.extra.get("color_canon_simetrico")
        sim_n = None
        if sim is not None:
            sim = np.asarray(sim)
            sim_n = sim.copy()
            sim_n[conocidas] = sim[conocidas][orden]      # la misma permutación: los dos canales siguen siendo la misma lectura
        return _con_color(quipu, canon, sim_n)


class UShuffle(nulos.Nulo):
    """N1-29 (uShuffle, k = 2): baraja la secuencia de colores **conservando cuántas veces cada color va seguido de cada otro** (los
    pares de vecinas), el primer color y el último. Recorre un camino euleriano al azar (`nucleo_o7.ushuffle_nb`). A diferencia de
    N1-26, **conserva las bandas** (W W W … AB AB AB); a diferencia de N1-28, mueve los colores de a una cuerda y no en bloque.
    Cuenta como un símbolo más el color que se desconoce (−1), así que también conserva dónde se pasa de «conocido» a «desconocido».

    Límite: en un quipu con muy pocas secuencias posibles (muy bandeado: pocos cambios de color) el barajado casi no mueve nada y
    el nulo queda casi constante (z indefinido: el quipu no es evaluable para este nulo). `n_distintas` lo cuenta."""
    nombre = "ushuffle"
    idea_id = "N1-29"

    @staticmethod
    def _ids(canon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Símbolos compactos 0…V−1 y la tabla id → color canónico."""
        tabla, ids = np.unique(canon, return_inverse=True)
        return ids.astype(np.int64), tabla

    def generar(self, quipu: Quipu, rng: SplitMix64) -> Quipu:
        from . import nucleo_o7
        canon = quipu.color_canon
        if quipu.n < 3:
            return quipu
        ids, tabla = self._ids(canon)
        nuevo_ids = nucleo_o7.ushuffle_nb(ids, len(tabla), np.uint64(rng.siguiente()))
        nuevo = tabla[nuevo_ids].astype(canon.dtype)
        sim = quipu.extra.get("color_canon_simetrico")
        sim_n = None
        if sim is not None:
            sim = np.asarray(sim)
            mapa = {int(a): int(b) for a, b in zip(canon, sim)}       # el color simétrico es función del color literal
            sim_n = np.array([mapa[int(c)] for c in nuevo], dtype=sim.dtype)
        return _con_color(quipu, nuevo, sim_n)

    def n_distintas(self, quipu: Quipu, B: int = 50, semilla: int = 1) -> int:
        """Cuántas secuencias distintas salen en B barajadas (para saber si el quipu es «no evaluable» con este nulo)."""
        vistas = {tuple(self.generar(quipu, SplitMix64(semilla + b)).color_canon.tolist()) for b in range(B)}
        return len(vistas)


class RotarGrupos(nulos.Nulo):
    """Rota los bordes de grupo. Con más de un grupo, el punto de corte cuenta como borde (hay cambio de grupo)."""
    nombre = "rotar_grupos"
    idea_id = "N1-24"

    def generar(self, quipu: Quipu, rng: SplitMix64) -> Quipu:
        n = quipu.n
        if n < 2:
            return quipu
        s = rng.entero(n)
        fr = quipu.frontera_grupo
        nueva = rotar_frontera(fr, s, union=bool(fr[1:n].any()))
        ordinal = np.concatenate([[0], np.cumsum(nueva[1:n])])[:n].astype(np.int32)
        return replace(quipu, frontera_grupo=nueva, grupo_ordinal=ordinal)


# Registro. N1-28 y N1-26 son ideas del tablero y van a `nulos.REGISTRO_NULOS`. `rotar_grupos` es solo el apoyo del detector N1-24
# (no es una idea aparte: si se registrara con el ID N1-24 taparía al detector en `registro.registradas()`), así que vive
# solo en `NULOS_CANAL`, que es de donde los detectores de bordes sacan su nulo.
NULOS_CANAL: dict[str, nulos.Nulo] = {n.nombre: n for n in (RotarColores(), BarajarColores(), RotarGrupos(), UShuffle())}
for _n in (NULOS_CANAL["rotar_colores"], NULOS_CANAL["barajar_colores"], NULOS_CANAL["ushuffle"]):
    nulos.REGISTRO_NULOS[_n.nombre] = _n
