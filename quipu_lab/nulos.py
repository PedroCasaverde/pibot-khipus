"""Nulos: formas de barajar un quipu para saber qué tan fácil es el azar.

Un **nulo** responde «¿qué puntaje sacaría este quipu si no tuviera estructura?». Se fabrican muchos quipus
barajados con las mismas piezas (los mismos valores) y se compara el puntaje real contra los barajados. Interfaz:

    nulo.generar(quipu, rng) -> quipu

donde `rng` es un `SplitMix64` (el generador propio del proyecto, que da lo mismo en cualquier máquina).

Nulos que hay (O1 y O2):

* `barajar_valores_vacios_fijos` (N1-01): los valores se permutan entre las cuerdas con valor; los vacíos, colores y grupos
  quedan en su sitio. Es el nulo base de la O1.
* `barajar_valores_colores_fijos` (N1-27): el mismo barajado, con otro nombre. Sirve para medir Δ = T real − media barajada.
* `barajar_dentro_de_grupo` (N1-30 b): los valores se permutan **solo dentro de cada grupo físico**. Conserva el total de cada
  grupo, así que conserva las sumas «de grupo» que tienen los quipus contables.
* `barajar_orden_de_grupos` (N1-30 a): los grupos enteros cambian de lugar (con sus cuerdas, valores y vacíos). Conserva todo lo
  que pasa **dentro** de un grupo y rompe el orden entre grupos. Con un solo grupo no baraja nada: cae a N1-01.
* `generador_contable` (N4-06): quipu «contable cualquiera». Cada valor se reemplaza por uno tomado al azar del corpus con la
  misma clase (múltiplo de 10 o no, y la misma banda de tamaño). Conserva el largo, los vacíos, los grupos y la «textura» de
  redondez y de tamaño de cada posición; **cambia los valores** y, con ellos, todas las sumas.

Cada nulo trae también `args_numba(quipu)`: los arreglos que usa la versión rápida de `nucleo.py`. Las pruebas comprueban que la
versión rápida y la de referencia (`generar`) dan exactamente lo mismo.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from . import rutas
from .aleatorio import SplitMix64
from .datos import Quipu

NULO_BASE = "barajar_valores_vacios_fijos"

# Bandas de tamaño del generador contable (N4-06): [0,10) [10,40) [40,100) [100,300) [300,1000) [1000,∞).
# Se fijaron antes de mirar ningún resultado y no se ajustan.
CORTES_BANDA = np.array([10.0, 40.0, 100.0, 300.0, 1000.0])
N_CLASES = 2 * (len(CORTES_BANDA) + 1)


@dataclass
class ArgsNumba:
    """Lo que necesita la versión rápida (`nucleo.barajadas_*_nulo_nb`). `tipo` 0 = N1-01 (las funciones de siempre)."""
    tipo: int = 0
    seg_ini: np.ndarray = None
    seg_fin: np.ndarray = None
    clase: np.ndarray = None
    pool: np.ndarray = None
    off: np.ndarray = None

    def __post_init__(self):
        vacio_i = np.zeros(0, dtype=np.int64)
        self.seg_ini = vacio_i if self.seg_ini is None else np.asarray(self.seg_ini, dtype=np.int64)
        self.seg_fin = vacio_i if self.seg_fin is None else np.asarray(self.seg_fin, dtype=np.int64)
        self.clase = vacio_i if self.clase is None else np.asarray(self.clase, dtype=np.int64)
        self.pool = np.zeros(0) if self.pool is None else np.asarray(self.pool, dtype=np.float64)
        self.off = np.zeros(1, dtype=np.int64) if self.off is None else np.asarray(self.off, dtype=np.int64)


def segmentos_de_grupo(quipu: Quipu) -> tuple[np.ndarray, np.ndarray]:
    """Los grupos físicos del quipu como tramos [ini, fin): se parten donde `frontera_grupo` es verdadera y, además, cada cuerda sin
    grupo (`grupo_ordinal` = −1, el 0,3 % de las cuerdas) forma un grupo de una cuerda, como pide la ficha de N1-30. (Sin esto, una
    cuerda sin grupo pegaba a sus dos vecinos en un solo tramo: lo encontró la revisión independiente.)"""
    n = quipu.n
    sin = quipu.grupo_ordinal < 0
    ini = [0] + [k for k in range(1, n) if quipu.frontera_grupo[k] or sin[k] or sin[k - 1]]
    fin = ini[1:] + [n]
    return np.array(ini, dtype=np.int64), np.array(fin, dtype=np.int64)


class Nulo:
    nombre = ""
    idea_id = ""

    def generar(self, quipu: Quipu, rng: SplitMix64) -> Quipu:
        raise NotImplementedError

    def args_numba(self, quipu: Quipu) -> ArgsNumba:
        raise NotImplementedError(f"el nulo {self.nombre} no tiene versión rápida")

    @property
    def usa_fronteras_fijas(self) -> bool:
        """Verdadero si las fronteras de color y de grupo quedan en su sitio al barajar (todos menos permutar grupos)."""
        return True


class BarajarValoresVaciosFijos(Nulo):
    """N1-01: permuta los valores entre las posiciones con valor de la ficha y deja los vacíos en su sitio.

    Conserva: el multiconjunto de valores, la posición de los vacíos (con su rango), los colores, los grupos y la
    longitud. Cambia: qué valor queda en cada cuerda con valor.
    """
    nombre = NULO_BASE
    idea_id = "N1-01"

    def generar(self, quipu: Quipu, rng: SplitMix64) -> Quipu:
        idx = np.flatnonzero(~np.isnan(quipu.valor))
        valores = rng.barajar([float(x) for x in quipu.valor[idx]])
        nuevo = quipu.valor.copy()
        nuevo[idx] = valores
        return quipu.con_valores(nuevo)

    def args_numba(self, quipu: Quipu) -> ArgsNumba:
        return ArgsNumba(tipo=0)


class BarajarValoresColoresFijos(BarajarValoresVaciosFijos):
    """N1-27: es N1-01 con otro nombre (los colores y los vacíos ya quedan fijos). Existe para escribir el resultado como
    Δ = T(original) − media de T con valores barajados. Una prueba comprueba que da exactamente las mismas barajadas."""
    nombre = "barajar_valores_colores_fijos"
    idea_id = "N1-27"


class BarajarDentroDeGrupo(Nulo):
    """N1-30 (b): permuta los valores **solo dentro de cada grupo físico**; los vacíos se quedan en su sitio.

    Conserva: lo que conserva N1-01 y además el multiconjunto de valores **de cada grupo** (por tanto su total) y el tamaño de
    cada grupo. Cambia: el orden de las cuerdas dentro del grupo. Con un solo grupo es N1-01 (mismas barajadas).
    Se gasta el generador grupo por grupo, en el orden del quipu.
    """
    nombre = "barajar_dentro_de_grupo"
    idea_id = "N1-30"

    def generar(self, quipu: Quipu, rng: SplitMix64) -> Quipu:
        nuevo = quipu.valor.copy()
        ini, fin = segmentos_de_grupo(quipu)
        for a, b in zip(ini, fin):
            idx = [k for k in range(a, b) if not np.isnan(quipu.valor[k])]
            vals = rng.barajar([float(quipu.valor[k]) for k in idx])
            for k, v in zip(idx, vals):
                nuevo[k] = v
        return quipu.con_valores(nuevo)

    def args_numba(self, quipu: Quipu) -> ArgsNumba:
        ini, fin = segmentos_de_grupo(quipu)
        return ArgsNumba(tipo=1, seg_ini=ini, seg_fin=fin)


class BarajarOrdenDeGrupos(Nulo):
    """N1-30 (a): permuta el **orden de los grupos enteros**; cada cuerda viaja con su valor, su rango de vacío, su color y su
    posición. Si el quipu tiene un solo grupo no baraja nada, así que cae a N1-01 (regla fijada antes de mirar resultados).

    Conserva: el multiconjunto de valores, el orden dentro de cada grupo, los totales de grupo, los vacíos (con su rango). Cambia:
    el orden entre grupos (y con él qué cuerdas son vecinas en los bordes de grupo). Las fronteras de grupo y de color se
    recalculan para el orden nuevo.
    """
    nombre = "barajar_orden_de_grupos"
    idea_id = "N1-30"

    @property
    def usa_fronteras_fijas(self) -> bool:
        return False

    def generar(self, quipu: Quipu, rng: SplitMix64) -> Quipu:
        ini, fin = segmentos_de_grupo(quipu)
        if len(ini) < 2:
            return BarajarValoresVaciosFijos().generar(quipu, rng)
        orden = rng.barajar(list(range(len(ini))))
        perm = np.concatenate([np.arange(ini[g], fin[g]) for g in orden])
        n = quipu.n
        # fronteras: las de grupo caen donde termina cada grupo en el orden nuevo; las de color, donde cambia el color canónico
        fg = np.zeros(n + 1, dtype=bool)
        fg[0] = fg[n] = True
        pos = 0
        for g in orden[:-1]:
            pos += int(fin[g] - ini[g])
            fg[pos] = True
        cc = quipu.color_canon[perm]
        fc = np.zeros(n + 1, dtype=bool)
        fc[0] = fc[n] = True
        if n > 1:
            fc[1:n] = (cc[1:] != cc[:-1]) & (cc[1:] >= 0) & (cc[:-1] >= 0)
        extra = {k: (v[perm] if isinstance(v, np.ndarray) and len(v) == n else v) for k, v in quipu.extra.items()}
        return replace(quipu, valor=quipu.valor[perm], vmin=quipu.vmin[perm], vmax=quipu.vmax[perm], frontera_color=fc,
                       frontera_grupo=fg, color_canon=cc, grupo_ordinal=quipu.grupo_ordinal[perm],
                       grupo_inicio_cm=quipu.grupo_inicio_cm[perm], longitud_cm=quipu.longitud_cm[perm],
                       posicion=quipu.posicion[perm], extra=extra)

    def args_numba(self, quipu: Quipu) -> ArgsNumba:
        ini, fin = segmentos_de_grupo(quipu)
        if len(ini) < 2:
            return ArgsNumba(tipo=0)
        return ArgsNumba(tipo=2, seg_ini=ini, seg_fin=fin)


def clase_de_valores(valor: np.ndarray) -> np.ndarray:
    """Clase de cada valor para el generador contable: 2 × banda de tamaño + (1 si es múltiplo de 10). Los vacíos valen 0."""
    v = np.nan_to_num(np.asarray(valor, dtype=np.float64), nan=0.0)
    banda = np.searchsorted(CORTES_BANDA, v, side="right")
    redondo = (np.mod(v, 10.0) == 0).astype(np.int64)
    return (2 * banda + redondo).astype(np.int64)


def reserva_de_valores(valores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """De una lista de valores a la reserva por clase: (valores ordenados por clase conservando su orden de llegada, offsets)."""
    valores = np.asarray(valores, dtype=np.float64)
    valores = valores[~np.isnan(valores)]
    c = clase_de_valores(valores)
    orden = np.argsort(c, kind="stable")
    off = np.zeros(N_CLASES + 1, dtype=np.int64)
    off[1:] = np.cumsum(np.bincount(c, minlength=N_CLASES))
    return valores[orden], off


def clase_efectiva(clase: np.ndarray, off: np.ndarray) -> np.ndarray:
    """Si la reserva no tiene ningún valor de una clase, la posición usa la clase más cercana que sí tenga (la de menor índice en un
    empate). Con la reserva del corpus no pasa; protege a los plantados con daños raros y a las reservas de prueba."""
    tam = np.diff(off)
    if (tam[clase] > 0).all():
        return clase
    vivas = np.flatnonzero(tam > 0)
    mapa = np.array([vivas[np.argmin(np.abs(vivas - c))] for c in range(len(tam))], dtype=np.int64)
    return mapa[clase]


_RESERVA_CORPUS: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def reserva_del_corpus(corpus: str = "oficial") -> tuple[np.ndarray, np.ndarray]:
    """Reserva de valores de las fichas elegibles del corpus, en orden de `unidad_id` (determinista). Se carga una vez."""
    if corpus not in _RESERVA_CORPUS:
        from . import datos
        qs = sorted([q for q in datos.cargar_quipus(corpus) if q.elegible], key=lambda q: q.unidad_id)
        _RESERVA_CORPUS[corpus] = reserva_de_valores(np.concatenate([q.valor for q in qs]))
    return _RESERVA_CORPUS[corpus]


class GeneradorContable(Nulo):
    """N4-06: quipu sintético «contable cualquiera». Cada valor se reemplaza por uno al azar de la reserva del corpus oficial de su
    misma clase (múltiplo de 10 o no, por banda de tamaño). Toda clase con valores en una ficha elegible tiene al menos uno en la
    reserva, porque la reserva sale de las fichas elegibles (y los plantados vienen de anfitriones elegibles).

    Conserva: el largo, los vacíos (con su rango), los colores, los grupos y la clase de cada posición (cuántas cuerdas redondas y
    de qué tamaño hay en cada lugar). **No conserva** los valores ni sus sumas: es un quipu que se ve contable pero sin nada del
    quipu original. Es el nulo más duro de ganar y el más ciego a lo que el quipu tenga de propio; la prueba de que no es
    demasiado duro es que los plantados sigan saliendo.
    """
    nombre = "generador_contable"
    idea_id = "N4-06"

    def __init__(self, reserva: tuple[np.ndarray, np.ndarray] | None = None):
        self._reserva = reserva

    def reserva(self) -> tuple[np.ndarray, np.ndarray]:
        return self._reserva if self._reserva is not None else reserva_del_corpus("oficial")

    def generar(self, quipu: Quipu, rng: SplitMix64) -> Quipu:
        pool, off = self.reserva()
        clase = clase_efectiva(clase_de_valores(quipu.valor), off)
        nuevo = quipu.valor.copy()
        for i in range(quipu.n):
            if np.isnan(quipu.valor[i]):
                continue
            c = int(clase[i])
            tam = int(off[c + 1] - off[c])
            nuevo[i] = pool[int(off[c]) + rng.siguiente() % tam]
        return quipu.con_valores(nuevo)

    def args_numba(self, quipu: Quipu) -> ArgsNumba:
        pool, off = self.reserva()
        return ArgsNumba(tipo=3, clase=clase_efectiva(clase_de_valores(quipu.valor), off), pool=pool, off=off)


REGISTRO_NULOS: dict[str, Nulo] = {n.nombre: n for n in (
    BarajarValoresVaciosFijos(), BarajarValoresColoresFijos(), BarajarDentroDeGrupo(), BarajarOrdenDeGrupos(),
    GeneradorContable())}


def obtener(nombre: str) -> Nulo:
    if nombre not in REGISTRO_NULOS:
        raise KeyError(f"nulo no registrado: {nombre}. Hay: {sorted(REGISTRO_NULOS)}")
    return REGISTRO_NULOS[nombre]


def semillas_barajadas(semilla: int, clave: str, desde: int, hasta: int) -> np.ndarray:
    """Semillas (uint64) de las barajadas desde, …, hasta − 1 de la unidad `clave`: SHA-256(semilla, clave, b)."""
    return np.array([rutas.semilla_barajada(semilla, clave, b) for b in range(desde, hasta)], dtype=np.uint64)
