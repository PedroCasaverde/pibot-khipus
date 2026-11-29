"""N3-11 «Huellas por winnowing para duplicados y fragmentos» (oleada O5).

**Hipótesis (una frase):** si dos fichas son el mismo quipu (dos lecturas, un fragmento o el mismo quipu leído desde el otro
extremo), comparten tramos de valores seguidos en el mismo orden, y eso se ve con huellas de k valores seguidos aunque haya ruido.

**Qué es una huella (explicado simple).** Se parte el quipu en trozos de k cuerdas seguidas (k-gramas). A cada trozo se le saca un
número («hash»): el mismo trozo da siempre el mismo número. Guardar todos los números sería mucho; el *winnowing* (el método de
los detectores de plagio, Schleimer et al. 2003) mira ventanas de w trozos seguidos y se queda con el número más chico de cada
ventana. Con eso queda cerca de una huella de cada (w + 1)/2 trozos, y se garantiza que todo tramo común de al menos w + k − 1
cuerdas deja al menos una huella común. Dos quipus se parecen si comparten muchas huellas.

**Reglas que no se negocian (de la ficha y de REGLAS §6):**
* Una cuerda sin valor **nunca** es un 0. Con `vacios` = «saltar» (principal) se lee la secuencia de las cuerdas **con valor** (el
  34 % de las cuerdas del corpus está vacío, y con trozos de 5 cuerdas seguidas y con valor solo quedaría el 12 % de los trozos);
  con «romper» un trozo no puede contener una cuerda vacía. La elección se hizo con los gemelos sintéticos y los controles
  barajados (`herramientas/barrido_o5.py`), sin mirar los pares reales.
* Un trozo necesita al menos `min_distintos` valores distintos (rachas como 1, 1, 1… crean huellas comunes por casualidad; el
  perfil de datos también lo exigió).
* Se compara el quipu leído de frente **y** al revés (lecturas invertidas, TD-08); el puntaje es el mayor de los dos.

**Puntaje de un candidato:** de las huellas comunes entre la consulta y el candidato (`compartidas`), `contencion` las divide entre
el menor de los dos conjuntos de huellas (sirve para fragmentos) y `coseno` entre la raíz del producto (castiga a los candidatos
diminutos). Con menos de `min_compartidas` huellas comunes el puntaje es 0.

**Qué mide su nulo:** el control es el mismo quipu **barajado** (los mismos valores en otro orden, `barajar_valores_vacios_fijos`):
conserva la lista de valores y la posición de los vacíos y destruye el orden, que es lo que la huella lee. El mejor puntaje de un
barajado contra todo el corpus es el «azar» de este detector.

**Cómo podría engañarnos.** (1) Quipus con mucha repetición de valores chicos comparten huellas sin ser el mismo quipu: se
atenúa con `min_distintos`, se ve en los controles. (2) Dos quipus distintos pero de la misma contabilidad (el caso que se busca
con las sumas) **no** comparten huellas: este detector solo encuentra copias, no homólogos. (3) Los gemelos sintéticos salen del
mismo generador (`plantados._gemelo`) que los estropea con el ruido de la calibración: por eso se reportan aparte los pares reales.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .datos import Quipu

MODULO = (1 << 61) - 1
BASE = 1_000_003
# Valores elegidos con el barrido de `herramientas/barrido_o5.py` (36 combinaciones; solo gemelos sintéticos y 1000 barajados de control):
# la mayor suma de AUC con ruido de 20 % y de 30 %, con gemelo@1 ≥ 0,80 con ruido de 10 % y falsas marcas ≤ 0,01. Con w = 1 se usan todas las
# huellas (sin submuestreo): con unos 600 quipus el winnowing con w ≥ 2 pierde sensibilidad y no ahorra nada; `w` queda como parámetro para
# corpus grandes (donde sí sirve) y para repetir el barrido.
PARAMETROS = {"k": 4, "w": 1, "min_distintos": 3, "min_compartidas": 2, "normalizacion": "coseno", "vacios": "saltar"}
NORMALIZACIONES = ("contencion", "coseno", "ninguna", "idf")
VACIOS = ("romper", "saltar")


def _enteros(valor: np.ndarray) -> list[int | None]:
    """Valores como enteros; una cuerda vacía es `None` (nunca 0)."""
    return [None if v != v else int(round(float(v))) for v in valor]


def hash_kgrama(trozo: tuple[int, ...]) -> int:
    """Número del trozo: hash polinómico módulo 2⁶¹ − 1 (determinista; no depende de `hash()` de Python)."""
    h = 0
    for v in trozo:
        h = (h * BASE + (v + 7)) % MODULO
    return h


def hashes_de_kgramas(valor: np.ndarray, k: int, min_distintos: int, vacios: str = "saltar") -> tuple[list[int | None], list[int]]:
    """Hash de cada trozo de k cuerdas seguidas y la posición (cuerda del quipu original) en que empieza cada trozo.
    Un trozo sin hash (`None`) tiene menos de `min_distintos` valores distintos.

    * `vacios` = «saltar» (principal): se lee solo la secuencia de cuerdas **con valor** (los vacíos se quitan, no valen 0). La lista
      es compacta: un trozo por cada k cuerdas con valor seguidas, y su posición es la de su primera cuerda en el quipu original.
    * `vacios` = «romper»: un trozo no puede contener una cuerda vacía; hay un trozo por cada cuerda de inicio (con `None` donde no se puede)."""
    if vacios not in VACIOS:
        raise ValueError(f"vacios debe ser uno de {VACIOS}")
    if vacios == "saltar":
        pos = [i for i, x in enumerate(valor) if x == x]
        sec = [int(round(float(valor[i]))) for i in pos]
        hs: list[int | None] = []
        ps: list[int] = []
        for j in range(len(sec) - k + 1):
            trozo = sec[j:j + k]
            hs.append(hash_kgrama(tuple(trozo)) if len(set(trozo)) >= min_distintos else None)
            ps.append(pos[j])
        return hs, ps
    v = _enteros(valor)
    out: list[int | None] = []
    for i in range(len(v) - k + 1):
        trozo = v[i:i + k]
        out.append(None if any(x is None for x in trozo) or len(set(trozo)) < min_distintos else hash_kgrama(tuple(trozo)))
    return out, list(range(len(out)))


def winnowing(hashes: list[int | None], w: int, posiciones: list[int] | None = None) -> dict[int, list[int]]:
    """Huellas: en cada ventana de w trozos seguidos se elige el hash menor (el de más a la derecha si hay empate; los trozos sin
    hash no cuentan). Devuelve huella → posiciones de inicio (en `posiciones`, o el índice del trozo) en que se eligió."""
    huellas: dict[int, list[int]] = {}
    n = len(hashes)
    if n == 0:
        return huellas
    posiciones = list(range(n)) if posiciones is None else posiciones
    ancho = min(w, n)
    for i in range(n - ancho + 1):
        ventana = [(h, j) for j, h in enumerate(hashes[i:i + ancho], start=i) if h is not None]
        if not ventana:
            continue
        menor = min(h for h, _ in ventana)
        j = max(j for h, j in ventana if h == menor)
        lugares = huellas.setdefault(menor, [])
        if posiciones[j] not in lugares:
            lugares.append(posiciones[j])
    return huellas


def huellas_de(valor: np.ndarray, k: int = 5, w: int = 4, min_distintos: int = 3, vacios: str = "saltar") -> dict[int, list[int]]:
    hs, ps = hashes_de_kgramas(valor, k, min_distintos, vacios)
    return winnowing(hs, w, ps)


@dataclass
class Coincidencia:
    """Un candidato del ranking. `desde` y `hasta` son el tramo del **candidato** (en su orden de lectura de frente)
    que comparte huellas con la consulta; `sentido` es «directo» o «invertido»."""
    unidad_id: str
    codigo_qu: str
    puntaje: float
    compartidas: int
    sentido: str
    desde: int = -1
    hasta: int = -1


@dataclass
class IndiceDuplicados:
    """Índice de huellas de un corpus: huella → unidades que la tienen. Se construye una vez; se consulta con `buscar`."""
    k: int = PARAMETROS["k"]
    w: int = PARAMETROS["w"]
    min_distintos: int = PARAMETROS["min_distintos"]
    min_compartidas: int = PARAMETROS["min_compartidas"]
    normalizacion: str = PARAMETROS["normalizacion"]
    vacios: str = PARAMETROS["vacios"]
    unidades: list[Quipu] = field(default_factory=list)
    huellas: list[dict[int, list[int]]] = field(default_factory=list)
    posteo: dict[int, list[int]] = field(default_factory=dict)
    valoradas: list[np.ndarray] = field(default_factory=list)   # posiciones de las cuerdas con valor de cada unidad

    def __post_init__(self):
        if self.normalizacion not in NORMALIZACIONES:
            raise ValueError(f"normalizacion debe ser una de {NORMALIZACIONES}")
        if self.k < 2 or self.w < 1 or not 1 <= self.min_distintos <= self.k or self.min_compartidas < 1:
            raise ValueError("parámetros de huellas no válidos")

    @classmethod
    def construir(cls, corpus: list[Quipu], **parametros) -> "IndiceDuplicados":
        ind = cls(**parametros)
        for q in sorted(corpus, key=lambda q: q.unidad_id):
            f = huellas_de(q.valor, ind.k, ind.w, ind.min_distintos, ind.vacios)
            idx = len(ind.unidades)
            ind.unidades.append(q)
            ind.huellas.append(f)
            ind.valoradas.append(np.flatnonzero(~np.isnan(q.valor)))
            for h in f:
                ind.posteo.setdefault(h, []).append(idx)
        return ind

    def _fin_de_trozo(self, idx: int, inicio: int) -> int:
        """Última cuerda del trozo que empieza en `inicio` en la unidad `idx`: con «saltar» el trozo abarca k cuerdas **con valor**."""
        if self.vacios == "romper":
            return inicio + self.k - 1
        pos = self.valoradas[idx]
        j = int(np.searchsorted(pos, inicio))
        return int(pos[min(j + self.k - 1, len(pos) - 1)])

    def _idf(self, h: int) -> float:
        """Rareza de una huella: log(N / unidades que la tienen). Una huella que aparece en muchos quipus (patrones repetidos como
        40, 40, 60, 40, 20) vale poco; una que solo tienen dos quipus vale mucho."""
        return float(np.log(len(self.unidades) / max(1, len(self.posteo.get(h, ())))))

    def _puntaje(self, compartidas: int, n_consulta: int, n_candidato: int, peso: float | None = None) -> float:
        if compartidas < self.min_compartidas or n_consulta == 0 or n_candidato == 0:
            return 0.0
        if self.normalizacion == "idf":
            return float(peso)
        if self.normalizacion == "ninguna":
            return float(compartidas)
        if self.normalizacion == "contencion":
            return compartidas / min(n_consulta, n_candidato)
        return compartidas / float(np.sqrt(n_consulta * n_candidato))

    def buscar(self, valor: np.ndarray, excluir_qu: str | None = None, tope: int | None = None) -> list[Coincidencia]:
        """Candidatos del corpus ordenados de mayor a menor puntaje (empates: más huellas compartidas, después la unidad).
        Cada candidato lleva el mejor de los dos sentidos. Los candidatos sin ninguna huella común no aparecen."""
        res: dict[int, Coincidencia] = {}
        for sentido, v in (("directo", valor), ("invertido", valor[::-1])):
            fq = huellas_de(v, self.k, self.w, self.min_distintos, self.vacios)
            cuenta: dict[int, int] = {}
            peso: dict[int, float] = {}
            for h in fq:
                w_h = self._idf(h) if self.normalizacion == "idf" else 0.0
                for idx in self.posteo.get(h, ()):
                    cuenta[idx] = cuenta.get(idx, 0) + 1
                    peso[idx] = peso.get(idx, 0.0) + w_h
            for idx, c in cuenta.items():
                q = self.unidades[idx]
                if excluir_qu is not None and q.codigo_qu == excluir_qu:
                    continue
                p = self._puntaje(c, len(fq), len(self.huellas[idx]), peso[idx])
                previo = res.get(idx)
                if previo is None or (p, c) > (previo.puntaje, previo.compartidas):
                    comunes = [pos for h in fq if h in self.huellas[idx] for pos in self.huellas[idx][h]]
                    desde = min(comunes) if comunes else -1
                    hasta = self._fin_de_trozo(idx, max(comunes)) if comunes else -1
                    res[idx] = Coincidencia(q.unidad_id, q.codigo_qu, p, c, sentido, desde, hasta)
        orden = sorted(res.values(), key=lambda m: (-m.puntaje, -m.compartidas, m.unidad_id))
        return orden[:tope] if tope else orden

    def mejor_puntaje(self, valor: np.ndarray, excluir_qu: str | None = None) -> float:
        b = self.buscar(valor, excluir_qu, tope=1)
        return b[0].puntaje if b else 0.0


def pares_del_corpus(ind: IndiceDuplicados, umbral: float) -> list[dict]:
    """Todos contra todos: los pares de quipus distintos (por `codigo_qu`) cuyo puntaje, mirado desde cualquiera de los dos,
    llega al umbral. Devuelve filas con el par ordenado, el puntaje (el mayor de los dos sentidos de consulta), las huellas
    compartidas y el sentido."""
    mejor: dict[tuple[str, str], dict] = {}
    for q in ind.unidades:
        for m in ind.buscar(q.valor, excluir_qu=q.codigo_qu):
            if m.puntaje < umbral:
                break
            a, b = sorted((q.codigo_qu, m.codigo_qu))
            previo = mejor.get((a, b))
            if previo is None or m.puntaje > previo["puntaje"]:
                mejor[(a, b)] = {"a": a, "b": b, "puntaje": m.puntaje, "compartidas": m.compartidas, "sentido": m.sentido,
                                 "unidad_a": q.unidad_id, "unidad_b": m.unidad_id}
    return sorted(mejor.values(), key=lambda r: (-r["puntaje"], r["a"], r["b"]))
