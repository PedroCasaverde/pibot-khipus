"""Interfaz común de los detectores.

Un **detector** recibe un quipu y una plantilla y devuelve un `Resultado` con un puntaje continuo (más alto = se
parece más a la plantilla) y la evidencia que lo sostiene. Todo detector se registra con un nombre y con el ID de
su idea en el catálogo (por ejemplo `N0-02`), así el motor puede generar su configuración y el tablero sabe de
cuál se trata.

Los detectores se importan al final de este archivo para que se registren solos.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np

from ..aleatorio import SplitMix64
from ..datos import Quipu
from ..plantillas import Plantilla

DIRECCIONES = ("directa", "invertida")


@dataclass
class Resultado:
    """Lo que devuelve `puntuar`.

    * `puntaje`: T, decimal; `None` si el quipu no es evaluable (el detector no puede responder).
    * `evidencia`: lista de bloques `{"desde", "hasta", "objetivo", "suma", "suma_min", "suma_max",
      "borde_color", "borde_grupo", …}` con `desde` y `hasta` en `orden` 0-basado del quipu original, aunque se
      haya leído al revés.
    * `evaluable`, `exacto` y `n_vacios_en_bloques` son las columnas de la tabla `puntajes`.
    """
    puntaje: float | None
    evidencia: list[dict] = field(default_factory=list)
    evaluable: bool = True
    exacto: bool = False
    n_vacios_en_bloques: int = 0
    direccion: str = "directa"
    detalle: dict = field(default_factory=dict)


class ErrorParametros(ValueError):
    """Un parámetro falta, sobra o tiene un valor que no sirve."""


class Detector:
    """Clase base. Cada detector fija `nombre`, `idea_id` y `ideas`, y sus `PARAMETROS` con valores por defecto."""

    nombre: ClassVar[str] = ""
    idea_id: ClassVar[str] = ""
    ideas: ClassVar[tuple[str, ...]] = ()
    PARAMETROS: ClassVar[dict[str, Any]] = {}

    def __init__(self, parametros: dict | None = None, tolerancia: str = "intervalo", tolerancia_pct: float = 0.05):
        parametros = dict(parametros or {})
        desconocidos = sorted(set(parametros) - set(self.PARAMETROS))
        if desconocidos:
            raise ErrorParametros(f"{self.nombre}: parámetros que no existen: {desconocidos}. "
                                  f"Los válidos son {sorted(self.PARAMETROS)}")
        self.parametros = {**self.PARAMETROS, **parametros}
        if tolerancia not in ("exacta", "intervalo", "relativa", "binaria", "difusa"):
            raise ErrorParametros(f"tolerancia desconocida: {tolerancia}")
        self.tolerancia = tolerancia
        self.tolerancia_pct = float(tolerancia_pct)
        self.validar()

    def validar(self) -> None:
        """Cada detector comprueba aquí sus parámetros."""

    def evaluable(self, quipu: Quipu) -> bool:
        return True

    def puntuar(self, quipu: Quipu, plantilla: Plantilla, direccion: str = "directa") -> Resultado:
        raise NotImplementedError

    def puntuar_barajadas(self, quipu: Quipu, plantilla: Plantilla, semillas: np.ndarray,
                          nulo: str | None = None) -> np.ndarray:
        """Puntaje de la búsqueda completa en cada barajada del nulo `nulo` (por defecto
        `barajar_valores_vacios_fijos`, N1-01).

        Devuelve una matriz B × 2 (lectura directa, lectura invertida). La versión por defecto baraja con
        `nulos.generar` y llama a `puntuar`; los detectores con núcleo en numba la reemplazan por una rápida
        que da el mismo resultado (la prueba lo comprueba).
        """
        from .. import nulos  # import tardío: evita un ciclo
        nulo = nulos.obtener(nulo or nulos.NULO_BASE)
        out = np.empty((len(semillas), 2))
        for b, semilla in enumerate(semillas):
            q = nulo.generar(quipu, SplitMix64(int(semilla)))
            for c, d in enumerate(DIRECCIONES):
                r = self.puntuar(q, plantilla, d)
                out[b, c] = np.nan if r.puntaje is None else r.puntaje
        return out


REGISTRO_DETECTORES: dict[str, type[Detector]] = {}


def registrar_detector(clase: type[Detector]) -> type[Detector]:
    if not clase.nombre or not clase.idea_id:
        raise ValueError("un detector necesita `nombre` e `idea_id`")
    if clase.nombre in REGISTRO_DETECTORES:
        raise ValueError(f"el detector {clase.nombre} ya estaba registrado")
    REGISTRO_DETECTORES[clase.nombre] = clase
    return clase


def obtener(nombre: str, parametros: dict | None = None, **kw) -> Detector:
    if nombre not in REGISTRO_DETECTORES:
        raise KeyError(f"detector no registrado: {nombre}. Hay: {sorted(REGISTRO_DETECTORES)}")
    return REGISTRO_DETECTORES[nombre](parametros, **kw)


def puntuar(quipu: Quipu, plantilla: Plantilla, parametros: dict | None = None, nombre: str = "cadena_ordenada",
            direccion: str = "directa", tolerancia: str = "intervalo") -> Resultado:
    """Atajo con la forma del contrato: `puntuar(quipu, plantilla, parametros) -> Resultado`."""
    return obtener(nombre, parametros, tolerancia=tolerancia).puntuar(quipu, plantilla, direccion)


from . import cadena  # noqa: E402,F401  (se registran al importarse)
from . import bordes  # noqa: E402,F401  (se registran al importarse)


from . import formato  # noqa: E402,F401  (se registran al importarse)

from . import formato_libre  # noqa: E402,F401  (se registran al importarse)

# Copia pública: este registro solo importa los detectores del método final CB-01 (cadena, bordes, formato, formato_libre). El repositorio de trabajo tiene los de todas las ideas probadas.
