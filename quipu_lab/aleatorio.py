"""Generador aleatorio propio (SplitMix64) y barajado de Fisher–Yates.

Se escribe a mano, en dos versiones que dan **exactamente** lo mismo:

* una en Python puro (`SplitMix64`, `barajar_ref`), que sirve de referencia y de interfaz `rng`;
* otra en numba (`barajar_nb`), que es la que corre dentro de las barajadas.

¿Por qué no `numpy.random`? Porque el flujo de números de numpy puede cambiar entre versiones y entre máquinas, y
la reproducibilidad del proyecto (misma configuración y misma semilla, misma huella SHA-256) no puede depender de
eso. SplitMix64 son tres líneas de aritmética entera de 64 bits: da lo mismo en la laptop y en AWS.
"""
from __future__ import annotations

import numba
import numpy as np

_MASCARA = (1 << 64) - 1
_GAMMA = 0x9E3779B97F4A7C15
_M1 = 0xBF58476D1CE4E5B9
_M2 = 0x94D049BB133111EB


class SplitMix64:
    """Generador de números de 64 bits. `siguiente()` da un entero; `entero(n)` da uno en [0, n)."""

    def __init__(self, semilla: int):
        self.estado = int(semilla) & _MASCARA

    def siguiente(self) -> int:
        self.estado = (self.estado + _GAMMA) & _MASCARA
        z = self.estado
        z = ((z ^ (z >> 30)) * _M1) & _MASCARA
        z = ((z ^ (z >> 27)) * _M2) & _MASCARA
        return z ^ (z >> 31)

    def entero(self, n: int) -> int:
        return self.siguiente() % n

    def uniforme(self) -> float:
        """Decimal en [0, 1) con 53 bits."""
        return (self.siguiente() >> 11) / float(1 << 53)

    def barajar(self, lista: list) -> list:
        """Fisher–Yates sobre una copia."""
        a = list(lista)
        for i in range(len(a) - 1, 0, -1):
            j = self.entero(i + 1)
            a[i], a[j] = a[j], a[i]
        return a


def barajar_ref(valores, semilla: int) -> np.ndarray:
    """Versión de referencia (Python puro) del barajado que hace `barajar_nb`."""
    return np.array(SplitMix64(semilla).barajar(list(valores)), dtype=np.float64)


@numba.njit(cache=True)
def _siguiente(estado):
    estado[0] = estado[0] + np.uint64(0x9E3779B97F4A7C15)
    z = estado[0]
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@numba.njit(cache=True)
def barajar_nb(vals, semilla):
    """Fisher–Yates en el lugar, con la misma secuencia que `SplitMix64.barajar`."""
    estado = np.empty(1, dtype=np.uint64)
    estado[0] = semilla
    for i in range(len(vals) - 1, 0, -1):
        j = np.int64(_siguiente(estado) % np.uint64(i + 1))
        t = vals[i]
        vals[i] = vals[j]
        vals[j] = t
