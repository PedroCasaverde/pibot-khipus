"""Configuración común de las pruebas."""
import sys
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from quipu_lab import datos, rutas  # noqa: E402

HAY_DATOS = rutas.SQLITE.exists()
necesita_datos = pytest.mark.skipif(not HAY_DATOS, reason="no están los datos del reto en recursos/ (no van a git)")

VALORES_FICHA = [400, 400, 150, 150, 200, 200, 120, 60, 120, 60, 400, 40, 240, 40, 40, 40, 60, 40, 40, 40, 40, 68, 40, 40, 500, 500]


def quipu_de(valores, vmax_vacio: float = 1000.0, borde_color=None, borde_grupo=None, unidad="X/KH0"):
    """Un `Quipu` sintético a partir de una lista de valores (None o nan = vacío)."""
    v = np.array([np.nan if x is None else x for x in valores], dtype=np.float64)
    n = len(v)
    vacio = np.isnan(v)
    vmin = np.where(vacio, 0.0, v)
    vmax = np.where(vacio, vmax_vacio, v)

    def fronteras(b):
        f = np.zeros(n + 1, dtype=bool)
        f[0] = f[n] = True
        if b is not None:
            for k in b:
                f[k] = True
        else:
            f[:] = True
        return f

    qu, kh = unidad.split("/")
    return datos.Quipu(unidad, qu, kh, v, vmin, vmax, fronteras(borde_color), fronteras(borde_grupo),
                       np.zeros(n, np.int32), np.zeros(n, np.int32), np.zeros(n), np.full(n, np.nan),
                       np.arange(n, dtype=np.int32))


@pytest.fixture(scope="session")
def ficha_q():
    return quipu_de(VALORES_FICHA)


@pytest.fixture(scope="session")
def limpios():
    if not HAY_DATOS:
        pytest.skip("no están los datos del reto")
    return datos.leer_limpios()


@pytest.fixture(scope="session")
def corpus(limpios):
    return datos.a_quipus(limpios)
