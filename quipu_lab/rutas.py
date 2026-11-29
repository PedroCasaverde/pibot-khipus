"""Rutas del proyecto y utilidades comunes (huellas, semillas).

Todo el motor usa estas rutas, para que el mismo código corra en la laptop y dentro del contenedor.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

# En el contenedor, el código vive en /app; en la laptop, en la raíz del proyecto.
RAIZ = Path(os.environ.get("QUIPU_RAIZ", Path(__file__).resolve().parents[1]))
SQLITE = RAIZ / "recursos" / "sqlite" / "quipus_hackathon.sqlite"
# En el contenedor, /app es de solo lectura para el usuario `runner`: la imagen pone QUIPU_SALIDAS=/tmp/salidas
# (etapa 1, primera corrida en AWS: sin esto, bajar los limpios de S3 fallaba con PermissionError en /app/salidas).
SALIDAS = Path(os.environ.get("QUIPU_SALIDAS", RAIZ / "salidas"))
LIMPIOS = SALIDAS / "limpios"
CONFIGS = RAIZ / "configs"
ESPECIFICACIONES = RAIZ / "especificaciones"
TABLERO = ESPECIFICACIONES / "tablero-ideas.csv"
PREREGISTRO = ESPECIFICACIONES / "preregistro.yaml"


def sha256_texto(texto: str) -> str:
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()


def sha256_archivo(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def semilla_barajada(semilla: int, codigo_qu: str, b: int) -> int:
    """Semilla de 64 bits de la barajada `b` del quipu `codigo_qu`: SHA-256(semilla, codigo_qu, b).

    No depende de la parte ni del orden en que se procesen los quipus, así un reintento da lo mismo.
    """
    h = hashlib.sha256(f"{int(semilla)}|{codigo_qu}|{int(b)}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little")


def semilla_para(semilla: int, *partes) -> int:
    """Semilla de 64 bits derivada de la semilla raíz y de una lista de palabras o números."""
    clave = "|".join([str(int(semilla))] + [str(p) for p in partes])
    return int.from_bytes(hashlib.sha256(clave.encode("utf-8")).digest()[:8], "little")


def json_compacto(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
