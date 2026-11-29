"""Esquemas pyarrow de las tablas de resultados (`especificaciones/esquemas.md`).

Cada tabla tiene su esquema y su clave. Las columnas de texto con pocos valores posibles se guardan como
`dictionary<string>` (una categoría).
"""
from __future__ import annotations

import pyarrow as pa

CAT = pa.dictionary(pa.int32(), pa.string())
TS = pa.timestamp("us", tz="UTC")

PUNTAJES = pa.schema([
    ("id_experimento", pa.string()), ("id_ensayo", pa.int32()), ("unidad_id", pa.string()),
    ("clase_unidad", CAT), ("es_plantado", pa.bool_()), ("idea_id", pa.string()), ("plantilla", CAT),
    ("direccion", CAT), ("puntaje", pa.float64()), ("evaluable", pa.bool_()), ("exacto", pa.bool_()),
    ("n_vacios_en_bloques", pa.int32()), ("evidencia_json", pa.string()), ("parte", pa.int32()),
])
CLAVE_PUNTAJES = ["id_experimento", "id_ensayo", "unidad_id", "idea_id", "plantilla", "direccion"]

NULOS = pa.schema([
    ("id_experimento", pa.string()), ("id_ensayo", pa.int32()), ("unidad_id", pa.string()),
    ("clase_unidad", CAT), ("idea_id", pa.string()), ("plantilla", CAT), ("direccion", CAT),
    ("nulo", pa.string()), ("modo", CAT), ("b_hechas", pa.int32()), ("b_mayor_igual", pa.int32()),
    ("media_nula", pa.float64()), ("desv_nula", pa.float64()), ("z", pa.float64()), ("p_valor", pa.float64()),
    ("parado_temprano", pa.bool_()), ("q_bh", pa.float64()), ("p_maxt", pa.float64()), ("semilla_base", pa.int64()),
    ("b_mayor", pa.int32()), ("p_aleatorio", pa.float64()),
])
CLAVE_NULOS = CLAVE_PUNTAJES

MAXIMOS_NULOS = pa.schema([
    ("id_experimento", pa.string()), ("idea_id", pa.string()), ("plantilla", CAT), ("b", pa.int32()),
    ("max_z", pa.float64()), ("unidad_del_max", pa.string()),
])
CLAVE_MAXIMOS = ["id_experimento", "idea_id", "plantilla", "b"]

PLANTADOS = pa.schema([
    ("id_experimento", pa.string()), ("id_ensayo", pa.int32()), ("id_plantado", pa.string()), ("tipo", CAT),
    ("plantilla", CAT), ("nivel_ruido", pa.float64()), ("escala", pa.float64()), ("anfitrion", pa.string()),
    ("inicio", pa.int32()), ("largo", pa.int32()), ("bloques_verdad_json", pa.string()), ("danos_json", pa.string()),
    ("semilla", pa.int64()), ("puesto", pa.int32()), ("z", pa.float64()), ("p_valor", pa.float64()),
    ("en_top5", pa.bool_()), ("bloques_acertados", pa.int32()),
])
CLAVE_PLANTADOS = ["id_experimento", "id_ensayo", "id_plantado"]

METRICAS = pa.schema([
    ("id_experimento", pa.string()), ("idea_id", pa.string()), ("metrica", CAT), ("subconjunto", pa.string()),
    ("valor", pa.float64()), ("ic_bajo", pa.float64()), ("ic_alto", pa.float64()), ("n", pa.int32()),
    ("umbral", pa.float64()), ("aprobado", pa.bool_()), ("compuerta", CAT), ("fecha_utc", TS),
])
CLAVE_METRICAS = ["id_experimento", "idea_id", "metrica", "subconjunto"]

EXPERIMENTOS = pa.schema([
    ("id_experimento", pa.string()), ("ideas", pa.list_(pa.string())), ("tipo", CAT), ("config_yaml", pa.string()),
    ("config_sha256", pa.string()), ("version_codigo", pa.string()), ("imagen", pa.string()), ("corpus", CAT),
    ("tamano", CAT), ("semilla", pa.int64()), ("preregistro_sha256", pa.string()), ("n_partes", pa.int32()),
    ("inicio_utc", TS), ("fin_utc", TS), ("segundos_cpu", pa.float64()), ("costo_estimado_usd", pa.float64()),
    ("huella_salida", pa.string()), ("estado", CAT), ("n_unidades", pa.int32()), ("b_por_unidad", pa.int32()),
    ("segundos_por_unidad", pa.float64()),
])
CLAVE_EXPERIMENTOS = ["id_experimento"]

TABLAS = {"puntajes": (PUNTAJES, CLAVE_PUNTAJES), "nulos": (NULOS, CLAVE_NULOS),
          "maximos_nulos": (MAXIMOS_NULOS, CLAVE_MAXIMOS), "plantados": (PLANTADOS, CLAVE_PLANTADOS),
          "metricas": (METRICAS, CLAVE_METRICAS), "experimentos": (EXPERIMENTOS, CLAVE_EXPERIMENTOS)}


def a_tabla(filas: list[dict], esquema: pa.Schema) -> pa.Table:
    """Convierte una lista de diccionarios en una tabla con el esquema dado (las columnas que faltan quedan null)."""
    columnas = {}
    for campo in esquema:
        valores = [f.get(campo.name) for f in filas]
        if pa.types.is_dictionary(campo.type):
            columnas[campo.name] = pa.array(valores, type=pa.string()).dictionary_encode().cast(campo.type)
        else:
            columnas[campo.name] = pa.array(valores, type=campo.type)
    return pa.table(columnas, schema=esquema)
