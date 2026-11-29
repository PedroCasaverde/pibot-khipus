"""Plantillas del modelo de Huánuco.

* `ficha_QU10001`: las 26 cuerdas de la ficha, con la descomposición de la web oficial. Es la plantilla
  **principal** (TP-07, resuelta el 27-nov-2026): Alejo Rojas explicó que las cuerdas 9 y 10 (120 y 60) son el oro
  y la plata, que en el documento de 1549 están en otra respuesta y que se restituyeron a su lugar por la
  repetición 120-60-120-60. Ojo: la web oficial llama «QU1001» a esta ficha, que antes era QU10001.
* `papel_1549`: variante con las entradas del texto de 1549, sin las cuerdas 9 y 10, con la sal (cuerda 16) en 60
  y los cargadores (cuerda 23) en 80. Los números salen de `reports/_fuentes_documento_maestro/full_check.md`.
* `senuelo_<k>`: plantillas falsas de redondez parecida (diseño §2bis, N1-38) para medir la especificidad.

Una plantilla se describe con:

* `cuerdas`: lista de `(numero, valor, color_ascher, grupo_fisico, en_sumas)`. `numero` es texto porque hay
  subsidiarias (`3.1`, `4.1`). Las subsidiarias y las cuerdas 22–24 quedan fuera de las sumas.
* `listas`: las dos listas de la contabilidad (`estatal`, `local`) como lista de bloques `(nombre, cuerdas, objetivo)`.
* `cadenas`: lo que consume el detector, en el formato del YAML: objetivos en orden, y `{aparte: 500}` para un
  bloque separado que puede estar lejos.
* `grupos_fisicos`: los grupos de la ficha, con su inicio y su espacio en cm (los datos de la lámina de la charla).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import datos, rutas


@dataclass(frozen=True)
class Cuerda:
    numero: str
    valor: int
    color_ascher: str
    grupo_fisico: int | None
    en_sumas: bool


@dataclass(frozen=True)
class Bloque:
    nombre: str
    lista: str
    cuerdas: tuple[str, ...]
    objetivo: int


@dataclass(frozen=True)
class GrupoFisico:
    numero: int
    cuerdas: tuple[str, ...]
    inicio_cm: float
    espacio_cm: float


@dataclass(frozen=True)
class Plantilla:
    nombre: str
    cuerdas: tuple[Cuerda, ...]
    bloques: tuple[Bloque, ...]
    cadenas: dict
    grupos_fisicos: tuple[GrupoFisico, ...] = ()
    notas: str = ""

    def cuerdas_en_sumas(self) -> list[Cuerda]:
        return [c for c in self.cuerdas if c.en_sumas]

    def secuencia_valores(self) -> list[int]:
        """Valores de las cuerdas principales (sin subsidiarias), en el orden de la ficha."""
        return [c.valor for c in self.cuerdas if "." not in c.numero]

    def secuencia_colores(self) -> list[str]:
        return [c.color_ascher for c in self.cuerdas if "." not in c.numero]

    def secuencia_canonica_colores(self, regla: str = "literal") -> list[int]:
        """Forma canónica de colores (N2-05) de las cuerdas principales."""
        return datos.canonicos_colores(self.secuencia_colores(), regla)

    def suma_lista(self, lista: str) -> int:
        return sum(b.objetivo for b in self.bloques if b.lista == lista)


# ---------------------------------------------------------------------------------------------------------
# Ficha QU10001 (de recursos/huanuco-QU10001.csv; la ficha completa está en recursos/ficha-QU10001-completa.csv)
# ---------------------------------------------------------------------------------------------------------

# (número, valor, color Ascher, grupo físico, entra en las sumas)
_FICHA = [
    ("1", 400, "W", 1, True), ("2", 400, "W:KB", 1, True), ("3", 150, "KB", 1, True), ("3.1", 10, "BL", 1, False),
    ("4", 150, "KB", 1, True), ("4.1", 20, "BL", 1, False), ("5", 200, "W", 1, True), ("6", 200, "W", 1, True),
    ("7", 120, "AB", 2, True), ("8", 60, "AB", 2, True), ("9", 120, "AB", 2, True), ("10", 60, "AB", 2, True),
    ("11", 400, "W", 2, True), ("12", 40, "W", 2, True), ("13", 240, "AB", 2, True), ("14", 40, "W", 2, True),
    ("15", 40, "W", 2, True), ("16", 40, "W", 2, True), ("17", 60, "W", 2, True), ("18", 40, "AB", 2, True),
    ("19", 40, "W", 2, True), ("20", 40, "W", 2, True), ("21", 40, "W", 2, True),
    # 22–24: fuera de las sumas; el grupo físico de 22–26 todavía no se conoce (se pidió la ficha completa)
    ("22", 68, "BL", None, False), ("23", 40, "GG", None, False), ("24", 40, "GG", None, False),
    ("25", 500, "W", None, True), ("26", 500, "W:KB", None, True),
]

# Sub-bloques de la web oficial: estatal 1–2 (800) y 3–6 (700); local 7–12 (800) y 13–21 (580); 25 y 26 aparte.
_BLOQUES_FICHA = (
    Bloque("estatal-1", "estatal", ("1", "2"), 800),
    Bloque("estatal-2", "estatal", ("3", "4", "5", "6"), 700),
    Bloque("estatal-aparte", "estatal", ("25",), 500),
    Bloque("local-1", "local", ("7", "8", "9", "10", "11", "12"), 800),
    Bloque("local-2", "local", tuple(str(i) for i in range(13, 22)), 580),
    Bloque("local-aparte", "local", ("26",), 500),
)

# Grupos físicos de la lámina «Ecosistema» de la charla del 27-nov (ficha completa, recursos/ficha-QU10001-completa.csv)
_GRUPOS_FICHA = (
    GrupoFisico(1, tuple(str(i) for i in range(1, 7)), 2.1, 0.9),
    GrupoFisico(2, tuple(str(i) for i in range(7, 22)), 4.3, 0.4),
)

# Los 7 grupos físicos que publicó la web oficial el 27-nov (recursos/externos/textos/hackatonquipu-actualizacion-27nov/
# model_group_spacing.csv): 1–2 | 3–6 | 7–12 | 13–21 | 22–24 | 25 | 26. Coinciden con los sub-bloques de suma de
# `_BLOQUES_FICHA` más el grupo 22–24 fuera de las sumas. Los espacios en cm de la web son ilustrativos y no se usan.
# Los usa la variante `grupos_ficha: web_7` de los plantados `copia` (etapa 3C); los ensayos fijos de la O1 usan
# `_GRUPOS_FICHA` (los 2 grupos de la lámina).
GRUPOS_WEB_7 = ((1, ("1", "2")), (2, ("3", "4", "5", "6")), (3, tuple(str(i) for i in range(7, 13))),
                (4, tuple(str(i) for i in range(13, 22))), (5, ("22", "23", "24")), (6, ("25",)), (7, ("26",)))


def grupo_web_7(numero: str) -> int | None:
    """Grupo físico (1 a 7) de la web oficial para una cuerda principal de la ficha; las subsidiarias van con su madre."""
    madre = numero.split(".")[0]
    for g, cuerdas in GRUPOS_WEB_7:
        if madre in cuerdas:
            return g
    return None


_CADENAS_FICHA = {"estado": [800, 700, {"aparte": 500}], "comunidad": [800, 580, {"aparte": 500}]}


# Agrupación de las cuerdas locales en «etnocategorías» de Murra (1983, *Chungara* 10: 77–89), hipótesis principal
# de NV-12 sobre las «6 categorías locales». Numeración de la ficha: las cuerdas 9 y 10 (oro y plata) no son cuerdas
# de la lista de 1549 sino la primera respuesta del documento, que Murra comenta antes de las cuerdas (240 personas
# para el oro y la mitad para la plata); las cuerdas 11 en adelante coinciden con la numeración de Murra.
# Cada grupo: (nombre, cuerdas de la ficha, lo que dice Murra). Verificado contra el OCR el 27-nov-2026.
GRUPOS_MURRA = (
    ("plumas y miel", ("7", "8"), "productos silvestres, no cultivados, recolectados por jóvenes solteros (cuerdas 9 y 10 de Murra)"),
    ("oro y plata", ("9", "10"), "240 personas lavan oro y la mitad trabaja la plata de Cerro de Pasco"),
    ("cumbi y tintes", ("11", "12"), "las primeras que anudan las energías invertidas sin salir de su valle natal"),
    ("ovejas, chacras y ají", ("13", "14", "15"), "la guarda de recursos agropecuarios del Estado"),
    ("sal, coca y venados", ("16", "17", "18"), "recursos de la periferia del valle (Murra duda: los venados podrían ir con los artesanos)"),
    ("suelas, carpinteros y olleros", ("19", "20", "21"), "artesanos: una unidad doméstica por cada pachaka"),
)


# Las «6 categorías locales» confirmadas por Alejo Rojas en la presentación oficial del 28-nov-2026 («Quipu Huánuco»,
# recursos/externos/textos/hackatonquipu-actualizacion-28nov/presentation.pdf; registro etapas/registros/web-20261128.md en
# master). NO son las de Murra: cada categoría es un tramo de un solo color (AB, W, AB, W, AB, W), o sea que el color marca
# el límite entre categorías. Suman 360 + 440 = 800 y 240 + 180 + 40 + 120 = 580 (los dos bloques locales del modelo).
# Cada grupo: (nombre, cuerdas de la ficha, color del tramo, suma que da la presentación).
GRUPOS_ALEJO = (
    ("extractores", ("7", "8", "9", "10"), "AB", 360),
    ("tejedores", ("11", "12"), "W", 440),
    ("pastores", ("13",), "AB", 240),
    ("productores", ("14", "15", "16", "17"), "W", 180),
    ("cazadores", ("18",), "AB", 40),
    ("artesanos", ("19", "20", "21"), "W", 120),
)


def grupos_alejo_con_sumas(plantilla: "Plantilla | None" = None) -> list[dict]:
    """Las seis categorías de Alejo Rojas (28-nov) con la suma y los colores de sus cuerdas en la plantilla (por defecto,
    la ficha QU10001). Sirve para comprobar que la suma calculada coincide con la de la presentación."""
    p = plantilla or ficha_QU10001()
    por_numero = {c.numero: c for c in p.cuerdas}
    res = []
    for nombre, cuerdas, color, suma_alejo in GRUPOS_ALEJO:
        presentes = [por_numero[c] for c in cuerdas if c in por_numero]
        res.append({"grupo": nombre, "cuerdas": cuerdas, "suma": sum(c.valor for c in presentes), "suma_alejo": suma_alejo,
                    "color_alejo": color, "colores": tuple(c.color_ascher for c in presentes)})
    return res


def grupos_murra_con_sumas(plantilla: "Plantilla | None" = None) -> list[dict]:
    """Los seis grupos de Murra con la suma de sus cuerdas en la plantilla (por defecto, la ficha QU10001).
    Los tres primeros suman 800 y los tres últimos 580: los dos bloques locales del modelo."""
    p = plantilla or ficha_QU10001()
    valor = {c.numero: c.valor for c in p.cuerdas}
    res = []
    for nombre, cuerdas, nota in GRUPOS_MURRA:
        res.append({"grupo": nombre, "cuerdas": cuerdas, "suma": sum(valor[c] for c in cuerdas if c in valor), "murra": nota})
    return res


def ficha_QU10001() -> Plantilla:
    cuerdas = tuple(Cuerda(n, v, c, g, s) for n, v, c, g, s in _FICHA)
    return Plantilla(
        nombre="ficha_QU10001", cuerdas=cuerdas, bloques=_BLOQUES_FICHA, cadenas=dict(_CADENAS_FICHA),
        grupos_fisicos=_GRUPOS_FICHA,
        notas="Plantilla principal (TP-07, 27-nov). Las cuerdas 9 y 10 son el oro y la plata, restituidas por la "
              "repetición 120-60-120-60 (Alejo Rojas). Subsidiarias 3.1 y 4.1 y cuerdas 22–24 fuera de las sumas.")


def papel_1549() -> Plantilla:
    """Variante con el texto de 1549: sin las cuerdas 9 y 10, sal (16) en 60 y cargadores (23) en 80."""
    cuerdas = []
    for n, v, c, g, s in _FICHA:
        if n in ("9", "10"):
            continue
        if n == "16":
            v = 60
        if n == "23":
            v = 80
        cuerdas.append(Cuerda(n, v, c, g, s))
    bloques = (
        Bloque("estatal-1", "estatal", ("1", "2"), 800),
        Bloque("estatal-2", "estatal", ("3", "4", "5", "6"), 700),
        Bloque("estatal-aparte", "estatal", ("25",), 500),
        # Sin 9 y 10, el primer bloque local queda 7, 8, 11, 12 = 620; el segundo, 13–21 con sal 60 = 600.
        Bloque("local-1", "local", ("7", "8", "11", "12"), 620),
        Bloque("local-2", "local", tuple(str(i) for i in range(13, 22)), 600),
        Bloque("local-aparte", "local", ("26",), 500),
    )
    return Plantilla(
        nombre="papel_1549", cuerdas=tuple(cuerdas), bloques=bloques,
        cadenas={"estado": [800, 700, {"aparte": 500}], "comunidad": [620, 600, {"aparte": 500}]},
        grupos_fisicos=(),
        notas="Variante del texto de 1549 (recitación m_04 del Khipu Field Guide; traducción de Murra). El bloque "
              "del Estado (2000) es documental; la lista local es en parte reconstrucción de la ficha.")


# ---------------------------------------------------------------------------------------------------------
# Señuelos: números falsos de redondez parecida (diseño §2bis, N1-38)
# ---------------------------------------------------------------------------------------------------------

def senuelo(k: int, semilla: int = 20261127) -> Plantilla:
    """Plantilla señuelo número `k`: dos cadenas de 2 bloques más un 500 aparte, con objetivos al azar que son
    múltiplos de 20 entre 400 y 1000 (la misma redondez que la ficha), distintos de los del modelo."""
    rng = np.random.default_rng(rutas.semilla_para(semilla, "senuelo", k) % (2 ** 63))
    prohibidos = {(800, 700), (800, 580)}
    posibles = np.arange(400, 1001, 20)
    pares = []
    while len(pares) < 2:
        a, b = (int(x) for x in rng.choice(posibles, 2))
        if (a, b) not in prohibidos and (a, b) not in pares:
            pares.append((a, b))
    cadenas = {"estado": [pares[0][0], pares[0][1], {"aparte": 500}],
               "comunidad": [pares[1][0], pares[1][1], {"aparte": 500}]}
    bloques = (Bloque("estatal-1", "estatal", (), pares[0][0]), Bloque("estatal-2", "estatal", (), pares[0][1]),
               Bloque("estatal-aparte", "estatal", (), 500), Bloque("local-1", "local", (), pares[1][0]),
               Bloque("local-2", "local", (), pares[1][1]), Bloque("local-aparte", "local", (), 500))
    return Plantilla(nombre=f"senuelo_{k}", cuerdas=(), bloques=bloques, cadenas=cadenas,
                     notas=f"Señuelo {k}: {pares[0]} y {pares[1]} más 500 (múltiplos de 20 entre 400 y 1000).")


def senuelos(n: int = 50, semilla: int = 20261127) -> list[Plantilla]:
    return [senuelo(k, semilla) for k in range(n)]


# ---------------------------------------------------------------------------------------------------------
# Plantillas rivales y de control salidas de los textos coloniales (etapa 2B, oleada D1)
# ---------------------------------------------------------------------------------------------------------

def _leer_entradas_d1() -> "pd.DataFrame":
    """`d1_entradas.parquet`: una fila por cantidad extraída de las 72 recitaciones del TextosBook. Está en
    `salidas/externos/` (laptop) o en `s3://<bucket>/data/externos/` (AWS). Son datos externos: no entran a git."""
    import os

    import pandas as pd
    ruta = rutas.SALIDAS / "externos" / "d1_entradas.parquet"
    if not ruta.exists():
        bucket = os.environ.get("DATA_BUCKET")
        if not bucket:
            raise FileNotFoundError(f"No encuentro {ruta}: lo crea `python herramientas/armar_d1.py` (etapa 2B)")
        import boto3
        ruta.parent.mkdir(parents=True, exist_ok=True)
        boto3.client("s3").download_file(bucket, "data/externos/d1_entradas.parquet", str(ruta))
    return pd.read_parquet(ruta)


def rival(doc: str, solo_validas: bool = True) -> Plantilla:
    """Plantilla colonial `doc` (por ejemplo `m_05`) como lista ordenada de cantidades.

    Cada entrada válida y que no sea un total es una cuerda (`numero` = su puesto, 1, 2, 3…, `valor` = la cantidad). No
    tiene color, ni grupos físicos, ni bloques: el texto no los trae. Sirve para detectores que comparan **secuencias**
    de valores y para derivar objetivos de suma en la etapa 3; los detectores de cadena necesitan objetivos que esta
    función no inventa: `cadenas` va vacío. Las cantidades que el texto da como total (`es_total`) se guardan en `notas`.
    """
    d = _leer_entradas_d1()
    d = d[d["doc"] == doc]
    if d.empty:
        raise ValueError(f"No hay entradas del documento {doc}")
    if solo_validas:
        d = d[d["valida"]]
    totales = d[d["es_total"]]
    d = d[~d["es_total"]].sort_values(["linea"], kind="mergesort")
    cuerdas = tuple(Cuerda(str(i + 1), int(v), "", None, True) for i, v in enumerate(d["numero_cifras"]))
    nota = (f"Recitación {doc} del KFG TextosBook (Pärssinen y Kiviharju 2004, 2010). {len(cuerdas)} cantidades válidas "
            f"extraídas con su cita exacta.")
    if len(totales):
        nota += " Totales declarados: " + ", ".join(str(int(v)) for v in totales["numero_cifras"]) + "."
    return Plantilla(nombre=f"colonial_{doc}", cuerdas=cuerdas, bloques=(), cadenas={}, notas=nota)


def obtener(nombre: str) -> Plantilla:
    if nombre == "ficha_QU10001":
        return ficha_QU10001()
    if nombre == "papel_1549":
        return papel_1549()
    if nombre.startswith("senuelo_"):
        return senuelo(int(nombre.split("_", 1)[1]))
    if nombre.startswith("colonial_m_"):
        return rival(nombre.split("_", 1)[1])
    raise ValueError(f"plantilla desconocida: {nombre}")


# ---------------------------------------------------------------------------------------------------------
# La ficha completa (transcrita de la lámina de la charla), si está en recursos/
# ---------------------------------------------------------------------------------------------------------

def leer_ficha_completa(ruta: Path | None = None) -> list[dict]:
    """Lee `recursos/ficha-QU10001-completa.csv` (torsión, anclaje, nudos, largo, color con nombre…).
    Es un dato del reto: no va a git. Devuelve una lista de diccionarios, una por cuerda."""
    ruta = Path(ruta or rutas.RAIZ / "recursos" / "ficha-QU10001-completa.csv")
    with open(ruta, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))
