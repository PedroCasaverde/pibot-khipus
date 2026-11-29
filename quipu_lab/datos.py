"""Carga y limpieza de los datos del reto (E0 del diseño).

Lee `recursos/sqlite/quipus_hackathon.sqlite` (vista `reto_color_valor_posicion` y tablas `cuerdas`, `nudos`
y `quipus`) y genera, en Parquet, las tablas limpias de `especificaciones/esquemas.md`:

* `quipus_limpios`: una fila por cuerda colgante.
* `grupos_limpios`: una fila por grupo físico de cada ficha (la **posición** es la variable n.º 1: el orden de
  las cuerdas dentro de sus grupos y la distancia entre grupos).

Reglas que cumple:

* Un vacío **nunca** se convierte en 0. El valor faltante es `null` y se conserva su estado (`estado_valor`).
* Cada ficha KH es una secuencia aparte (las 5 unidades con dos fichas no se mezclan).
* No se descarta ninguna fila: lo dudoso se marca (duplicados, fragmentos, lecturas invertidas, erratas).
"""
from __future__ import annotations

import ast
import json
import os
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import rutas

# ---------------------------------------------------------------------------------------------------------
# Marcas de limpieza conocidas (grupo TD del catálogo maestro y perfil de los datos §9)
# ---------------------------------------------------------------------------------------------------------

# Pares de duplicados en códigos QU. Unión de los del perfil (perfil-datos.md §9) y los del catálogo (TD-06,
# traducidos de KH a QU con la tabla `quipus`). Los tres que solo trae el catálogo se revisaron a mano el
# 27-nov-2026 comparando los valores cuerda por cuerda (ver `HALLAZGOS_REVISION_MANUAL`).
PARES_DUPLICADOS_PERFIL = [("QU0048", "QU0346"), ("QU0137", "QU0468"), ("QU0125", "QU0134"),
                           ("QU0288", "QU0292"), ("QU0232", "QU0284")]
PARES_DUPLICADOS_CATALOGO = [("QU0137", "QU0468"),  # KH0140–KH0483
                             ("QU0129", "QU0441"),  # KH0132–KH0456
                             ("QU0094", "QU0571"),  # KH0097–KH0586
                             ("QU0048", "QU0346"),  # KH0049–KH0362
                             ("QU0187", "QU0455")]  # KH0192–KH0470
PARES_DUPLICADOS = sorted(set(PARES_DUPLICADOS_PERFIL) | set(PARES_DUPLICADOS_CATALOGO))

HALLAZGOS_REVISION_MANUAL = {
    ("QU0129", "QU0441"): "QU0129 (15 cuerdas) parece un fragmento de QU0441 (62): comparten 8 valores en el mismo "
                          "orden (620, 470, 528, 935≈932, 474, 319, 453, 492). Se marca duplicado y fragmento.",
    ("QU0094", "QU0571"): "Mismo quipu con dos lecturas: 141 de 162 valores coinciden y empiezan igual "
                          "(1080, 12, 22, 100, 40…), con cuerdas añadidas o cambiadas. Es un duplicado real.",
    ("QU0187", "QU0455"): "Mismo quipu con dos lecturas: 79 de 90 valores de QU0455 están en QU0187 y los primeros "
                          "coinciden (26, 160, 30…, 75, 20). Es un duplicado real.",
}

# Fragmentos (TD-07): KH0682–KH0691 repiten partes de KH0450; esas fichas no están en el corpus del reto.
FRAGMENTOS_CATALOGO = {"KH0682-KH0691": "KH0450"}
# Pares de fragmento que sí se ven en el corpus: (fragmento, quipu completo)
PARES_FRAGMENTO = [("QU0129", "QU0441")]
# Lecturas invertidas (TD-08): KH0121–KH0473 es el mismo quipu leído desde cada extremo.
PARES_INVERTIDOS = [("QU0118", "QU0458")]
# Erratas de decimal (TD-09): en KH0326 y KH0472 el OKR lee centenas donde el KFG lee decenas.
# Solo se marcan; el valor no se corrige (corregirlo exige datos externos del KFG, que van aparte).
UNIDADES_ERRATA_DECIMAL = ["QU0313", "QU0457"]  # KH0326, KH0472
# Ejemplos del catálogo que no están en el corpus del reto (se anota, no se inventan). KH0682–KH0691 y KH0631 no están ni
# en el inventario; KH0600–KH0607 sí están como unidades (QU0585–QU0600), pero sin filas de cuerdas: no hay nada que marcar.
CATALOGO_FUERA_DEL_CORPUS = ["KH0682", "KH0683", "KH0684", "KH0685", "KH0686", "KH0687", "KH0688", "KH0689",
                             "KH0690", "KH0691", "KH0631"]  # KH0601–KH0607 sí tienen unidad pero sin cuerdas

COLOR_COMPLETO = ("un_codigo", "varios_codigos")  # estados de color que el LEEME cuenta como «color completo»
MIN_CUERDAS_ELEGIBLE = 10
CIFRAS_LEEME = {"cuerdas": 37526, "quipus_con_cuerdas": 582, "filas_completas": 24680, "elegibles": 445}


# ---------------------------------------------------------------------------------------------------------
# Limpieza
# ---------------------------------------------------------------------------------------------------------

def leer_crudo(ruta_sqlite: Path | None = None) -> pd.DataFrame:
    """Lee la vista del reto y le agrega `valor_parcial` y el conteo de nudos por tipo."""
    ruta = Path(ruta_sqlite or rutas.SQLITE)
    con = sqlite3.connect(f"file:{ruta.as_posix()}?mode=ro", uri=True)
    try:
        df = pd.read_sql("SELECT * FROM reto_color_valor_posicion", con)
        parcial = pd.read_sql("SELECT cuerda_uid, valor_parcial FROM cuerdas", con)
        nudos = pd.read_sql("SELECT cuerda_uid, tipo, COUNT(*) AS n FROM nudos "
                            "WHERE tipo IN ('S','L','E') GROUP BY cuerda_uid, tipo", con)
    finally:
        con.close()
    df = df.merge(parcial, on="cuerda_uid", how="left", validate="one_to_one")
    pivote = nudos.pivot(index="cuerda_uid", columns="tipo", values="n").reindex(columns=["S", "L", "E"])
    pivote.columns = ["n_nudos_s", "n_nudos_l", "n_nudos_e"]
    df = df.merge(pivote, left_on="cuerda_uid", right_index=True, how="left")
    for c in ("n_nudos_s", "n_nudos_l", "n_nudos_e"):
        df[c] = df[c].fillna(0).astype("int32")
    return df


def color_base(color: str | None) -> str | None:
    """Primer componente del primer intervalo (`AB:W` → `AB`). Solo para detectores que lo piden."""
    if color is None or (isinstance(color, float) and np.isnan(color)):
        return None
    primero = str(color).split("|")[0]
    return re.split(r"[:\-%]", primero)[0] or None


def _clave_color(color, regla: str) -> str | None:
    """Clave de comparación de un color. `literal`: el texto tal cual (`W:KB` ≠ `KB:W`).
    `simetrico`: `W:KB` = `KB:W` (se ordenan los componentes unidos por `:` dentro de cada alternativa `|`)."""
    if color is None or (isinstance(color, float) and np.isnan(color)):
        return None
    c = str(color)
    if regla == "literal":
        return c
    if regla == "simetrico":
        return "|".join(":".join(sorted(parte.split(":"))) for parte in c.split("|"))
    raise ValueError(f"Regla de color desconocida: {regla}")


def canonicos_colores(colores, regla: str = "literal") -> list[int]:
    """Forma canónica de colores por primera aparición (N2-05).

    El primer color vale 0, el siguiente color nuevo vale 1, y así. Un color que falta vale −1 y no cuenta
    como color nuevo. Así se compara la estructura de colores sin depender de sus nombres («es como si fuese
    color 1, 2, 3», dijo Alejo Rojas en su charla). El resultado no cambia si se renombran los colores.
    """
    vistos: dict[str, int] = {}
    salida = []
    for c in colores:
        k = _clave_color(c, regla)
        if k is None:
            salida.append(-1)
            continue
        if k not in vistos:
            vistos[k] = len(vistos)
        salida.append(vistos[k])
    return salida


def _lista_incidencias(texto) -> list[str]:
    if texto is None or (isinstance(texto, float) and np.isnan(texto)):
        return []
    try:
        x = json.loads(texto)
    except (TypeError, ValueError):
        try:
            x = ast.literal_eval(texto)
        except (ValueError, SyntaxError):
            return [str(texto)]
    if isinstance(x, dict):
        return [str(k) for k in x]
    return [str(t) if not isinstance(t, dict) else json.dumps(t, ensure_ascii=False, sort_keys=True) for t in x]


def version_limpieza() -> str:
    """Huella del código de limpieza: SHA-256 de este archivo, 12 primeros caracteres."""
    return rutas.sha256_archivo(Path(__file__))[:12]


def limpiar(crudo: pd.DataFrame) -> pd.DataFrame:
    """Convierte la vista cruda en la tabla `quipus_limpios` (esquemas.md §1)."""
    df = crudo.sort_values(["codigo_qu", "codigo_kh", "posicion", "cuerda_uid"], kind="mergesort").reset_index(drop=True)
    clave = ["codigo_qu", "codigo_kh"]
    g = df.groupby(clave, sort=False)

    out = pd.DataFrame({
        "codigo_qu": df["codigo_qu"], "codigo_kh": df["codigo_kh"], "cuerda_uid": df["cuerda_uid"],
        "orden": g.cumcount().astype("int32"),
        "posicion": df["posicion"].astype("int32"),
        "numero_investigador": df["numero_investigador"].astype("Int32"),
    })

    # --- valor: nunca 0 por falta de nudos --------------------------------------------------------------
    valor = df["valor"].astype("Int64")
    out["valor"] = valor
    out["estado_valor"] = df["estado_valor"]
    out["valor_parcial"] = df["valor_parcial"].astype("Int64")

    # Tope U por ficha: p99 de los valores de la misma ficha; si no tiene valores, el de la unidad; si no,
    # el global. Es el valor por defecto del preregistro (esquemas.md §1).
    v = df["valor"].astype("float64")
    def p99(x):
        x = x.dropna()
        return float(np.percentile(x, 99, method="higher")) if len(x) else np.nan
    u_kh = v.groupby([df["codigo_qu"], df["codigo_kh"]]).transform(p99)
    u_qu = v.groupby(df["codigo_qu"]).transform(p99)
    u_global = p99(v)
    u = u_kh.fillna(u_qu).fillna(u_global)
    u = np.ceil(u).astype("int64")
    parcial = df["valor_parcial"].fillna(0).astype("int64")
    tiene = valor.notna().to_numpy()
    u = np.maximum(u.to_numpy(), parcial.to_numpy())  # el tope nunca queda por debajo del parcial
    vmin = np.where(tiene, valor.fillna(0).to_numpy(), np.where(df["estado_valor"] == "sin_nudos_registrados", 0, parcial))
    vmax = np.where(tiene, valor.fillna(0).to_numpy(), u)
    out["valor_min"] = pd.array(vmin, dtype="Int64")
    out["valor_max"] = pd.array(vmax, dtype="Int64")

    out["n_nudos"] = df["n_nudos"].astype("int32")
    out["n_nudos_s"] = df["n_nudos_s"]
    out["n_nudos_l"] = df["n_nudos_l"]
    out["n_nudos_e"] = df["n_nudos_e"]

    # --- color ---------------------------------------------------------------------------------------------
    out["color"] = df["color"]
    out["color_base"] = df["color"].map(color_base)
    out["estado_color"] = df["estado_color"]

    # --- grupo físico ------------------------------------------------------------------------------------
    out["grupo_uid"] = df["grupo_uid"]
    out["grupo_ordinal"] = df["grupo_ordinal"].astype("Int32")
    out["grupo_inicio_cm"] = df["grupo_inicio_cm"].astype("float64")
    prev_grupo = g["grupo_uid"].shift(1)
    out["borde_grupo"] = (df["grupo_uid"].notna() & prev_grupo.notna() & (df["grupo_uid"] != prev_grupo)).astype(bool)
    # Un color con `estado_color` distinto de un_codigo o varios_codigos es parcial (el LEEME dice que no se cuenta
    # como completo): para comparar bordes y formas canónicas se trata como color que falta.
    color_ok = df["color"].where(df["estado_color"].isin(COLOR_COMPLETO))
    prev_color = color_ok.groupby([df["codigo_qu"], df["codigo_kh"]], sort=False).shift(1)
    out["borde_color"] = (color_ok.notna() & prev_color.notna() & (color_ok != prev_color)).astype(bool)

    # --- longitud: los valores ≤ 0 pasan a null y se marcan ---------------------------------------------
    largo = df["longitud_cm"].astype("float64")
    malos = largo <= 0
    out["longitud_cm"] = largo.where(~malos)

    out["fuente"] = df["fuente"]
    out["grupo_particion"] = df["grupo_particion"]

    # --- incidencias del LEEME más las de la limpieza ----------------------------------------------------
    inc = [_lista_incidencias(t) for t in df["incidencias_json"]]
    pos = df["posicion"].to_numpy()
    prev_pos = g["posicion"].shift(1).to_numpy()
    repetida = pos == prev_pos
    hueco = (pos - prev_pos) > 1
    for i in range(len(df)):
        extra = []
        if malos.iloc[i]:
            extra.append("LONGITUD_NO_POSITIVA_A_NULO")
        if repetida[i]:
            extra.append("POSICION_REPETIDA")
        if hueco[i]:
            extra.append("HUECO_DE_POSICION")
        inc[i] = sorted(set(inc[i] + extra))
    out["incidencias"] = inc

    # --- marcas conocidas ----------------------------------------------------------------------------------
    gemelo: dict[str, str] = {}
    for a, b in PARES_DUPLICADOS:
        gemelo.setdefault(a, b)
        gemelo.setdefault(b, a)
    out["marca_duplicado"] = out["codigo_qu"].map(gemelo)
    fragmento = {a: b for a, b in PARES_FRAGMENTO}
    out["marca_fragmento"] = out["codigo_qu"].map(fragmento)
    invertidos = set()
    for a, b in PARES_INVERTIDOS:
        invertidos.update([a, b])
    out["marca_invertido"] = out["codigo_qu"].isin(invertidos)
    out["errata_decimal"] = out["codigo_qu"].isin(UNIDADES_ERRATA_DECIMAL)

    # --- elegibles: al menos 10 cuerdas con valor, contadas por unidad QU (m = 445) -------------------------
    con_valor = out["valor"].notna().groupby(out["codigo_qu"]).transform("sum")
    out["elegible"] = (con_valor >= MIN_CUERDAS_ELEGIBLE).astype(bool)

    # --- forma canónica de colores (N2-05), por ficha ---------------------------------------------------------
    for regla, nombre in (("literal", "color_canon_literal"), ("simetrico", "color_canon_simetrico")):
        col = np.empty(len(df), dtype="int32")
        for _, idx in g.indices.items():
            col[idx] = canonicos_colores(color_ok.to_numpy()[idx], regla)
        out[nombre] = col

    out["version_limpieza"] = version_limpieza()
    return out


# ---------------------------------------------------------------------------------------------------------
# Tabla de grupos físicos (posición = variable n.º 1)
# ---------------------------------------------------------------------------------------------------------

def construir_grupos(limpios: pd.DataFrame) -> pd.DataFrame:
    """Una fila por grupo físico de cada ficha.

    Columnas: `codigo_qu`, `codigo_kh`, `grupo_uid`, `orden_grupo` (0, 1, 2… en el orden de aparición),
    `n_cuerdas`, `orden_primera`, `orden_ultima`, `primera_posicion`, `ultima_posicion`, `grupo_inicio_cm` y
    `espacio_hasta_siguiente_cm`.

    **Ojo con `espacio_hasta_siguiente_cm`:** es la diferencia entre el inicio del grupo siguiente y el inicio de
    este grupo (el corpus solo trae `grupo_inicio_cm`). Incluye el ancho del grupo, así que NO es igual al
    «espacio de 0,9 cm» que escribe la ficha de Ascher. Vale `null` en el último grupo, cuando falta algún inicio,
    cuando algún inicio es 0 en un grupo que no es el primero (parece «no medido») y cuando la diferencia no es positiva.
    Las cuerdas sin grupo (103) no forman fila.
    """
    d = limpios[limpios["grupo_uid"].notna()]
    clave = ["codigo_qu", "codigo_kh", "grupo_uid"]
    filas = (d.groupby(clave, sort=False)
             .agg(n_cuerdas=("orden", "size"), orden_primera=("orden", "min"), orden_ultima=("orden", "max"),
                  primera_posicion=("posicion", "min"), ultima_posicion=("posicion", "max"),
                  grupo_ordinal=("grupo_ordinal", "min"), grupo_inicio_cm=("grupo_inicio_cm", "min"))
             .reset_index())
    filas = filas.sort_values(["codigo_qu", "codigo_kh", "orden_primera"], kind="mergesort").reset_index(drop=True)
    filas["orden_grupo"] = filas.groupby(["codigo_qu", "codigo_kh"]).cumcount().astype("int32")
    # Un inicio de 0 cm en un grupo que no es el primero parece querer decir «no se midió» (515 grupos): no se usa para
    # calcular espacios, y todo espacio que no sea positivo queda en null.
    filas["_inicio_ok"] = filas["grupo_inicio_cm"].where(~((filas["orden_grupo"] > 0) & (filas["grupo_inicio_cm"] == 0)))
    siguiente = filas.groupby(["codigo_qu", "codigo_kh"])["_inicio_ok"].shift(-1)
    espacio = siguiente - filas["_inicio_ok"]
    filas["espacio_hasta_siguiente_cm"] = espacio.where(espacio > 0)
    for c in ("n_cuerdas", "orden_primera", "orden_ultima", "primera_posicion", "ultima_posicion"):
        filas[c] = filas[c].astype("int32")
    filas = filas.drop(columns="_inicio_ok")
    return filas[["codigo_qu", "codigo_kh", "grupo_uid", "orden_grupo", "grupo_ordinal", "n_cuerdas",
                  "orden_primera", "orden_ultima", "primera_posicion", "ultima_posicion", "grupo_inicio_cm",
                  "espacio_hasta_siguiente_cm"]]


# ---------------------------------------------------------------------------------------------------------
# Comprobaciones de cifras
# ---------------------------------------------------------------------------------------------------------

def comprobar_cifras(limpios: pd.DataFrame) -> dict:
    """Devuelve las cifras y lanza `AssertionError` si no coinciden con el LEEME (TD-01)."""
    cifras = {
        "cuerdas": int(len(limpios)),
        "quipus_con_cuerdas": int(limpios["codigo_qu"].nunique()),
        "filas_completas": int((limpios["estado_color"].isin(COLOR_COMPLETO) & limpios["valor"].notna()
                               & (limpios["posicion"] > 0)).sum()),
        "elegibles": int(limpios.loc[limpios["elegible"], "codigo_qu"].nunique()),
        "fichas": int(limpios.groupby(["codigo_qu", "codigo_kh"]).ngroups),
    }
    esperado = CIFRAS_LEEME
    malas = {k: (cifras[k], esperado[k]) for k in esperado if cifras[k] != esperado[k]}
    assert not malas, f"Las cifras no coinciden con el LEEME (obtenido, esperado): {malas}"
    # Un vacío nunca es 0
    no_suma = limpios["estado_valor"] != "suma_de_valores_registrados"
    assert not (limpios.loc[no_suma, "valor"].fillna(-1) == 0).any(), "hay valor 0 sin nudos registrados"
    assert limpios.loc[no_suma, "valor"].isna().all(), "hay valor con un estado distinto de suma_de_valores_registrados"
    return cifras


# ---------------------------------------------------------------------------------------------------------
# Escritura y lectura de las tablas limpias
# ---------------------------------------------------------------------------------------------------------

def generar_tablas(destino: Path | None = None, ruta_sqlite: Path | None = None) -> dict:
    """Limpia, comprueba y escribe `quipus_limpios.parquet` y `grupos_limpios.parquet` en `salidas/limpios/`."""
    destino = Path(destino or rutas.LIMPIOS)
    destino.mkdir(parents=True, exist_ok=True)
    limpios = limpiar(leer_crudo(ruta_sqlite))
    cifras = comprobar_cifras(limpios)
    grupos = construir_grupos(limpios)
    limpios.to_parquet(destino / "quipus_limpios.parquet", index=False)
    grupos.to_parquet(destino / "grupos_limpios.parquet", index=False)
    cifras["grupos"] = int(len(grupos))
    cifras["quipus_con_grupos"] = int(grupos["codigo_qu"].nunique())
    cifras["quipus_con_2_o_mas_grupos"] = int((grupos.groupby("codigo_qu").size() >= 2).sum())
    (destino / "cifras.json").write_text(json.dumps(cifras, indent=2, ensure_ascii=False), encoding="utf-8")
    return cifras


def _bajar_de_s3(nombre: str, destino: Path) -> bool:
    """En AWS Batch no están los datos del reto en la imagen: se bajan de `s3://<DATA_BUCKET>/data/limpios/`, donde
    los sube la etapa 1 con el perfil de administrador. Devuelve False si no hay bucket configurado."""
    bucket = os.environ.get("DATA_BUCKET")
    if not bucket:
        return False
    import boto3
    destino.parent.mkdir(parents=True, exist_ok=True)
    boto3.client("s3").download_file(bucket, f"data/limpios/{nombre}", str(destino))
    return True


def _leer_tabla(nombre: str, destino: Path | None) -> pd.DataFrame:
    carpeta = Path(destino or rutas.LIMPIOS)
    ruta = carpeta / nombre
    if not ruta.exists():
        if rutas.SQLITE.exists():
            generar_tablas(carpeta)          # en la laptop: se generan desde el SQLite
        elif not _bajar_de_s3(nombre, ruta):  # en AWS: se bajan de S3
            raise FileNotFoundError(f"No encuentro {ruta}, ni el SQLite del reto, ni DATA_BUCKET para bajarlo de S3")
    return pd.read_parquet(ruta)


def leer_limpios(destino: Path | None = None) -> pd.DataFrame:
    return _leer_tabla("quipus_limpios.parquet", destino)


def leer_grupos(destino: Path | None = None) -> pd.DataFrame:
    return _leer_tabla("grupos_limpios.parquet", destino)


# ---------------------------------------------------------------------------------------------------------
# Los quipus como arreglos de numpy, para el motor
# ---------------------------------------------------------------------------------------------------------

@dataclass
class Quipu:
    """Una ficha KH como arreglos de numpy, en el orden de `orden` (0-basado).

    `valor` lleva `nan` en los vacíos (nunca 0). `vmin` y `vmax` son el rango posible de cada cuerda: con valor,
    los dos iguales a `valor`; sin valor, [valor_min, valor_max] (aritmética de intervalos, N0-04).
    `frontera_color[k]` y `frontera_grupo[k]` (k = 0…n) dicen si entre la cuerda k−1 y la k hay un cambio de
    color o de grupo; las fronteras 0 y n (los extremos del quipu) cuentan siempre como fronteras.
    """
    unidad_id: str
    codigo_qu: str
    codigo_kh: str
    valor: np.ndarray
    vmin: np.ndarray
    vmax: np.ndarray
    frontera_color: np.ndarray
    frontera_grupo: np.ndarray
    color_canon: np.ndarray
    grupo_ordinal: np.ndarray
    grupo_inicio_cm: np.ndarray
    longitud_cm: np.ndarray
    posicion: np.ndarray
    elegible: bool = False
    marca_duplicado: str | None = None
    extra: dict = field(default_factory=dict)
    tope_u: float = float("nan")   # tope U de los vacíos de esta ficha (p99 de sus valores)

    @property
    def n(self) -> int:
        return len(self.valor)

    def con_valores(self, valor: np.ndarray) -> "Quipu":
        """Copia con otro vector de valores, dejando los vacíos con su rango. Lo usan los nulos y los plantados."""
        valor = np.asarray(valor, dtype=np.float64)
        vacio = np.isnan(valor)
        # Una cuerda que tenía valor y pasa a vacío NO conserva su valor como rango: pasa a [0, U]. Si no, el vacío
        # «sabría» su valor verdadero y la recuperación de los plantados saldría inflada.
        nuevo_vacio = vacio & ~np.isnan(self.valor)
        u = self.tope_u if not np.isnan(self.tope_u) else (float(np.nanmax(self.vmax)) if len(self.vmax) else 0.0)
        vmin = np.where(vacio, np.where(nuevo_vacio, 0.0, self.vmin), valor)
        vmax = np.where(vacio, np.where(nuevo_vacio, u, self.vmax), valor)
        return Quipu(self.unidad_id, self.codigo_qu, self.codigo_kh, valor, vmin, vmax, self.frontera_color,
                     self.frontera_grupo, self.color_canon, self.grupo_ordinal, self.grupo_inicio_cm,
                     self.longitud_cm, self.posicion, self.elegible, self.marca_duplicado, dict(self.extra), u)


def _fronteras(borde: np.ndarray) -> np.ndarray:
    """De `borde[i]` (la cuerda i empieza algo nuevo) a `frontera[k]` con k = 0…n."""
    n = len(borde)
    f = np.zeros(n + 1, dtype=bool)
    f[0] = True
    f[n] = True
    if n > 1:
        f[1:n] = borde[1:]
    return f


def _extra_color_simetrico(t: pd.DataFrame) -> dict:
    """NV-06: la segunda regla de los compuestos de color (`W:KB` igual a `KB:W`, `sin_orden`). Devuelve las fronteras de
    color y la forma canónica con esa regla, para los detectores de color que piden `regla_color: sin_orden`. Si la
    tabla no trae `color_canon_simetrico` (los plantados, que nunca llevan un compuesto escrito al revés), no agrega nada y
    los detectores usan las fronteras literales."""
    if "color_canon_simetrico" not in t.columns:
        return {}
    c = t["color_canon_simetrico"].to_numpy(dtype=np.int32)
    borde = np.zeros(len(c), dtype=bool)
    if len(c) > 1:
        borde[1:] = (c[1:] >= 0) & (c[:-1] >= 0) & (c[1:] != c[:-1])
    return {"frontera_color_simetrico": _fronteras(borde), "color_canon_simetrico": c}


def a_quipus(limpios: pd.DataFrame) -> list[Quipu]:
    """Convierte `quipus_limpios` en una lista de `Quipu` (una por ficha KH), en el orden de `codigo_qu`/`codigo_kh`."""
    res: list[Quipu] = []
    d = limpios.sort_values(["codigo_qu", "codigo_kh", "orden"], kind="mergesort")
    for (qu, kh), t in d.groupby(["codigo_qu", "codigo_kh"], sort=True):
        valor = t["valor"].astype("float64").to_numpy()
        vmin = t["valor_min"].astype("float64").to_numpy()
        vmax = t["valor_max"].astype("float64").to_numpy()
        vacios_max = vmax[np.isnan(valor)]
        con_valor = valor[~np.isnan(valor)]
        tope = float(vacios_max.max()) if len(vacios_max) else (
            float(np.ceil(np.percentile(con_valor, 99, method="higher"))) if len(con_valor) else 0.0)
        res.append(Quipu(
            unidad_id=f"{qu}/{kh}", codigo_qu=qu, codigo_kh=kh, valor=valor, vmin=vmin, vmax=vmax,
            frontera_color=_fronteras(t["borde_color"].to_numpy(dtype=bool)),
            frontera_grupo=_fronteras(t["borde_grupo"].to_numpy(dtype=bool)),
            color_canon=t["color_canon_literal"].to_numpy(dtype=np.int32),
            grupo_ordinal=t["grupo_ordinal"].astype("float64").fillna(-1).to_numpy().astype(np.int32),
            grupo_inicio_cm=t["grupo_inicio_cm"].astype("float64").to_numpy(),
            longitud_cm=t["longitud_cm"].astype("float64").to_numpy(),
            posicion=t["posicion"].to_numpy(dtype=np.int32),
            elegible=bool(t["elegible"].iloc[0]),
            marca_duplicado=(t["marca_duplicado"].iloc[0] if pd.notna(t["marca_duplicado"].iloc[0]) else None),
            tope_u=tope,
            extra={**({"espacio_grupo_cm": t["espacio_grupo_cm"].astype("float64").to_numpy(),
                      "clasificacion_okr": t["clasificacion_okr"].to_numpy(dtype=object)}
                     if "espacio_grupo_cm" in t.columns else {}),
                   **_extra_color_simetrico(t)},
        ))
    return res


# Corpus que existen y de qué tabla salen. `oficial` es el del reto; el ranking principal solo usa ese.
# `oficial_medium` tiene las mismas fichas con columnas extra de Open Quipu Medium; `ampliado` agrega las
# correcciones del Khipu Field Guide y las lecturas alternativas (etapa 2B). Ambos se reportan aparte.
TABLAS_CORPUS = {
    "oficial": "quipus_limpios.parquet",
    "oficial_medium": "quipus_limpios_medium.parquet",
    "ampliado": "quipus_limpios_ampliado.parquet",
    # Lecturas alternativas (2B, oleada 2): otras formas de leer los mismos quipus, para la robustez de la etapa 5.
    "okr100": "quipus_limpios_okr100.parquet",
    "okr100_retirados": "quipus_limpios_okr100_retirados.parquet",
    "dariodemh": "quipus_limpios_dariodemh.parquet",
}


def _leer_tabla_externa(nombre: str, destino: Path | None, que: str) -> pd.DataFrame:
    """Lee una tabla que crea la etapa 2B: primero en disco, si no, de `s3://<DATA_BUCKET>/data/limpios/`."""
    ruta = Path(destino or rutas.LIMPIOS) / nombre
    if not ruta.exists() and not _bajar_de_s3(nombre, ruta):
        raise FileNotFoundError(f"El corpus `{que}` todavía no existe ({nombre}): lo crea la etapa 2B si se abren "
                                f"los datos, y para AWS hay que subirlo a data/limpios/ (REGLAS §3).")
    return pd.read_parquet(ruta)


def cargar_quipus(corpus: str = "oficial", destino: Path | None = None) -> list[Quipu]:
    """Carga las fichas del corpus pedido (`oficial`, `oficial_medium`, `ampliado`, `okr100`, `okr100_retirados` o `dariodemh`)."""
    if corpus not in TABLAS_CORPUS:
        raise ValueError(f"corpus desconocido: {corpus}")
    if corpus == "oficial":
        return a_quipus(leer_limpios(destino))
    return a_quipus(_leer_tabla_externa(TABLAS_CORPUS[corpus], destino, corpus))
