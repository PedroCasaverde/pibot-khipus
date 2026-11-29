"""Arma el paquete de datos de la demo (`especificaciones/contrato-demo.md`).

Hay un solo camino de las tablas a la demo: `armar_paquete()`. Recibe tablas de pandas **con los nombres de columna del
motor** (`especificaciones/esquemas.md`) y devuelve un diccionario listo para escribir como JSON.

- El prototipo de la etapa U1 lo llama desde `generar_ficticios.py` con tablas inventadas (`meta.ficticio = True`).
- La etapa U2 lo llama desde `exportar_demo.py` con las tablas reales de `salidas/`.

Así los datos ficticios y los reales tienen la misma forma y ningún número se copia a mano.
"""
from __future__ import annotations

import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
FICHA = RAIZ / "recursos" / "ficha-QU10001-completa.csv"

COLUMNAS_CUERDA = ["orden", "posicion", "numero_investigador", "valor", "estado_valor", "valor_min", "valor_max",
                   "color", "estado_color", "color_canon_literal", "grupo_uid", "borde_color", "borde_grupo"]
COLUMNAS_GRUPO = ["orden_grupo", "grupo_uid", "n_cuerdas", "orden_primera", "orden_ultima", "grupo_inicio_cm",
                  "espacio_hasta_siguiente_cm"]

# Bloques de la ficha QU10001 según la web oficial (los mismos de quipu_lab/plantillas.py).
BLOQUES_MODELO = [
    {"id": "estatal-1", "cadena": "estado", "bloque": 1, "cuerdas_n": ["1", "2"], "objetivo": 800},
    {"id": "estatal-2", "cadena": "estado", "bloque": 2, "cuerdas_n": ["3", "4", "5", "6"], "objetivo": 700},
    {"id": "estatal-aparte", "cadena": "estado", "bloque": 3, "cuerdas_n": ["25"], "objetivo": 500},
    {"id": "local-1", "cadena": "comunidad", "bloque": 1, "cuerdas_n": ["7", "8", "9", "10", "11", "12"], "objetivo": 800},
    {"id": "local-2", "cadena": "comunidad", "bloque": 2, "cuerdas_n": [str(i) for i in range(13, 22)], "objetivo": 580},
    {"id": "local-aparte", "cadena": "comunidad", "bloque": 3, "cuerdas_n": ["26"], "objetivo": 500},
]
PUNTOS_HISTORICOS = ["estilo", "procedencia", "fecha", "escala", "decimal", "bordes_color", "grupos", "completitud",
                     "no_duplicado", "revisable"]


def _limpio(x):
    """Convierte NaN/NA de pandas y numpy a None, y los números de numpy a tipos de Python."""
    if x is None:
        return None
    try:
        if pd.isna(x):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(x, "item"):
        x = x.item()
    if isinstance(x, float):
        return round(x, 6)
    return x


def leer_modelo(ruta: Path = FICHA) -> dict:
    """La ficha QU10001 con sus bloques y los 7 grupos de la web oficial. No depende de ningún resultado."""
    filas = list(csv.DictReader(ruta.open(encoding="utf-8")))
    estado = {"1", "2", "3", "4", "5", "6", "25"}
    comunidad = {str(i) for i in range(7, 22)} | {"26"}
    cuerdas = []
    for f in filas:
        n = f["cuerda"]
        sub = n.split(".")[0] if "." in n else None
        lado = "fuera" if sub else ("estado" if n in estado else "comunidad" if n in comunidad else "fuera")
        cuerdas.append({"n": n, "color": f["color_ascher"], "valor": int(f["valor"]), "lado": lado,
                        "grupo_web": int(f["grupo_web"]) if f["grupo_web"] else None, "subsidiaria_de": sub,
                        "espacio_web_cm": float(f["espacio_web_cm"]) if f["espacio_web_cm"] else None})
    grupos = []
    for g in sorted({c["grupo_web"] for c in cuerdas if c["grupo_web"] is not None}):
        miembros = [c for c in cuerdas if c["grupo_web"] == g and not c["subsidiaria_de"]]
        esp = [c["espacio_web_cm"] for c in miembros if c["espacio_web_cm"] is not None]
        grupos.append({"grupo": g, "cuerdas_n": [c["n"] for c in miembros], "espacio_web_cm": esp[-1] if esp else None})
    return {"cuerdas": cuerdas, "bloques": BLOQUES_MODELO, "grupos": grupos,
            "fuente": "recursos/ficha-QU10001-completa.csv; grupos y espacios ilustrativos de la web oficial"}


def _histograma(valores, real, n_bins=36) -> dict:
    v = pd.Series(valores, dtype="float64").dropna()
    lo = float(v.min())
    hi = float(max(v.max(), real))
    if hi <= lo:
        hi = lo + 1e-6
    ancho = (hi - lo) / n_bins
    bordes = [lo + i * ancho for i in range(n_bins + 1)]
    idx = ((v - lo) / ancho).clip(0, n_bins - 1e-9).astype(int)
    conteos = [int((idx == i).sum()) for i in range(n_bins)]
    return {"bordes": [round(b, 6) for b in bordes], "conteos": conteos, "real": round(float(real), 6),
            # misma regla de empates que el motor (quipu_lab/ejecutar.py): nulo ≥ real − 1e-12
            "b_mayor_igual_hist": int((v >= real - 1e-12).sum())}


def _metrica(metricas: pd.DataFrame | None, metrica: str, subconjunto: str):
    if metricas is None or metricas.empty:
        return None
    f = metricas[(metricas["metrica"] == metrica) & (metricas["subconjunto"] == subconjunto)]
    if f.empty:
        return None
    return f.iloc[0]


def _revisar_automatico(ev: list[dict], cuerdas: pd.DataFrame) -> list[dict]:
    """Pedidos de re-inspección que salen solos de la evidencia (TE-12): vacíos dentro de bloques encontrados y
    cortes de color o de grupo que no coinciden con el borde del bloque."""
    pedidos = []
    por_orden = cuerdas.set_index("orden")
    for b in ev:
        if not b.get("encontrado"):
            continue
        tramo = por_orden.loc[b["desde"]:b["hasta"]]
        vacias = tramo[tramo["valor"].isna()]
        if len(vacias) == 1:
            p = _limpio(vacias.iloc[0]["posicion"])
            pedidos.append({"tipo": "vacio", "posicion": p, "bloque": b["bloque"], "cadena": b["cadena"],
                            "valor_que_cierra": _limpio(b["residuo"])})
        elif len(vacias) > 1:
            pedidos.append({"tipo": "vacios", "posiciones": [_limpio(x) for x in vacias["posicion"]],
                            "bloque": b["bloque"], "cadena": b["cadena"], "valor_que_cierra": _limpio(b["residuo"])})
        if not b.get("borde_color"):
            pedidos.append({"tipo": "borde_color", "bloque": b["bloque"], "cadena": b["cadena"],
                            "posiciones": [_limpio(tramo.iloc[0]["posicion"]), _limpio(tramo.iloc[-1]["posicion"])]})
        if not b.get("borde_grupo"):
            pedidos.append({"tipo": "borde_grupo", "bloque": b["bloque"], "cadena": b["cadena"],
                            "posiciones": [_limpio(tramo.iloc[0]["posicion"]), _limpio(tramo.iloc[-1]["posicion"])]})
    return pedidos


def armar_paquete(*, cuerdas: pd.DataFrame, grupos: pd.DataFrame, quipus_meta: pd.DataFrame, colores: pd.DataFrame,
                  puntajes: pd.DataFrame, nulos: pd.DataFrame, experimentos: pd.DataFrame,
                  distribucion_nula: pd.DataFrame | None = None, metricas: pd.DataFrame | None = None,
                  candidatos: pd.DataFrame | None = None, tablero: pd.DataFrame | None = None,
                  fuentes_externas: list[dict] | None = None, id_experimento: str, idea_id: str,
                  plantilla: str = "ficha_QU10001", n_ranking: int = 20, todos: bool = False,
                  ficticio: bool = False, modelo: dict | None = None, ordenar_por: str = "z") -> dict:
    """Arma el paquete. Las tablas llevan las columnas de `esquemas.md`:

    - `cuerdas`: `quipus_limpios`; `grupos`: `grupos_limpios`.
    - `quipus_meta`: la tabla `quipus` del SQLite (`codigo_qu`, `alias`, `museo`, `procedencia`).
    - `colores`: `catalogo_colores` del SQLite (`codigo`, `r`, `g`, `b` entre 0 y 1).
    - `puntajes`, `nulos`, `experimentos`, `metricas`: las del motor, ya filtradas o no por experimento.
    - `distribucion_nula`: la tabla nueva del contrato (§3.5); `candidatos`: la de la etapa 6 (§3.4).

    `ordenar_por`: `z` (diseño §2bis.2, lo normal) o `p_valor` (de menor a mayor, desempate por z: es lo que usa el
    prototipo ficticio). El puntaje de orden queda en `ranking[].puntaje_orden` y el criterio en `meta.orden_por`.
    """
    if ordenar_por not in ("z", "p_valor"):
        raise ValueError("ordenar_por debe ser 'z' o 'p_valor'")
    exp = experimentos[experimentos["id_experimento"] == id_experimento].iloc[0]
    p = puntajes[(puntajes["id_experimento"] == id_experimento) & (puntajes["idea_id"] == idea_id)
                 & (puntajes["plantilla"] == plantilla) & (puntajes["clase_unidad"] == "real")]
    nu = nulos[(nulos["id_experimento"] == id_experimento) & (nulos["idea_id"] == idea_id)
               & (nulos["plantilla"] == plantilla) & (nulos["clase_unidad"] == "real")]
    mejor = p[p["direccion"] == "mejor"].set_index("unidad_id")
    nu_m = nu[nu["direccion"] == "mejor"].set_index("unidad_id")

    # Elegibles: la marca está en quipus_limpios, por unidad (codigo_qu/codigo_kh).
    cuerdas = cuerdas.copy()
    cuerdas["unidad_id"] = cuerdas["codigo_qu"] + "/" + cuerdas["codigo_kh"]
    elegibles = set(cuerdas.loc[cuerdas["elegible"], "unidad_id"])
    tabla = nu_m.loc[[u for u in nu_m.index if u in elegibles and pd.notna(nu_m.loc[u, "z"])]].copy()
    tabla["s"] = tabla["z"] if ordenar_por == "z" else -tabla["p_valor"].map(math.log10) + 0.001 * tabla["z"]
    tabla = tabla.sort_values("s", ascending=False)
    orden_ranking = list(tabla.index)

    ranking = []
    for puesto, u in enumerate(orden_ranking[:n_ranking], start=1):
        filas = p[p["unidad_id"] == u]
        dirs = filas[filas["direccion"].isin(["directa", "invertida"])]
        gan = dirs.sort_values("puntaje", ascending=False).iloc[0] if not dirs.empty else mejor.loc[u]
        ev = json.loads(gan["evidencia_json"])
        n = nu_m.loc[u]
        sub = f"unidad={u}"
        fila = {
            "puesto": puesto, "unidad_id": u, "puntaje": _limpio(mejor.loc[u, "puntaje"]),
            "puntaje_orden": _limpio(tabla.loc[u, "s"]),
            "direccion_ganadora": _limpio(gan["direccion"]), "exacto": bool(gan["exacto"]),
            "n_vacios_en_bloques": int(gan["n_vacios_en_bloques"]), "evidencia": ev,
            "z": _limpio(n["z"]), "p_valor": _limpio(n["p_valor"]), "b_hechas": int(n["b_hechas"]),
            "b_mayor_igual": int(n["b_mayor_igual"]), "q_bh": _limpio(n.get("q_bh")), "p_maxt": _limpio(n.get("p_maxt")),
            "parado_temprano": bool(n.get("parado_temprano", False)),
        }
        for campo, metrica in [("frec_top5", "frec_top5"), ("curva_especificacion", "curva_especificacion"),
                               ("lr", "LR"), ("especificidad", "especificidad")]:
            m = _metrica(metricas, metrica, sub)
            fila[campo] = _limpio(m["valor"]) if m is not None else None
            fila[campo + "_ic"] = ([_limpio(m["ic_bajo"]), _limpio(m["ic_alto"])]
                                   if m is not None and pd.notna(m.get("ic_bajo")) else None)
        m = _metrica(metricas, "rango", sub)
        fila["rango_ic"] = [_limpio(m["ic_bajo"]), _limpio(m["ic_alto"])] if m is not None else None
        m = _metrica(metricas, "aguanta_papel_1549", sub)
        fila["aguanta_papel_1549"] = bool(m["valor"]) if m is not None else None
        fila["lr_fuera_de_rango"] = bool(fila["lr"] is None and _metrica(metricas, "LR_fuera", sub) is not None)
        c = None
        if candidatos is not None and not candidatos.empty:
            cc = candidatos[(candidatos["id_experimento"] == id_experimento) & (candidatos["unidad_id"] == u)]
            c = cc.iloc[0] if not cc.empty else None
        fila["clase"] = _limpio(c["clase"]) if c is not None else None
        fila["lista_historica"] = (json.loads(c["lista_historica_json"]) if c is not None and pd.notna(c["lista_historica_json"])
                                   else {k: None for k in PUNTOS_HISTORICOS})
        cu = cuerdas[cuerdas["unidad_id"] == u].sort_values("orden")
        fila["revisar"] = (json.loads(c["revisar_json"]) if c is not None and pd.notna(c.get("revisar_json"))
                           else _revisar_automatico(ev, cu))
        fila["nota"] = _limpio(c["nota"]) if c is not None and "nota" in c else None
        ranking.append(fila)

    # Quipus que se dibujan: los del ranking (o todos en modo equipo).
    ids = orden_ranking[:n_ranking] if not todos else sorted(cuerdas["unidad_id"].unique())
    meta_q = quipus_meta.set_index("codigo_qu")
    quipus = {}
    for u in ids:
        cu = cuerdas[cuerdas["unidad_id"] == u].sort_values("orden")
        qu, kh = u.split("/")
        gr = grupos[(grupos["codigo_qu"] == qu) & (grupos["codigo_kh"] == kh)].sort_values("orden_grupo")
        mq = meta_q.loc[qu] if qu in meta_q.index else {}
        quipus[u] = {
            "codigo_qu": qu, "codigo_kh": kh,
            "alias": _limpio(mq.get("alias")) if len(mq) else None,
            "museo": _limpio(mq.get("museo")) if len(mq) else None,
            "procedencia": _limpio(mq.get("procedencia")) if len(mq) else None,
            "elegible": bool(cu["elegible"].iloc[0]),
            "marca_duplicado": _limpio(cu["marca_duplicado"].dropna().iloc[0]) if cu["marca_duplicado"].notna().any() else None,
            "marca_fragmento": _limpio(cu["marca_fragmento"].dropna().iloc[0]) if cu["marca_fragmento"].notna().any() else None,
            "marca_invertido": bool(cu["marca_invertido"].any()), "errata_decimal": bool(cu["errata_decimal"].any()),
            "puesto": orden_ranking.index(u) + 1 if u in orden_ranking else None,
            "z": _limpio(nu_m.loc[u, "z"]) if u in nu_m.index else None,
            "q_bh": _limpio(nu_m.loc[u, "q_bh"]) if u in nu_m.index else None,
            "cuerdas": [[_limpio(r[c]) for c in COLUMNAS_CUERDA] for _, r in cu.iterrows()],
            "grupos": [{c: _limpio(r[c]) for c in COLUMNAS_GRUPO} for _, r in gr.iterrows()],
        }
        if u in mejor.index and u not in [f["unidad_id"] for f in ranking]:
            filas = p[(p["unidad_id"] == u) & p["direccion"].isin(["directa", "invertida"])]
            if not filas.empty:
                quipus[u]["evidencia"] = json.loads(filas.sort_values("puntaje", ascending=False).iloc[0]["evidencia_json"])

    usados = {c for q in quipus.values() for fila in q["cuerdas"] for c in str(fila[7] or "").replace("-", ":").replace("%", ":").replace("|", ":").split(":") if c}
    usados |= {c["color"].split(":")[0] for c in (modelo or leer_modelo())["cuerdas"]} | {
        x for c in (modelo or leer_modelo())["cuerdas"] for x in c["color"].split(":")}
    colores_rgb = {r["codigo"]: "#%02x%02x%02x" % tuple(round(float(r[k]) * 255) for k in "rgb")
                   for _, r in colores.iterrows() if r["codigo"] in usados}

    nulos_hist = {}
    if distribucion_nula is not None and not distribucion_nula.empty:
        dn = distribucion_nula[(distribucion_nula["id_experimento"] == id_experimento)
                               & (distribucion_nula["idea_id"] == idea_id) & (distribucion_nula["plantilla"] == plantilla)
                               & (distribucion_nula["direccion"] == "mejor")]
        for f in ranking:
            v = dn.loc[dn["unidad_id"] == f["unidad_id"], "puntaje"]
            if v.empty:
                continue
            h = _histograma(v, float(mejor.loc[f["unidad_id"], "puntaje"]))  # sin redondear: decide los empates
            n = nu_m.loc[f["unidad_id"]]
            h.update({"media": _limpio(n["media_nula"]), "desv": _limpio(n["desv_nula"]), "b_hechas": int(n["b_hechas"]),
                      "b_mayor_igual": int(n["b_mayor_igual"])})
            nulos_hist[f["unidad_id"]] = h

    quinto_sexto = None
    if len(ranking) >= 6:
        f5, f6 = ranking[4], ranking[5]
        m = _metrica(metricas, "dif_5_6", "puestos=5,6")
        ic = [_limpio(m["ic_bajo"]), _limpio(m["ic_alto"])] if m is not None else None
        quinto_sexto = {"unidad_5": f5["unidad_id"], "unidad_6": f6["unidad_id"], "z_5": f5["z"], "z_6": f6["z"],
                        "diferencia": _limpio(f5["puntaje_orden"] - f6["puntaje_orden"]), "diferencia_ic": ic,
                        "toca_cero": (ic[0] <= 0) if ic else None, "n_repeticiones": int(m["n"]) if m is not None else None}

    metodo = {"recuperacion": [], "falsas_alarmas": [], "ks_d": None, "descartes": [], "fuentes_externas": fuentes_externas or [],
              "experimentos": []}
    if metricas is not None and not metricas.empty:
        for _, r in metricas[metricas["metrica"] == "R@5"].iterrows():
            ruido = dict(kv.split("=") for kv in r["subconjunto"].split(";")).get("ruido")
            metodo["recuperacion"].append({"ruido": float(ruido), "valor": _limpio(r["valor"]), "ic_bajo": _limpio(r["ic_bajo"]),
                                           "ic_alto": _limpio(r["ic_alto"]), "n": int(r["n"])})
        metodo["recuperacion"].sort(key=lambda x: x["ruido"])
        for _, r in metricas[metricas["metrica"].str.startswith("FPR@")].iterrows():
            metodo["falsas_alarmas"].append({"alfa": float(r["metrica"].split("@")[1]), "valor": _limpio(r["valor"]),
                                             "ic_bajo": _limpio(r["ic_bajo"]), "ic_alto": _limpio(r["ic_alto"]), "n": int(r["n"])})
        metodo["falsas_alarmas"].sort(key=lambda x: x["alfa"])
        k = metricas[metricas["metrica"] == "KS_D"]
        metodo["ks_d"] = _limpio(k.iloc[0]["valor"]) if not k.empty else None
    if tablero is not None:
        t = tablero[tablero["veredicto"] == "No aplica"].head(8)
        metodo["descartes"] = [{"id": r["id"], "nombre": r["nombre"], "razon": r["razon_datos"]} for _, r in t.iterrows()]
    for _, r in experimentos.iterrows():
        metodo["experimentos"].append({c: _limpio(r[c]) for c in ["id_experimento", "tamano", "version_codigo", "huella_salida", "n_unidades"]})

    return {
        "meta": {"ficticio": bool(ficticio), "generado_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                 "version_codigo": _limpio(exp["version_codigo"]), "id_experimento": id_experimento,
                 "huella_salida": _limpio(exp["huella_salida"]), "preregistro_sha256": _limpio(exp.get("preregistro_sha256")),
                 "corpus": _limpio(exp["corpus"]), "n_quipus": int(cuerdas["codigo_qu"].nunique()),
                 "n_elegibles": int(cuerdas.loc[cuerdas["elegible"], "codigo_qu"].nunique()),
                 "plantilla": plantilla, "idea_id": idea_id, "direccion": "mejor", "columnas_cuerda": COLUMNAS_CUERDA,
                 "orden_por": ordenar_por,
                 "n_senuelos": (int(metricas.loc[metricas["metrica"] == "especificidad", "n"].max())
                                if metricas is not None and (metricas["metrica"] == "especificidad").any() else None),
                 "quipus_completos": bool(todos)},
        "modelo": modelo or leer_modelo(),
        "colores_rgb": colores_rgb,
        "quipus": quipus,
        "ranking": ranking,
        "nulos_hist": nulos_hist,
        "quinto_sexto": quinto_sexto,
        "metodo": metodo,
    }


# ---------------------------------------------------------------------------------------------------------------------
# Ranking de una combinación (etapa 4: CB-01 = Cauchy de N3-01, N0-02 y N1-24). Agregado en la etapa U2.
# ---------------------------------------------------------------------------------------------------------------------

# Qué mide cada entrada de la combinación, en palabras (lo usa la ficha).
ENTRADAS = {
    "N3-01": {"corto": "cadena completa", "en": "full chain"},
    "N0-02": {"corto": "cadena corta", "en": "short chain"},
    "N1-24": {"corto": "bordes de grupo", "en": "group boundaries"},
}
# Bloque k (1 a 6) de la cadena completa de N3-01 → bloque del modelo (quipu_lab/detectores/cadena.py, `cadena_completa`).
CADENA_COMPLETA = {1: ("estado", 1), 2: ("estado", 2), 3: ("comunidad", 1), 4: ("comunidad", 2), 5: ("estado", 3),
                   6: ("comunidad", 3)}


def _finito(x):
    """Como `_limpio`, pero ±inf (z con desviación nula 0) también pasa a None: JSON no admite infinitos."""
    x = _limpio(x)
    if isinstance(x, float) and math.isinf(x):
        return None
    return x


def _direccion(ev: list[dict]) -> str | None:
    """Sentido de lectura de una cadena: los bloques 1 y 2 van seguidos; si el 1 queda a la derecha, se leyó al revés."""
    d = {b["bloque"]: b for b in ev}
    if 1 in d and 2 in d:
        return "invertida" if d[1]["desde"] > d[2]["desde"] else "directa"
    return None


def _quipus_y_colores(ids, cuerdas, grupos, quipus_meta, colores, info_puesto, modelo):
    """Cuerdas, grupos, marcas y metadatos de cada quipu que se dibuja, y los RGB de los colores que aparecen."""
    meta_q = quipus_meta.set_index("codigo_qu")
    quipus = {}
    for u in ids:
        cu = cuerdas[cuerdas["unidad_id"] == u].sort_values("orden")
        qu, kh = u.split("/")
        gr = grupos[(grupos["codigo_qu"] == qu) & (grupos["codigo_kh"] == kh)].sort_values("orden_grupo")
        mq = meta_q.loc[qu] if qu in meta_q.index else {}
        q = {
            "codigo_qu": qu, "codigo_kh": kh,
            "alias": _limpio(mq.get("alias")) if len(mq) else None,
            "museo": _limpio(mq.get("museo")) if len(mq) else None,
            "procedencia": _limpio(mq.get("procedencia")) if len(mq) else None,
            "elegible": bool(cu["elegible"].iloc[0]),
            "marca_duplicado": _limpio(cu["marca_duplicado"].dropna().iloc[0]) if cu["marca_duplicado"].notna().any() else None,
            "marca_fragmento": _limpio(cu["marca_fragmento"].dropna().iloc[0]) if cu["marca_fragmento"].notna().any() else None,
            "marca_invertido": bool(cu["marca_invertido"].any()), "errata_decimal": bool(cu["errata_decimal"].any()),
            "cuerdas": [[_limpio(r[c]) for c in COLUMNAS_CUERDA] for _, r in cu.iterrows()],
            "grupos": [{c: _limpio(r[c]) for c in COLUMNAS_GRUPO} for _, r in gr.iterrows()],
        }
        q.update(info_puesto.get(u, {"puesto": None, "z": None, "q_bh": None}))
        quipus[u] = q
    usados = {c for q in quipus.values() for fila in q["cuerdas"]
              for c in str(fila[7] or "").replace("-", ":").replace("%", ":").replace("|", ":").split(":") if c}
    usados |= {x for c in modelo["cuerdas"] for x in c["color"].split(":")}
    colores_rgb = {r["codigo"]: "#%02x%02x%02x" % tuple(round(float(r[k]) * 255) for k in "rgb")
                   for _, r in colores.iterrows() if r["codigo"] in usados}
    return quipus, colores_rgb


def clasificar_bloques(bloques: list[dict]) -> dict:
    """Bloques encontrados por N3-01, separados como en las fichas de la etapa 6 (`herramientas/fichas_6.py`,
    `clasificar_bloques`): cuadran con los valores registrados (sin cuerdas vacías y error ≤ 2 %), se acercan (sin vacías,
    error mayor) o solo cierran si una cuerda vacía tuviera cierto valor."""
    sin_vacias = [b for b in bloques if not b.get("n_vacios")]
    return {"cuadran": sum(1 for b in sin_vacias if b["error"] <= 0.02),
            "cerca": sum(1 for b in sin_vacias if b["error"] > 0.02),
            "vacias": sum(1 for b in bloques if b.get("n_vacios"))}


def _top5_final(fila: dict, c, enc: list[dict], fin: pd.DataFrame | None, fam: pd.DataFrame | None) -> dict:
    """Lo que la demo necesita del top 5 final (etapa 6 y M1). Nada se recalcula: se lee de sus tablas."""
    u = fila["unidad_id"]
    out = {"puesto_final": int(c["puesto"]) if c is not None and pd.notna(c.get("puesto")) else None,
           "bloques_clas": clasificar_bloques(enc), "criterio": None, "en_palabras": None, "listas_falsas": None,
           "multiverso_top5": None}
    if fam is not None and u in fam.index and pd.notna(fam.loc[u, "pct_CB-01"]):
        f = fam.loc[u]
        n_s = int(f["n_sen_m1"])
        # percentil = (1 + #{listas falsas con z menor}) / (1 + n_s) (preregistro, m1_seleccion_top5): X = percentil·(n_s + 1) − 1
        out["listas_falsas"] = {"gana": int(round(float(f["pct_CB-01"]) * (n_s + 1) - 1)), "n": n_s,
                                "supera": bool(f["supera_senuelos"])}
    if fin is not None and u in fin.index:
        r = fin.loc[u]
        out["criterio"] = {k: _finito(r[k]) for k in ("S", "E", "K", "G", "P")}
        out["multiverso_top5"] = _finito(r["pct_top5_multiverso_B5000"])
        # Las mismas condiciones que la columna «En palabras» del README (herramientas/armar_entrega_7.py, en_palabras)
        zb = _finito(r["zB_N1-24"])
        out["en_palabras"] = {
            "cortes_grupo": zb is not None and zb >= 3,
            "estable_multiverso": out["multiverso_top5"] is not None and out["multiverso_top5"] >= 0.7,
            "no_destaca_corpus": fila["p_maxt"] is not None and fila["p_maxt"] >= 0.2,
            "repite_anterior": _finito(r["rep_frac"]) if pd.notna(r["rep_frac"]) and r["rep_frac"] >= 0.3 else None,
        }
    return out


def armar_paquete_combinacion(*, ranking: pd.DataFrame, cuerdas: pd.DataFrame, grupos: pd.DataFrame,
                              quipus_meta: pd.DataFrame, colores: pd.DataFrame, nulos_fijas: dict[str, pd.DataFrame],
                              distribucion_nula: pd.DataFrame, metricas: pd.DataFrame | None,
                              experimentos: pd.DataFrame, id_experimento: str, combinacion: str,
                              entradas: list[str], principal: str = "N3-01", plantilla: str = "ficha_QU10001",
                              candidatos: pd.DataFrame | None = None, corpus: dict | None = None,
                              calibracion: dict | None = None, descartes: list[dict] | None = None,
                              fuentes_externas: list[dict] | None = None, huella_ranking: str | None = None,
                              n_ranking: int = 20, todos: bool = False, modelo: dict | None = None,
                              final: pd.DataFrame | None = None, familia_m1: pd.DataFrame | None = None,
                              parecido: pd.DataFrame | None = None, sumas: dict | None = None,
                              parecido_def: dict | None = None) -> dict:
    """Paquete de la demo cuando el ranking es una **combinación** de detectores (etapa 4).

    - `ranking`: `salidas/etapa4/<corpus>/<tamano>/ranking_principal_td06.parquet`: una fila por ficha con `puesto`,
      `p_comb`, `zbar`, `puntaje_orden`, `q_bh`, `p_maxt`, las columnas `<campo>__<idea>` de cada entrada y la
      evidencia `evid__<idea>`. Lo escribe `herramientas/analizar_4.py` y `top10_4.py`; aquí no se recalcula nada.
    - `nulos_fijas`: por entrada, la tabla `nulos` de su corrida con B fijo (la misma de `distribucion_nula`), para que el
      histograma y `b_mayor_igual` salgan de la misma tabla (TM-03).
    - El dibujo y las frases usan la evidencia de `principal` (N3-01: la cadena completa de 6 bloques).

    Diferencias con `armar_paquete` (contrato §3.4 y §3.5, sección «Ranking de una combinación»):
    `ranking[].p_valor` es el p combinado y `z` el z medio; `b_hechas` y `b_mayor_igual` son None (la combinación no
    tiene barajadas propias); cada fila trae `entradas` con el p, el z y la evidencia de cada detector; `nulos_hist[u]`
    trae un histograma **por entrada**.

    Top 5 final (etapa 6, U3): `candidatos.puesto` va como `ranking[].puesto_final` (criterio de la M1; `puesto` sigue
    siendo el de CB-01 por p). Con `final` (`salidas/etapa6/ranking_final.csv`) cada fila de la compuerta trae `criterio`
    (S, E, K, G y P) y `en_palabras`; con `familia_m1` (`salidas/m1/familia_m1.parquet`), `listas_falsas` («le gana a X de
    las N»).

    Parecido (28-nov, mentoría; descriptivo y posterior, no cambia ningún orden): con `parecido` (una fila por ficha, de
    `quipu_lab.parecido`) y `sumas` (unidad_id → lista de `parecido.sumas_de_otras`), el paquete trae `parecido` (tabla
    de todas las fichas para la pantalla de explorar, sección 8 del contrato), `ranking[].parecido` y, en cada quipu que se
    dibuja, `parecido` y `sumas_de_otras` (con las posiciones de las cuerdas).
    """
    modelo = modelo or leer_modelo()
    fin = final.set_index("unidad_id") if final is not None and not final.empty else None
    fam = familia_m1[familia_m1["plantilla"] == plantilla].set_index("unidad_id") if familia_m1 is not None else None
    cuerdas = cuerdas.copy()
    cuerdas["unidad_id"] = cuerdas["codigo_qu"] + "/" + cuerdas["codigo_kh"]
    rk = ranking[ranking["plantilla"] == plantilla].sort_values("puesto").reset_index(drop=True)
    if not rk["puntaje_orden"].is_monotonic_decreasing:
        raise ValueError("el ranking de la etapa 4 no está ordenado por puntaje_orden")
    top = rk.head(n_ranking)
    nf = {i: t[(t["plantilla"] == plantilla) & (t["direccion"] == "mejor") & (t["clase_unidad"] == "real")].set_index("unidad_id")
          for i, t in nulos_fijas.items()}

    filas = []
    for _, r in top.iterrows():
        u = r["unidad_id"]
        ent = {}
        for i in entradas:
            ev_i = json.loads(r[f"evid__{i}"]) if pd.notna(r.get(f"evid__{i}")) else []
            ent[i] = {"p_valor": _finito(r[f"p_valor__{i}"]), "z": _finito(r[f"z__{i}"]),
                      "b_hechas": _limpio(r[f"b_hechas__{i}"]), "b_mayor_igual": _limpio(r[f"b_mayor_igual__{i}"]),
                      "q_bh": _finito(r.get(f"q_bh__{i}")), "real": _finito(r.get(f"real__{i}")),
                      "nulo_degenerado": bool(pd.notna(r[f"desv_nula__{i}"]) and float(r[f"desv_nula__{i}"]) == 0.0),
                      "encontrados": _limpio(r.get(f"encontrados_{i}")), "evidencia": ev_i}
        ev = ent[principal]["evidencia"]
        enc = [b for b in ev if b.get("encontrado")]
        sub = f"unidad={u}"
        m_esp = _metrica(metricas, "especificidad", sub)
        m_lr = _metrica(metricas, "LR", sub)
        m_lrf = _metrica(metricas, "LR_fuera", sub)
        cu = cuerdas[cuerdas["unidad_id"] == u].sort_values("orden")
        c = None
        if candidatos is not None and not candidatos.empty:
            cc = candidatos[(candidatos["id_experimento"] == id_experimento) & (candidatos["unidad_id"] == u)]
            c = cc.iloc[0] if not cc.empty else None
        fila = {
            "puesto": int(r["puesto"]), "unidad_id": u, "puntaje_orden": _finito(r["puntaje_orden"]),
            "p_valor": _finito(r["p_comb"]), "z": _finito(r["zbar"]), "q_bh": _finito(r["q_bh"]), "p_maxt": _finito(r["p_maxt"]),
            "bits": _finito(r.get("bits")), "lfdr": _finito(r.get("lfdr_efron")),
            "b_hechas": None, "b_mayor_igual": None, "parado_temprano": True,
            "puntaje": ent[principal]["real"], "direccion_ganadora": _direccion(ev),
            "exacto": bool(enc) and all(not b.get("n_vacios") for b in enc),
            "n_vacios_en_bloques": int(sum(b.get("n_vacios") or 0 for b in enc)),
            "evidencia": ev, "entradas": ent,
            "n_cuerdas": _limpio(r.get("n_cuerdas")), "error_mediano": _finito(r.get(f"error_mediano_{principal}")),
            "especificidad": _finito(m_esp["valor"]) if m_esp is not None else _finito(r.get("espec_comb")),
            "especificidad_ic": ([_finito(m_esp["ic_bajo"]), _finito(m_esp["ic_alto"])] if m_esp is not None else None),
            "lr": _finito(m_lr["valor"]) if m_lr is not None else None,
            "lr_ic": [_finito(m_lr["ic_bajo"]), _finito(m_lr["ic_alto"])] if m_lr is not None else None,
            "lr_fuera_de_rango": m_lr is None and m_lrf is not None, "lr_escala": _limpio(r.get("LR_escala")),
            "puesto_papel": _limpio(r.get("puesto_papel")), "q_papel": _finito(r.get("q_papel")),
            # ¿sigue en el top 5 con la plantilla papel_1549? Sale del mismo ranking (columna puesto_papel de la etapa 4).
            "aguanta_papel_1549": (bool(int(r["puesto_papel"]) <= 5) if pd.notna(r.get("puesto_papel")) else None),
            "frec_top5": None, "frec_top5_ic": None, "rango_ic": None, "curva_especificacion": None, "curva_especificacion_ic": None,
            "ocupa_puesto": bool(r.get("ocupa_puesto", True)), "td06": _limpio(r.get("td06")),
            "sumas_fuertes_mk": bool(r.get("sumas_fuertes_MK", False)),
            "km_a_huanuco": _finito(r.get("km_a_huanuco_ciudad")), "precision_lugar": _limpio(r.get("precision")),
            "clase": _limpio(c["clase"]) if c is not None else None,
            "clase_preliminar": _limpio(r.get("clase_preliminar")) if c is None else None,
            "lista_historica": (json.loads(c["lista_historica_json"]) if c is not None and pd.notna(c["lista_historica_json"])
                                else {k: None for k in PUNTOS_HISTORICOS}),
            "revisar": (json.loads(c["revisar_json"]) if c is not None and pd.notna(c.get("revisar_json"))
                        else _revisar_automatico(ev, cu)),
            "nota": _limpio(c["nota"]) if c is not None and "nota" in c else None,
        }
        # Las métricas de la etapa 5 (frec_top5, rango, curva) entran solas cuando existan en `metricas`.
        for campo, metrica in [("frec_top5", "frec_top5"), ("curva_especificacion", "curva_especificacion")]:
            m = _metrica(metricas, metrica, sub)
            if m is not None:
                fila[campo] = _finito(m["valor"])
                fila[campo + "_ic"] = [_finito(m["ic_bajo"]), _finito(m["ic_alto"])]
        m = _metrica(metricas, "rango", sub)
        if m is not None:
            fila["rango_ic"] = [_finito(m["ic_bajo"]), _finito(m["ic_alto"])]
        m = _metrica(metricas, "aguanta_papel_1549", sub)
        if m is not None:
            fila["aguanta_papel_1549"] = bool(m["valor"])
        fila.update(_top5_final(fila, c, enc, fin, fam))
        filas.append(fila)

    info = {r["unidad_id"]: {"puesto": int(r["puesto"]), "z": _finito(r["zbar"]), "q_bh": _finito(r["q_bh"]),
                             "p_valor": _finito(r["p_comb"])} for _, r in rk.iterrows()}
    ids = list(top["unidad_id"]) if not todos else sorted(cuerdas["unidad_id"].unique())
    quipus, colores_rgb = _quipus_y_colores(ids, cuerdas, grupos, quipus_meta, colores, info, modelo)
    if todos:  # evidencia de los que no están en el ranking exportado, para el explorador
        resto = rk.set_index("unidad_id")
        for u in ids:
            if u in resto.index and u not in set(top["unidad_id"]) and pd.notna(resto.loc[u, f"evid__{principal}"]):
                quipus[u]["evidencia"] = json.loads(resto.loc[u, f"evid__{principal}"])

    nulos_hist = {}
    dn = distribucion_nula[(distribucion_nula["plantilla"] == plantilla) & (distribucion_nula["direccion"] == "mejor")]
    for f in filas:
        u, h_u = f["unidad_id"], {}
        for i in entradas:
            v = dn.loc[(dn["unidad_id"] == u) & (dn["idea_id"] == i), "puntaje"]
            if v.empty or u not in nf[i].index:
                continue
            n = nf[i].loc[u]
            real = float(ranking.loc[ranking["unidad_id"] == u, f"real__{i}"].iloc[0])
            if not math.isfinite(real) or v.dropna().empty:
                continue  # la entrada no es evaluable en este quipu (p vacío en el ranking): no hay histograma
            h = _histograma(v, real)
            h.update({"media": _finito(n["media_nula"]), "desv": _finito(n["desv_nula"]), "b_hechas": int(n["b_hechas"]),
                      "b_mayor_igual": int(n["b_mayor_igual"]), "p_valor": _finito(n["p_valor"]),
                      "id_experimento": _limpio(n.get("id_experimento"))})
            h_u[i] = h
        if h_u:
            nulos_hist[u] = h_u

    quinto_sexto = None
    if len(filas) >= 6:
        f5, f6 = filas[4], filas[5]
        m = _metrica(metricas, "dif_5_6", "puestos=5,6")
        ic = [_finito(m["ic_bajo"]), _finito(m["ic_alto"])] if m is not None else None
        quinto_sexto = {"unidad_5": f5["unidad_id"], "unidad_6": f6["unidad_id"], "z_5": f5["z"], "z_6": f6["z"],
                        "p_5": f5["p_valor"], "p_6": f6["p_valor"], "q_5": f5["q_bh"], "q_6": f6["q_bh"],
                        "diferencia": _finito(f5["puntaje_orden"] - f6["puntaje_orden"]), "diferencia_ic": ic,
                        # media de las repeticiones (mismas unidades que diferencia_ic; diferencia es la de la etapa 4)
                        "diferencia_rep": _finito(m["valor"]) if m is not None else None,
                        "toca_cero": (ic[0] <= 0) if ic else None, "n_repeticiones": int(m["n"]) if m is not None else None}

    tabla_parecido = (_agregar_parecido(parecido, sumas or {}, parecido_def, filas, quipus, rk, cuerdas, candidatos,
                                        id_experimento) if parecido is not None else None)

    cal = calibracion or {}
    metodo = {"recuperacion": cal.get("recuperacion", []), "falsas_alarmas": cal.get("falsas_alarmas", []),
              "ks_d": cal.get("ks_d"), "calibracion_fuente": cal.get("fuente"), "descartes": descartes or [],
              "fuentes_externas": fuentes_externas or [],
              "experimentos": [{c: _limpio(r[c]) for c in ["id_experimento", "tamano", "version_codigo", "huella_salida", "n_unidades"]}
                               for _, r in experimentos.iterrows()]}
    exp0 = experimentos.iloc[0]
    return {
        "meta": {"ficticio": False, "generado_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                 "version_codigo": _limpio(exp0["version_codigo"]), "id_experimento": id_experimento,
                 "huella_salida": huella_ranking, "preregistro_sha256": _limpio(exp0.get("preregistro_sha256")),
                 "corpus": _limpio(exp0["corpus"]), "n_quipus": int(cuerdas["codigo_qu"].nunique()),
                 "n_elegibles": int(cuerdas.loc[cuerdas["elegible"], "codigo_qu"].nunique()),
                 "m": int(rk["m"].iloc[0]) if "m" in rk else len(rk),
                 "plantilla": plantilla, "idea_id": combinacion, "combinacion": combinacion, "entradas": entradas,
                 "entradas_nombre": {i: ENTRADAS.get(i, {"corto": i, "en": i}) for i in entradas}, "principal": principal,
                 "direccion": "mejor", "columnas_cuerda": COLUMNAS_CUERDA, "orden_por": "p_valor",
                 "clase_definitiva": candidatos is not None and not candidatos.empty,
                 # top 5 final (etapa 6): fichas con puesto en `candidatos` (las que pasan la compuerta q < 0,20 de la M1)
                 "n_compuerta": (int(candidatos["puesto"].notna().sum()) if candidatos is not None and not candidatos.empty
                                 else None),
                 # parámetros de las corridas que nombran los textos (nada escrito a mano en la página)
                 "n_senuelos": (int(metricas.loc[metricas["metrica"] == "especificidad", "n"].max())
                                if metricas is not None and (metricas["metrica"] == "especificidad").any() else None),
                 "b_fijas": max((h["b_hechas"] for hu in nulos_hist.values() for h in hu.values()), default=None),
                 "b_max_bc": (int(pd.to_numeric(experimentos["b_por_unidad"], errors="coerce").max())
                              if "b_por_unidad" in experimentos else None),
                 "quipus_completos": bool(todos)},
        "modelo": modelo,
        "colores_rgb": colores_rgb,
        "quipus": quipus,
        "ranking": filas,
        "nulos_hist": nulos_hist,
        "quinto_sexto": quinto_sexto,
        "corpus": corpus or {},
        "metodo": metodo,
        **({"parecido": tabla_parecido} if tabla_parecido is not None else {}),
    }


CAMPOS_PARECIDO = ["bloques_encontrados", "con_valores_registrados", "n_bloques", "parecido_pct", "error_medio_pct",
                   "cortes_en_borde_de_grupo", "bordes_considerados", "direccion"]


def _agregar_parecido(parecido: pd.DataFrame, sumas: dict, definicion: dict | None, filas: list[dict], quipus: dict,
                      rk: pd.DataFrame, cuerdas: pd.DataFrame, candidatos: pd.DataFrame | None, id_experimento: str) -> dict:
    """Parecido con el modelo y cuerdas que valen la suma de otras (N0-20), sección 8 del contrato. Solo agrega campos:
    no toca ningún orden ni ningún p."""
    pa = parecido.set_index("unidad_id")
    info = rk.set_index("unidad_id")
    fin = {}
    if candidatos is not None and not candidatos.empty:
        cc = candidatos[candidatos["id_experimento"] == id_experimento]
        fin = {r["unidad_id"]: int(r["puesto"]) for _, r in cc.iterrows() if pd.notna(r.get("puesto"))}
    n_cu = cuerdas.groupby("unidad_id").size()

    def num(x):  # los enteros vuelven a ser enteros (pandas los pasa a float cuando hay None en la columna)
        x = _limpio(x)
        return int(x) if isinstance(x, float) and x.is_integer() else x

    def campos(u):
        return {c: num(pa.loc[u, c]) for c in CAMPOS_PARECIDO} if u in pa.index else None

    for f in filas:
        f["parecido"] = campos(f["unidad_id"])
    for u, q in quipus.items():
        q["parecido"] = campos(u)
        pos = [fila[COLUMNAS_CUERDA.index("posicion")] for fila in q["cuerdas"]]
        q["sumas_de_otras"] = [{"cuerda": int(s["cuerda"]), "posicion": pos[s["cuerda"]], "valor": _limpio(s["valor"]),
                                "tipo": s["tipo"], "sumandos": [int(i) for i in s["sumandos"]],
                                "sumandos_pos": [pos[i] for i in s["sumandos"]]} for s in sumas.get(u, [])]
    tabla = []
    for u, r in pa.iterrows():
        i = info.loc[u] if u in info.index else None
        tabla.append({
            "unidad_id": u, "codigo_qu": u.split("/")[0],
            "alias": _limpio(i["alias"]) if i is not None else None,
            "museo": str(i["museo"]).split(",")[0] if i is not None and pd.notna(i["museo"]) else None,
            "n_cuerdas": int(n_cu.get(u, 0)),
            "puesto": int(i["puesto"]) if i is not None else None, "puesto_final": fin.get(u),
            "p_valor": _finito(i["p_comb"]) if i is not None else None, "q_bh": _finito(i["q_bh"]) if i is not None else None,
            **{c: num(r[c]) for c in CAMPOS_PARECIDO},
            "evaluable": bool(r["evaluable"]), "n_sumas_de_otras": len(sumas.get(u, [])),
            "dibujo": u in quipus,
        })
    dist = {str(k): sum(1 for t in tabla if t["bloques_encontrados"] == k) for k in range(6, -1, -1)}
    return {"definicion": definicion or {}, "fichas": tabla, "distribucion": dist,
            "n_con_sumas_de_otras": sum(1 for t in tabla if t["n_sumas_de_otras"]),
            "nota": "descriptivo y posterior: no cambia el top 5 ni ningún orden; el valor p es el de CB-01",
            "fuente": "quipu_lab/parecido.py sobre las fichas de salidas/etapa5/multiverso_rankings.parquet (P0-principal)"}


def escribir(paquete: dict, carpeta: Path, nombre: str = "datos-demo") -> tuple[Path, Path]:
    """Escribe `<nombre>.json` (servidor) y `<nombre>.js` (doble clic, sin servidor)."""
    carpeta.mkdir(parents=True, exist_ok=True)
    texto = json.dumps(paquete, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    pj = carpeta / f"{nombre}.json"
    pjs = carpeta / f"{nombre}.js"
    pj.write_text(texto, encoding="utf-8")
    pjs.write_text("// Generado por demo/paquete.py. No editar a mano.\nwindow.DEMO_DATOS = " + texto + ";\n", encoding="utf-8")
    return pj, pjs


if __name__ == "__main__":  # pragma: no cover
    print("Usa generar_ficticios.py (U1) o exportar_demo.py (U2).")
