"""Arma `demo/datos/datos-corpus.js` y `.json` (fuera de git): las cuerdas de las 448 fichas del corpus para PiBot.

PiBot (`demo/index.html`) corre la búsqueda de la cadena larga N3-01 en el navegador (`demo/comparar.js`) sobre cada
ficha. Para eso necesita, de cada una, solo lo que usa la búsqueda y el dibujo:

- `v`: el valor de cada cuerda, en orden (`null` = cuerda sin nudos; nunca 0);
- `g`: los grupos físicos como largos de tramo (`[6, 6, 4]` = 6 cuerdas, otras 6, otras 4), cortados donde el corpus
  marca `borde_grupo` (así las fronteras de grupo son las mismas que usa Python, `datos._fronteras`);
- `c`: el color de Ascher de cada cuerda, como índice en la tabla `colores` (−1 = sin color);
- `r` (solo si hace falta): `{i: [mín, máx]}` de las cuerdas sin nudos cuyo rango no es [0, U] (U = percentil 99 de
  los valores de la ficha), por ejemplo las que tienen nudos parciales. Python usa esos rangos (`valor_min`,
  `valor_max`); sin ellos el parecido del navegador no sería idéntico;
- `p` (solo si hace falta): el número de cada cuerda cuando no es 1, 2, 3… (`posicion` del corpus);
- `qu`, `al`, `mu`, `pr`: código, alias, museo y procedencia (del SQLite del reto);
- `rg`: la región según la procedencia, con la regla `region()` de `herramientas/vf01.py` («Lima», «Ica», «otra» o
  «sin dato»), para el filtro «Región» de PiBot;
- `pp`: el p de cada una de las tres pruebas que forman CB-01, en este orden: N3-01 (la cadena larga), N0-02 (la cadena
  corta) y N1-24 (los bordes de grupo), de `salidas/m1/familia_m1.parquet` (`null` si la prueba no tiene p);
- `cc` y `ce`: la cadena corta que ganó en N0-02 («estado» = 800 · 700 · 500 o «comunidad» = 800 · 580 · 500) y
  cuántos de sus 3 bloques encontró (error ≤ 10 %). Salen de la evidencia guardada: `entradas` del ranking de
  `datos-real.json` y, para las demás fichas, `evid__N0-02` de la familia M1; si falta, `cadena_ordenada` (solo
  `puntuar`, sin barajadas). Con ellos PiBot dice «Por qué no parece casualidad».

No va el lfdr de Efron (`lfdr_efron`): 100 · (1 − lfdr) no es una probabilidad válida (con p ≥ 0,9 daba 56 a 57 %, más
que con p entre 0,5 y 0,9). PiBot muestra el p de CB-01 tal cual («0,18 % · 1 en 570»).

Son las mismas 448 fichas de `parecido.fichas` en `datos-real.js` (configuración P0-principal del multiverso de la
etapa 5). El p de CB-01, el q y el top 5 no van aquí: siguen saliendo del paquete de `exportar_demo.py`.

Uso (desde la raíz):  .venv/Scripts/python.exe -I demo/exportar_corpus.py
Comprobación:         node demo/probar_pibot.js   (el parecido del navegador = el de Python en las 448)
"""
from __future__ import annotations

import json
import math
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
SAL = RAIZ / "salidas"
SQLITE = RAIZ / "recursos" / "sqlite" / "quipus_hackathon.sqlite"
DESTINO = RAIZ / "demo" / "datos"
PRUEBAS = ["N3-01", "N0-02", "N1-24"]  # las tres entradas de CB-01, en el orden de `pp`


def tope_u(valores: list) -> int:
    """El mismo U que `topeU` de comparar.js: percentil 99 «higher» de los valores registrados, hacia arriba."""
    v = sorted(x for x in valores if x is not None)
    if not v:
        return 0
    return int(math.ceil(v[int(math.ceil(0.99 * (len(v) - 1)))]))


def tramos(borde: list[bool]) -> list[int]:
    """Largos de los tramos de grupo: un tramo nuevo empieza en cada cuerda con `borde_grupo` verdadero."""
    out = []
    for i, b in enumerate(borde):
        if i == 0 or b:
            out.append(1)
        else:
            out[-1] += 1
    return out


def _num(x) -> float | None:
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), 6)


def _cadena_de(evidencia) -> tuple[str | None, int]:
    """De la evidencia de N0-02: la cadena que ganó («estado» o «comunidad») y cuántos bloques encontró."""
    if isinstance(evidencia, str):
        evidencia = json.loads(evidencia) if evidencia.strip() else []
    evidencia = list(evidencia or [])
    if not evidencia:
        return None, 0
    nombre = str(evidencia[0].get("cadena") or "").split("@")[0] or None
    return nombre, sum(1 for b in evidencia if b.get("encontrado"))


def pruebas_por_ficha(ids: list[str]) -> dict:
    """{unidad_id: {pp, cc, ce}} para las fichas de `ids` (ver la cabecera). Comprueba que el ranking y la familia M1
    digan lo mismo, y cuenta en cuántas fichas `cadena_ordenada` recalculada da la misma cadena y los mismos bloques."""
    sys.path.insert(0, str(RAIZ))
    from quipu_lab import datos, detectores, plantillas  # noqa: E402
    fam = pd.read_parquet(SAL / "m1" / "familia_m1.parquet")
    fam = fam[fam["plantilla"] == "ficha_QU10001"].set_index("unidad_id")
    real = DESTINO / "datos-real.json"
    entradas = {}
    if real.exists():
        for r in json.loads(real.read_text(encoding="utf-8")).get("ranking", []):
            entradas[r["unidad_id"]] = r.get("entradas") or {}
    det = detectores.obtener("cadena_ordenada", {}, tolerancia="intervalo")
    pl = plantillas.obtener("ficha_QU10001")
    qs = {q.unidad_id: q for q in datos.cargar_quipus("oficial")}

    def recalcular(u):
        q = qs.get(u)
        if q is None:
            return None, 0
        rs = [det.puntuar(q, pl, d) for d in ("directa", "invertida")]
        if rs[0].puntaje is None:
            return None, 0
        r = rs[1] if rs[1].puntaje >= rs[0].puntaje else rs[0]  # con empate, «invertida» (como el motor)
        return _cadena_de(r.evidencia)

    out, iguales, comparadas = {}, 0, 0
    for u in ids:
        f = fam.loc[u] if u in fam.index else None
        pp = [_num(f[f"p_valor__{k}"]) if f is not None else None for k in PRUEBAS]
        e = entradas.get(u)
        if e:
            pr = [_num((e.get(k) or {}).get("p_valor")) for k in PRUEBAS]
            if f is not None and pr != pp:
                raise ValueError(f"{u}: el p de las pruebas no coincide entre el ranking ({pr}) y la familia M1 ({pp})")
            pp = pr
            cc, ce = _cadena_de((e.get("N0-02") or {}).get("evidencia"))
        elif f is not None:
            cc, ce = _cadena_de(f["evid__N0-02"])
        else:
            cc, ce = None, 0
        nuevo = recalcular(u)
        if cc is None:
            cc, ce = nuevo
        else:
            comparadas += 1
            iguales += nuevo == (cc, ce)
        out[u] = {"pp": pp, "cc": cc, "ce": ce}
    print(f"N0-02: cadena_ordenada recalculada = evidencia guardada en {iguales} de {comparadas} fichas")
    return out


def armar() -> dict:
    sys.path.insert(0, str(RAIZ))
    from herramientas.vf01 import region  # noqa: E402  (la misma regla del filtro por región de VF-01)
    mv = pd.read_parquet(SAL / "etapa5" / "multiverso_rankings.parquet")
    ids = list(mv.loc[mv["configuracion"] == "P0-principal", "unidad_id"])
    pruebas = pruebas_por_ficha(ids)
    d = pd.read_parquet(SAL / "limpios" / "quipus_limpios.parquet")
    d["unidad_id"] = d["codigo_qu"] + "/" + d["codigo_kh"]
    d = d[d["unidad_id"].isin(set(ids))].sort_values(["codigo_qu", "codigo_kh", "orden"], kind="mergesort")
    with sqlite3.connect(SQLITE) as c:
        meta = pd.read_sql("select codigo_qu, alias, museo, procedencia from quipus", c).set_index("codigo_qu")
        cat = pd.read_sql("select codigo, r, g, b from catalogo_colores", c)
    rgb = {r["codigo"]: "#%02x%02x%02x" % tuple(round(float(r[k]) * 255) for k in "rgb") for _, r in cat.iterrows()}
    colores: list[str] = []
    idx_color: dict[str, int] = {}
    quipus = []
    por_u = dict(tuple(d.groupby("unidad_id", sort=False)))
    for u in ids:
        t = por_u[u]
        valores = [None if pd.isna(x) else int(x) for x in t["valor"]]
        U = tope_u(valores)
        r = {}
        for i, (v, lo, hi) in enumerate(zip(valores, t["valor_min"], t["valor_max"])):
            if v is None and (int(lo) != 0 or int(hi) != U):
                r[str(i)] = [int(lo), int(hi)]
        cs = []
        for col in t["color"]:
            if col is None or (isinstance(col, float) and math.isnan(col)):
                cs.append(-1)
                continue
            if col not in idx_color:
                idx_color[col] = len(colores)
                colores.append(col)
            cs.append(idx_color[col])
        pos = [int(x) for x in t["posicion"]]
        qu = t["codigo_qu"].iloc[0]
        m = meta.loc[qu] if qu in meta.index else None
        texto = lambda k: (None if m is None or pd.isna(m[k]) else str(m[k]))  # noqa: E731
        q = {"u": u, "qu": qu, "al": texto("alias"), "mu": texto("museo"), "pr": texto("procedencia"),
             "rg": region(texto("procedencia")), **pruebas[u],
             "v": valores, "g": tramos([bool(x) for x in t["borde_grupo"]]), "c": cs}
        if r:
            q["r"] = r
        if pos != list(range(1, len(pos) + 1)):
            q["p"] = pos
        quipus.append(q)
    return {
        "meta": {"generado_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                 "n": len(quipus), "fuente": "salidas/limpios/quipus_limpios.parquet, las fichas P0-principal de "
                                             "salidas/etapa5/multiverso_rankings.parquet y recursos/sqlite (quipus, catalogo_colores)",
                 "nota": "las cuerdas, la región y el p de cada prueba: el parecido lo calcula el navegador; el p de "
                         "CB-01 y el top 5 vienen de datos-real.js",
                 "pruebas": PRUEBAS, "fuente_pruebas": "salidas/m1/familia_m1.parquet (p_valor__*, evid__N0-02) y "
                                                       "entradas del ranking de datos-real.json"},
        "colores": colores, "rgb": rgb,
        "quipus": quipus,
    }


def main() -> int:
    paq = armar()
    texto = json.dumps(paq, ensure_ascii=False, separators=(",", ":"))
    DESTINO.mkdir(parents=True, exist_ok=True)
    (DESTINO / "datos-corpus.json").write_text(texto, encoding="utf-8")
    (DESTINO / "datos-corpus.js").write_text("// Generado por demo/exportar_corpus.py. No editar a mano (fuera de git).\n"
                                             f"window.DATOS_CORPUS = {texto};\n", encoding="utf-8")
    n_c = sum(len(q["v"]) for q in paq["quipus"])
    n_r = sum(len(q.get("r", {})) for q in paq["quipus"])
    print(f"datos-corpus: {len(paq['quipus'])} fichas, {n_c} cuerdas, {n_r} cuerdas sin nudos con rango propio "
          f"({len(texto) / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
