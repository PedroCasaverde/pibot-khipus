"""Casos de prueba para «Compara tu quipu» (demo/comparar.js): lo que responde el detector de Python en cada quipu.

PiBot repite en JavaScript la búsqueda de la **cadena larga N3-01** (`cadena_con_huecos` con sus
parámetros por defecto, tolerancia «intervalo», plantilla `ficha_QU10001`, las dos lecturas). Este script corre el
detector de Python de verdad sobre una lista de quipus y guarda lo que responde en `demo/datos/comparar-fixtures.json`.
Después `node demo/probar_comparar.js` corre el JavaScript sobre los mismos quipus y compara bloque por bloque.

**Ningún quipu real del corpus.** Los casos son: la ficha QU10001 (pública) y variantes de ella (al revés, con cuerdas
sin nudos, por diez, cortada), quipus sintéticos al azar (con y sin cadenas escondidas, algunas al revés) y los 40 quipus
ficticios de la demo (`FIC-01`…`FIC-40`, inventados por `generar_ficticios.py`). El JSON no lleva ningún código QU/KH real.

Cómo se arma cada quipu (igual que `quipu_lab/datos.py` para una ficha del corpus):
* una cuerda sin nudos es `nan` en `valor` y un rango [0, U] en `vmin`/`vmax`;
* U = el percentil 99 de los valores registrados de la ficha (método «higher»), redondeado hacia arriba;
* las fronteras de grupo salen del número de grupo de cada cuerda (cambia el grupo = hay frontera).

Uso:  .venv\\Scripts\\python.exe demo\\fixtures_comparar.py          (unos segundos)
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from quipu_lab import datos, detectores, plantillas  # noqa: E402

SALIDA = Path(__file__).resolve().parent / "datos" / "comparar-fixtures.json"
FICTICIOS = Path(__file__).resolve().parent / "datos" / "datos-demo.json"
# El repositorio público solo lleva la versión .js del paquete ficticio (la que usan las pruebas del navegador): el mismo JSON
# detrás de `window.DEMO_DATOS = `. Con ella salen los mismos 40 casos ficticios.
FICTICIOS_JS = FICTICIOS.with_suffix(".js")
SEMILLA = 20261128
N_BLOQUES = 6


# ---------------------------------------------------------------------------------------------------------
# El quipu y el detector
# ---------------------------------------------------------------------------------------------------------

def tope_u(valores) -> float:
    """U de `datos.limpiar`: percentil 99 (método «higher») de los valores registrados, hacia arriba. Sin valores, 0."""
    v = np.array([x for x in valores if x is not None], dtype=np.float64)
    if not len(v):
        return 0.0
    return float(np.ceil(np.percentile(v, 99, method="higher")))


def fronteras_de(grupos, n: int) -> np.ndarray:
    """frontera[k] (k = 0…n): hay un cambio de grupo entre la cuerda k−1 y la k. Los extremos siempre son frontera."""
    f = np.zeros(n + 1, dtype=bool)
    f[0] = f[n] = True
    if grupos is not None:
        for k in range(1, n):
            f[k] = grupos[k] != grupos[k - 1]
    return f


def armar_quipu(valores, grupos=None) -> datos.Quipu:
    v = np.array([np.nan if x is None else float(x) for x in valores], dtype=np.float64)
    n = len(v)
    u = tope_u(valores)
    vacio = np.isnan(v)
    vmin = np.where(vacio, 0.0, v)
    vmax = np.where(vacio, u, v)
    fg = fronteras_de(grupos, n)
    return datos.Quipu("SINT/0", "SINT", "0", v, vmin, vmax, fg.copy(), fg, np.zeros(n, np.int32), np.zeros(n, np.int32),
                       np.zeros(n), np.full(n, np.nan), np.arange(n, dtype=np.int32), tope_u=u)


DETECTOR = detectores.obtener("cadena_con_huecos", {}, tolerancia="intervalo")
PLANTILLA = plantillas.obtener("ficha_QU10001")


def _limpio(ev: list[dict]) -> list[dict]:
    claves = ("bloque", "desde", "hasta", "objetivo", "suma", "n_vacios", "error", "encontrado")
    return [{k: (float(b[k]) if isinstance(b[k], (float, np.floating)) else b[k]) for k in claves} for b in ev]


def puntuar(valores, grupos=None) -> dict:
    """Las dos lecturas y la «mejor», con la misma regla que `ejecutar.procesar_unidad`: el mayor puntaje; si empatan,
    `max` de las tuplas (puntaje, dirección) elige «invertida» (la «i» va después de la «d»)."""
    q = armar_quipu(valores, grupos)
    res = {d: DETECTOR.puntuar(q, PLANTILLA, d) for d in ("directa", "invertida")}
    vals = [(r.puntaje, d) for d, r in res.items() if r.puntaje is not None]
    mejor = max(vals)[1] if vals else "directa"
    salida = {"U": q.tope_u, "evaluable": res["directa"].evaluable, "mejor": mejor}
    for d, r in res.items():
        salida[d] = {"puntaje": None if r.puntaje is None else float(r.puntaje), "evidencia": _limpio(r.evidencia)}
    salida["parecido"] = parecido(salida[mejor], mejor, len(valores), grupos)
    return salida


# ---------------------------------------------------------------------------------------------------------
# El «parecido» (la definición que comparten PiBot y el resumen de las fichas del corpus)
# ---------------------------------------------------------------------------------------------------------

def parecido(lectura: dict, direccion: str, n: int, grupos=None) -> dict:
    """Resumen descriptivo de la mejor cadena. No es un valor p: no dice si el parecido es más que suerte.

    * `bloques_encontrados`: bloques con error ≤ 10 % (campo `encontrado`), de 6.
    * `con_valores_registrados`: de esos, los que no dependen de cuerdas sin nudos (`n_vacios` = 0).
    * `parecido_pct`: redondeo de 100 × bloques_encontrados / 6.
    * `error_medio_pct`: 100 × el promedio del error de los 6 bloques. Un bloque que no aparece en la evidencia (no se
      encontró ningún tramo) cuenta con error 1, como en el puntaje: es 100 × (−puntaje) / 6.
    * Con grupos, `cortes_en_borde_de_grupo` de `bordes_considerados`: los bordes son el inicio de cada bloque de la
      evidencia y el fin del último, **en el sentido de lectura** de la cadena; los extremos del quipu (antes de la
      primera cuerda y después de la última) no cuentan, porque siempre son «frontera».
    """
    ev = lectura["evidencia"]
    if lectura["puntaje"] is None:
        return {"evaluable": False}
    enc = [b for b in ev if b["encontrado"]]
    out = {
        "evaluable": True,
        "bloques_encontrados": len(enc),
        "con_valores_registrados": sum(1 for b in enc if b["n_vacios"] == 0),
        "parecido_pct": int(math.floor(100 * len(enc) / N_BLOQUES + 0.5)),
        "error_medio_pct": 100 * (-lectura["puntaje"]) / N_BLOQUES,
    }
    if grupos is not None and ev:
        fg = fronteras_de(grupos, n)
        if direccion == "invertida":   # en la lectura al revés, el bloque «empieza» por su cuerda de más a la derecha
            bordes = [b["hasta"] + 1 for b in ev] + [ev[-1]["desde"]]
        else:
            bordes = [b["desde"] for b in ev] + [ev[-1]["hasta"] + 1]
        interiores = [i for i in bordes if 0 < i < n]
        out["cortes_en_borde_de_grupo"] = int(sum(bool(fg[i]) for i in interiores))
        out["bordes_considerados"] = len(interiores)
    return out


# ---------------------------------------------------------------------------------------------------------
# Los casos
# ---------------------------------------------------------------------------------------------------------

def ficha():
    """Las 26 cuerdas principales de la ficha QU10001 y sus 7 grupos de la web oficial."""
    p = PLANTILLA
    cs = [c for c in p.cuerdas if "." not in c.numero]
    return [c.valor for c in cs], [plantillas.grupo_web_7(c.numero) for c in cs], [c.color_ascher for c in cs]


def _al_azar(rng, n, p_vacio, redondos=True):
    vals = []
    for _ in range(n):
        if rng.random() < p_vacio:
            vals.append(None)
        elif redondos:
            vals.append(int(rng.choice([10, 20, 20, 40, 40, 60, 80, 100, 120, 150, 200, 240, 300, 400, 500, 1000])))
        else:
            vals.append(int(rng.integers(1, 700)))
    return vals


def _partir(rng, total, k):
    if k == 1:
        return [total]
    cortes = sorted(rng.choice(np.arange(1, total), size=k - 1, replace=False).tolist())
    return [b - a for a, b in zip([0] + cortes, cortes + [total])]


def _plantar(rng, vals, ruido=0.0, invertir=False):
    """Esconde la cadena larga (800 · 700 · 800 · 580 · 500 · 500) con huecos de 0 a 2 cuerdas, y de 0 a 15 antes de
    cada 500. Con `ruido`, cambia algunos valores ±10."""
    obj = [800, 700, 800, 580, 500, 500]
    nuevo = []
    for k, t in enumerate(obj):
        hueco = int(rng.integers(0, 16 if k >= 4 else 3)) if k else int(rng.integers(0, 6))
        nuevo += _al_azar(rng, hueco, 0.1)
        trozo = _partir(rng, t, int(rng.integers(1, 6)))
        nuevo += [max(1, x + int(rng.choice([-10, 10]))) if rng.random() < ruido else x for x in trozo]
    nuevo += _al_azar(rng, int(rng.integers(0, 8)), 0.1)
    inicio = int(rng.integers(0, len(vals) + 1))
    res = vals[:inicio] + nuevo + vals[inicio:]
    return res[::-1] if invertir else res


def _grupos_al_azar(rng, n):
    g, k = [], 0
    while len(g) < n:
        g += [k] * int(rng.integers(1, 9))
        k += 1
    return g[:n]


def casos() -> list[dict]:
    rng = np.random.default_rng(SEMILLA)
    v, g, col = ficha()
    lista = [
        {"nombre": "ficha QU10001", "valores": v, "grupos": g, "colores": col},
        {"nombre": "ficha sin grupos", "valores": v},
        {"nombre": "ficha al revés", "valores": v[::-1], "grupos": g[::-1]},
        {"nombre": "ficha y su espejo (empate de lecturas)", "valores": v + v[::-1]},
        {"nombre": "ficha con las cuerdas 3 y 14 sin nudos", "valores": [None if i in (2, 13) else x for i, x in enumerate(v)], "grupos": g},
        {"nombre": "ficha con 8 cuerdas sin nudos", "valores": [None if i % 3 == 1 else x for i, x in enumerate(v)], "grupos": g},
        {"nombre": "ficha por diez (valores grandes)", "valores": [10 * x for x in v], "grupos": g},
        {"nombre": "ficha por mil", "valores": [1000 * x for x in v]},
        {"nombre": "ficha sin las cuerdas 9 y 10", "valores": [x for i, x in enumerate(v) if i not in (8, 9)]},
        {"nombre": "primeras 12 cuerdas de la ficha", "valores": v[:12], "grupos": g[:12]},
        {"nombre": "ficha con 30 cuerdas ajenas al medio", "valores": v[:12] + _al_azar(rng, 30, 0.1) + v[12:]},
        {"nombre": "ficha con decimales", "valores": [x + 0.5 if i % 4 == 0 else x for i, x in enumerate(v)]},
        {"nombre": "solo dos cuerdas (no evaluable)", "valores": [800, 700]},
        {"nombre": "tres cuerdas", "valores": [800, 700, 500]},
        {"nombre": "cinco cuerdas", "valores": [400, 400, 700, 800, 580]},
        {"nombre": "tres valores y muchas sin nudos", "valores": [None, 800, None, None, 700, None, 500, None]},
        {"nombre": "todas sin nudos", "valores": [None] * 10},
        {"nombre": "vacío (sin cuerdas)", "valores": []},
        {"nombre": "una cuerda", "valores": [800]},
        {"nombre": "solo ceros", "valores": [0] * 12},
        {"nombre": "un solo número gigante", "valores": [5000, 10, 20, 30]},
        {"nombre": "500 por todos lados", "valores": [500] * 40},
        {"nombre": "cuerdas de 40", "valores": [40] * 80, "grupos": [i // 5 for i in range(80)]},
    ]
    for i in range(160):
        n = int(rng.integers(3, 120))
        p_vac = float(rng.choice([0.0, 0.05, 0.15, 0.3]))
        vals = _al_azar(rng, n, p_vac, redondos=bool(i % 3))
        tipo = i % 4
        if tipo == 1:
            vals = _plantar(rng, vals)
        elif tipo == 2:
            vals = _plantar(rng, vals, ruido=0.2, invertir=True)
        nombre = ["al azar", "con la cadena escondida", "con la cadena escondida al revés y con ruido", "al azar"][tipo]
        caso = {"nombre": f"sintético {i + 1:03d} ({nombre})", "valores": vals}
        if i % 2 == 0:
            caso["grupos"] = _grupos_al_azar(rng, len(vals))
        lista.append(caso)
    # Los 40 quipus ficticios de la demo (inventados por generar_ficticios.py)
    d = None
    if FICTICIOS.exists():
        d = json.loads(FICTICIOS.read_text(encoding="utf-8"))
    elif FICTICIOS_JS.exists():
        texto = FICTICIOS_JS.read_text(encoding="utf-8")
        d = json.loads(texto[texto.index("{"): texto.rindex("}") + 1])
    if d is not None:
        col = {c: i for i, c in enumerate(d["meta"]["columnas_cuerda"])}
        for u, q in d["quipus"].items():
            if not str(q["codigo_qu"]).startswith("FIC-"):
                continue
            filas = sorted(q["cuerdas"], key=lambda f: f[col["orden"]])
            lista.append({"nombre": f"ficticio {q['codigo_qu']}",
                          "valores": [None if f[col["valor"]] is None else f[col["valor"]] for f in filas],
                          "grupos": [f[col["grupo_uid"]] for f in filas]})
    return lista


def main() -> None:
    salida = []
    for c in casos():
        esperado = puntuar(c["valores"], c.get("grupos"))
        salida.append({**c, "esperado": esperado})
    texto = json.dumps(salida, ensure_ascii=False)  # ningún código real: solo la ficha QU10001 (pública), «sintético» y FIC-
    reales = set(re.findall(r"\b(?:QU|KH)\d+", texto)) - {"QU10001"}
    assert not reales, f"hay códigos de quipus reales en los casos: {sorted(reales)}"
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    meta = {"detector": "cadena_con_huecos", "parametros": DETECTOR.parametros, "tolerancia": DETECTOR.tolerancia,
            "plantilla": PLANTILLA.nombre, "n_casos": len(salida),
            "nota": "Generado por demo/fixtures_comparar.py. Solo la ficha pública, quipus sintéticos y los ficticios FIC-."}
    SALIDA.write_text(json.dumps({"meta": meta, "casos": salida}, ensure_ascii=False, indent=None, separators=(",", ":")) + "\n",
                      encoding="utf-8")
    seis = sum(1 for c in salida if c["esperado"].get("parecido", {}).get("bloques_encontrados") == 6)
    print(f"{len(salida)} casos en {SALIDA} ({seis} con los 6 bloques)")


if __name__ == "__main__":
    main()
