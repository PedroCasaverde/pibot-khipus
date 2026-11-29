"""Red de parecidos de PiBot (herramientas/red_parecidos.py y demo/red_pares.js), con datos inventados.

1. La similitud del par es simétrica: el promedio de los dos sentidos; si falta uno, el otro; si faltan los dos, nada.
2. El grafo de vecinos no tiene lazos, solo une pares con similitud ≥ 50 y cada khipu elige a lo más 5.
3. La permutación con etiquetas al azar da un p alrededor de 0,5; con etiquetas plantadas, un p chico (también por el
   camino completo: matriz → vecinos → familias de Louvain).
4. Barajar dentro de cada transcriptor quita una homofilia de región que solo viene del transcriptor (la trampa).
5. Las etiquetas: «Unknown» no es un lugar; variantes del mismo sitio y del mismo museo.
6. Si Node está instalado: demo/red_pares.js da, en khipus inventados, lo mismo que compararKhipu de demo/pibot.js.
7. Si la salida está en disco (fuera de git): el esquema de datos-red.json, sin lazos, líneas ≥ 50 y el .js = el .json.
"""
import importlib.util
import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("red_parecidos", RAIZ / "herramientas" / "red_parecidos.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)
SALIDA = RAIZ / "demo" / "datos" / "datos-red.json"


def _aplanar(M):
    return [None if np.isnan(x) else float(x) for x in np.asarray(M, dtype=float).ravel()]


def test_la_similitud_del_par_es_simetrica():
    rng = np.random.default_rng(1)
    n = 12
    T = rng.uniform(0, 100, (n, n))
    T[rng.uniform(size=(n, n)) < 0.2] = np.nan
    T[4, :] = np.nan  # un khipu que no permite ninguna comparación como entrada
    np.fill_diagonal(T, np.nan)
    S = R.similitud_simetrica(_aplanar(T))
    assert np.allclose(S, S.T, equal_nan=True)
    assert np.all(np.isnan(np.diag(S)))
    for a in range(n):
        for b in range(n):
            if a == b:
                continue
            x, y = T[a, b], T[b, a]
            if np.isnan(x) and np.isnan(y):
                assert np.isnan(S[a, b])
            elif np.isnan(x) or np.isnan(y):
                assert S[a, b] == pytest.approx(y if np.isnan(x) else x)
            else:
                assert S[a, b] == pytest.approx((x + y) / 2)


def test_el_grafo_no_tiene_lazos_y_respeta_el_umbral():
    rng = np.random.default_rng(2)
    n = 40
    A = rng.uniform(20, 100, (n, n))
    S = (A + A.T) / 2
    np.fill_diagonal(S, 100.0)  # la diagonal alta a propósito: igual no puede dar lazos
    S[3, :] = S[:, 3] = 10.0    # un khipu que no llega a 50 con nadie: queda suelto
    S[7, 8] = S[8, 7] = np.nan  # un par sin similitud: nunca da línea
    G = R.grafo_vecinos(S)
    assert nx.number_of_selfloops(G) == 0
    assert all(d["s"] >= R.UMBRAL for _, _, d in G.edges(data=True))
    assert G.degree(3) == 0 and not G.has_edge(7, 8)
    assert G.number_of_edges() <= R.K_VECINOS * n
    for a in range(n):
        mejores = sorted((b for b in range(n) if b != a and not np.isnan(S[a, b])), key=lambda b: (-S[a, b], b))[:5]
        assert all(G.has_edge(a, b) for b in mejores if S[a, b] >= R.UMBRAL)
    fam = R.familias_de(G)
    assert all(3 not in f for f in fam)  # el suelto no tiene familia
    assert sorted(i for f in fam for i in f) == [i for i in range(n) if G.degree(i) > 0]
    P = R.posiciones(G)
    assert P.shape == (n, 2) and P.min() >= 0 and P.max() <= 1 + 1e-12


def _grafo_al_azar(n, p, rng):
    return np.array([(a, b) for a in range(n) for b in range(a + 1, n) if rng.uniform() < p]).reshape(-1, 2)


def test_con_etiquetas_al_azar_el_p_ronda_0_5():
    rng = np.random.default_rng(3)
    n, ps = 120, []
    for r in range(40):
        E = _grafo_al_azar(n, 0.05, rng)
        etiquetas = [f"e{x}" for x in rng.integers(0, 3, n)]
        ps.append(R.homofilia(E, etiquetas, barajadas=199, semilla=r)["p"])
    assert 0.38 <= np.mean(ps) <= 0.62
    assert np.mean(np.array(ps) <= 0.05) <= 0.15


def test_con_etiquetas_plantadas_el_p_es_chico():
    rng = np.random.default_rng(4)
    n, k = 120, 4
    bloque = np.repeat(np.arange(k), n // k)
    E = np.array([(a, b) for a in range(n) for b in range(a + 1, n)
                  if rng.uniform() < (0.15 if bloque[a] == bloque[b] else 0.01)])
    r = R.homofilia(E, [f"b{x}" for x in bloque], barajadas=999)
    assert r["p"] <= 0.002 and r["observada"] > 2 * r["azar_media"]


def test_por_el_camino_completo_las_familias_recuperan_lo_plantado():
    rng = np.random.default_rng(5)
    n, k = 100, 4
    bloque = np.repeat(np.arange(k), n // k)
    T = rng.uniform(30, 60, (n, n)) + np.where(bloque[:, None] == bloque[None, :], 30.0, 0.0)  # dirigida y ruidosa
    np.fill_diagonal(T, np.nan)
    S = R.similitud_simetrica(_aplanar(T))
    G = R.grafo_vecinos(S)
    fam = R.familias_de(G)
    etiquetas = [f"sitio{x}" for x in bloque]
    E = np.array(sorted((min(a, b), max(a, b)) for a, b in G.edges()))
    assert R.homofilia(E, etiquetas, barajadas=999)["p"] <= 0.002
    pu = R.pureza(fam, etiquetas, barajadas=999)
    assert pu["p"] <= 0.002 and pu["observada"] >= 0.9
    al_azar = list(rng.permutation(etiquetas))
    assert R.homofilia(E, al_azar, barajadas=999)["p"] > 0.01


def test_barajar_dentro_del_transcriptor_quita_la_trampa():
    rng = np.random.default_rng(6)
    n = 160
    transcriptor = np.repeat(["AS", "UR"], n // 2)
    # La red solo depende de quién transcribió...
    E = np.array([(a, b) for a in range(n) for b in range(a + 1, n)
                  if rng.uniform() < (0.10 if transcriptor[a] == transcriptor[b] else 0.01)])
    # ...y la región va con el transcriptor (80 %), pero dentro de cada transcriptor es al azar
    region = [("Ica" if rng.uniform() < 0.8 else "Lima") if t == "AS" else ("Lima" if rng.uniform() < 0.8 else "Ica")
              for t in transcriptor]
    simple = R.homofilia(E, region, barajadas=999)
    dentro = R.homofilia(E, region, barajadas=999, estratos=list(transcriptor))
    assert simple["p"] <= 0.01  # sin el control parece que la red junta por región
    assert dentro["p"] > 0.05   # barajando dentro de cada transcriptor, no


def test_las_etiquetas():
    assert R.region_de("Unknown") is None  # region() de vf01 diría «otra»: no es un lugar
    assert R.region_de(None) is None and R.region_de("") is None
    assert R.region_de("Pachacamac") == "Lima" and R.region_de("Hacienda Ullujalla y Callengo") == "Ica"
    assert R.region_de("South Peru") == "otra" and R.sitio_de("South Peru") is None  # zona amplia: región sí, sitio no
    assert R.sitio_de("Peru, Fundort: Pachacmac") == R.sitio_de("Pachacamac") == "pachacamac"
    assert R.sitio_de("Huacho?") == R.sitio_de("Costa Central, Huacho") == "huacho"
    assert R.sitio_de("Armatambo, Huaca San Pedro") == R.sitio_de("Huaca San Pedro, Armatambo")
    assert R.museo_de("Dallas Museum of Art") == R.museo_de("Dallas Museum of Art, Dallas, TX, USA")
    assert R.museo_de("Museo Temple Radicati") == R.museo_de("Biblioteca Museo Temple Radicati, Lima, Peru")
    assert R.museo_de("Private collection, Anna Maria Soldi") == R.museo_de("Ana Maria Soldi, Lima, Peru")
    assert R.museo_de("") is None and R.museo_de("Unknown") is None and R.museo_de(None) is None
    assert R.transcriptor_de("AS0000") == "AS" and R.transcriptor_de("ur0000") == "UR"
    assert R.transcriptor_de("") is None and R.transcriptor_de(None) is None


def test_q_de_bh():
    assert R.q_bh([0.01, 0.04, 0.03, 0.5]) == [0.04, 0.05333, 0.05333, 0.5]


NODO = r"""
const R = require(process.argv[1]), Y = require(process.argv[2]);
const hacer = () => [
  { id: 'a', valores: [10, 20, 30, 5, 5, 40, 40, 7, 8, 9], grupos: [0, 0, 0, 1, 1, 2, 2, 3, 3, 3], rango: null },
  { id: 'b', valores: [20, 40, 60, 10, 10, 80, 80, 14, 16, 18], grupos: [0, 0, 0, 1, 1, 2, 2, 3, 3, 3], rango: null },
  { id: 'c', valores: [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8], grupos: [0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 4], rango: null },
  { id: 'd', valores: [7, null, 9, null, 3], grupos: [0, 0, 0, 0, 0], rango: null }
];
const M = R.matrizDirigida(hacer()), N = M.N, directo = [];
for (let a = 0; a < N; a++) for (let b = 0; b < N; b++) {
  const ks = hacer();
  directo.push(a === b ? null : Y.compararKhipu(Y.perfilEntrada(ks[a]), ks[b]).total);
}
console.log(JSON.stringify({ N, total: M.total, prop: M.prop, grup: M.grup, directo,
  par: [R.similitudPar(1, 3), R.similitudPar(null, 3), R.similitudPar(null, null)],
  entrada: M.perfiles.map(R.puedeComparar) }));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="Node no está instalado")
def test_red_pares_js_da_lo_mismo_que_pibot():
    r = subprocess.run(["node", "-e", NODO, str(RAIZ / "demo" / "red_pares.js"), str(RAIZ / "demo" / "pibot.js")],
                       capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    N = d["N"]
    assert d["total"] == d["directo"]  # el mismo número que compararKhipu, con objetos nuevos en cada par
    assert all(d["total"][i * N + i] is None for i in range(N))
    assert all(d["total"][3 * N + b] is None for b in range(N))  # «d»: un grupo incompleto, sin comparaciones
    assert d["entrada"][3] == {"sumas": False, "prop": False, "grup": False, "K": 0}
    assert d["prop"][0 * N + 1] == pytest.approx(100) and d["grup"][0 * N + 1] == pytest.approx(100)  # b = a × 2
    assert d["par"] == [2, 3, None]
    S = R.similitud_simetrica(d["total"])
    assert np.allclose(S, S.T, equal_nan=True)
    assert S[3, 0] == pytest.approx(d["total"][0 * N + 3])  # solo existe el sentido a → d


VISTA = r"""
const V = require(process.argv[1]), Y = require(process.argv[2]);
const fams = Array.from({ length: 13 }, (_, i) => ({ id: i + 1, n: 100 - i }));
const pares = [];
for (let i = 1; i <= 8; i++) for (let j = i + 1; j <= 8; j++) for (let r = 0; r < (i * j) % 5; r++) pares.push([i, j]);
const c = V.colorear(fams, pares);
const hacer = () => Array.from({ length: 10 }, (_, i) => ({ id: 'k' + i, codigo: 'K' + i,
  valores: Array.from({ length: 8 + (i % 4) }, (_, j) => ((i * 7 + j * 13) % 9 + 1) * 10),
  grupos: Array.from({ length: 8 + (i % 4) }, (_, j) => Math.floor(j / 3)), rango: null }));
const ks = hacer(), loc = V.redLocal(ks[0], ks, Y, new Map());
// Lo que da «Khipus parecidos» de pibot.js (parecidosA): el khipu abierto como entrada, mismo orden y mismo desempate
const fr = hacer(), pk = Y.perfilEntrada(fr[0]);
const esperado = fr.filter(o => o.id !== fr[0].id).map(o => ({ k: o, s: Y.compararKhipu(pk, o).total }))
  .sort((a, b) => (b.s ?? -1) - (a.s ?? -1) || (a.k.p ?? 2) - (b.k.p ?? 2) || a.k.codigo.localeCompare(b.k.codigo))
  .slice(0, 8).map(x => [x.k.id, x.s]);
const promedio = loc.lineas.map(([i, j]) => { const a = fr.find(o => o.id === loc.vecinos[i].k.id), b = fr.find(o => o.id === loc.vecinos[j].k.id);
  return V.parecidoPar(Y.compararKhipu(Y.perfilEntrada(a), b).total, Y.compararKhipu(Y.perfilEntrada(b), a).total); });
console.log(JSON.stringify({ color: c.color, costo: c.costo, chocan: V.CHOCAN, pares, vecinos: loc.vecinos.map(v => [v.k.id, v.s]),
  lineas: loc.lineas, esperado, promedio, par: [V.parecidoPar(10, 30), V.parecidoPar(null, 30), V.parecidoPar(null, null)] }));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="Node no está instalado")
def test_la_vista_reparte_los_colores_y_calcula_la_red_local_igual_que_pibot():
    r = subprocess.run(["node", "-e", VISTA, str(RAIZ / "demo" / "pibot-red.js"), str(RAIZ / "demo" / "pibot.js")],
                       capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    # Las 8 familias más grandes, un tono distinto cada una; de la 9 en adelante, ninguno (gris)
    assert sorted(d["color"], key=int) == [str(i) for i in range(1, 9)]
    assert sorted(d["color"].values()) == list(range(8))
    choca = {(a, b) for a, b in d["chocan"]} | {(b, a) for a, b in d["chocan"]}
    costo = lambda col: sum(1 for f, g in d["pares"] if (col[f], col[g]) in choca)  # noqa: E731
    assert d["costo"] == costo({int(k): v for k, v in d["color"].items()})
    assert d["costo"] <= costo({i: i - 1 for i in range(1, 9)})  # nunca peor que el orden de la skill
    # La red local = los 8 primeros de «Khipus parecidos» (el khipu abierto como entrada), con el mismo número y orden
    v = d["vecinos"]
    assert len(v) == 8 and all(x[0] != "k0" for x in v)
    assert v == d["esperado"]
    # Las líneas entre vecinos: el promedio de los dos sentidos de su par, 75 o más
    assert all(i < j and s >= 75 for i, j, s in d["lineas"])
    assert [s for _, _, s in d["lineas"]] == pytest.approx(d["promedio"])
    assert d["par"] == [20, 30, None]


@pytest.mark.skipif(not SALIDA.exists(), reason="no está demo/datos/datos-red.json (fuera de git)")
def test_la_salida_tiene_el_esquema_pedido():
    d = json.loads(SALIDA.read_text(encoding="utf-8"))
    assert {"nodos", "aristas", "familias", "control", "meta"} <= set(d)
    campos = {"id", "x", "y", "familia", "region", "sitio", "museo", "n_cuerdas", "top5", "externo"}
    assert all(campos <= set(x) for x in d["nodos"])
    ids = [x["id"] for x in d["nodos"]]
    assert len(ids) == len(set(ids)) == d["meta"]["n"]
    assert sum(x["externo"] for x in d["nodos"]) == d["meta"]["n_externos"]
    assert all(0 <= x["x"] <= 1 and 0 <= x["y"] <= 1 for x in d["nodos"])
    assert sorted(x["top5"] for x in d["nodos"] if x["top5"] is not None) == [1, 2, 3, 4, 5]
    assert all(x["region"] in (None, "Lima", "Ica", "otra") for x in d["nodos"])
    assert all(e["a"] != e["b"] and e["s"] >= 50 for e in d["aristas"])
    assert len({frozenset((e["a"], e["b"])) for e in d["aristas"]}) == len(d["aristas"]) == d["meta"]["aristas"]
    grado = Counter()
    for e in d["aristas"]:
        grado[e["a"]] += 1
        grado[e["b"]] += 1
    assert all((x["familia"] is None) == (grado[x["id"]] == 0) for x in d["nodos"])
    assert sum(1 for x in d["nodos"] if grado[x["id"]] == 0) == d["meta"]["sueltos"]
    tam = Counter(x["familia"] for x in d["nodos"] if x["familia"] is not None)
    assert {f["id"]: f["n"] for f in d["familias"]} == dict(tam)
    c = d["control"]
    assert c["barajadas"] == 2000
    for k in ("region", "sitio", "museo", "transcriptor", "fuente"):
        assert 0 < c["homofilia"][k]["p"] <= 1 and 0 < c["homofilia"][k]["q_bh_9_pruebas"] <= 1
    js = SALIDA.with_suffix(".js").read_text(encoding="utf-8")
    assert json.loads(js.split("window.DATOS_RED = ", 1)[1].rstrip().rstrip(";")) == d
