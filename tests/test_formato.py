"""Pruebas de VF-01 «variantes del formato local» (quipu_lab/detectores/formato.py). Solo quipus sintéticos y la ficha."""
import csv
import math

import numpy as np
import pytest

from quipu_lab import datos, detectores, nulos, plantillas, rutas
from quipu_lab.aleatorio import SplitMix64
from quipu_lab.detectores import formato as F

LOCAL = [v for c in F.CUERDAS_MODELO for v in c]            # cuerdas 7 a 21 de la ficha


def quipu_formato(valores, tam_grupos=None, colores=None, unidad="X/KH0"):
    """Quipu sintético con grupos (tamaños en orden) y colores canónicos (−1 = sin color)."""
    v = np.array([np.nan if x is None else float(x) for x in valores], dtype=np.float64)
    n = len(v)
    vacio = np.isnan(v)
    fg = np.zeros(n + 1, dtype=bool)
    fg[0] = fg[n] = True
    tam_grupos = tam_grupos or [n]
    assert sum(tam_grupos) == n
    for c in np.cumsum(tam_grupos)[:-1]:
        fg[c] = True
    cc = np.zeros(n, dtype=np.int32) if colores is None else np.asarray(colores, dtype=np.int32)
    fc = np.zeros(n + 1, dtype=bool)
    fc[0] = fc[n] = True
    fc[1:n] = (cc[1:] != cc[:-1]) & (cc[1:] >= 0) & (cc[:-1] >= 0)
    ordinal = np.concatenate([[0], np.cumsum(fg[1:n])])[:n].astype(np.int32)
    qu, kh = unidad.split("/")
    return datos.Quipu(unidad, qu, kh, v, np.where(vacio, 0.0, v), np.where(vacio, 1000.0, v), fc, fg, cc, ordinal,
                       np.zeros(n), np.full(n, np.nan), np.arange(1, n + 1, dtype=np.int32), True)


def relleno(rng, k):
    return [float(1 + rng.entero(90)) for _ in range(k)]


def con_formato(escala=1.0, lectura="grupos", antes=8, despues=7, semilla=1):
    """Quipu con relleno al azar, la parte local × escala y más relleno. Grupos de relleno de 3 y 5 cuerdas."""
    rng = SplitMix64(semilla)
    loc = [max(1.0, round(x * escala)) for x in LOCAL]
    vals = relleno(rng, antes) + loc + relleno(rng, despues)
    n = len(vals)
    if lectura == "grupos":
        tam = [3, 5] + list(F.LARGOS_MODELO) + [3, 4]
        assert sum(tam) == n
        return quipu_formato(vals, tam, None)
    # colores: un color por cuerda en el relleno (2, 3, 4, …) y A/B alternados en la parte local
    cols = [2 + (i % 5) for i in range(antes)]
    for k, L in enumerate(F.LARGOS_MODELO):
        cols += [0 if k % 2 == 0 else 1] * L
    cols += [2 + (i % 5) for i in range(despues)]
    return quipu_formato(vals, None, cols)


# ---------------------------------------------------------------------------------------------------------
# El formato sale de la ficha
# ---------------------------------------------------------------------------------------------------------

def test_formato_igual_a_la_ficha():
    pl = plantillas.obtener("ficha_QU10001")
    principales = [c for c in pl.cuerdas if "." not in c.numero]
    assert [c.valor for c in principales[6:21]] == LOCAL
    assert F.LARGOS_MODELO == (4, 2, 1, 4, 1, 3)
    assert F.TOTALES_MODELO == (360, 440, 240, 180, 40, 120)
    # en la ficha, las 6 categorías son 6 rachas de dos colores alternados (AB y W)
    colores = [c.color_ascher for c in principales[6:21]]
    rachas = [colores[0]]
    largos = [1]
    for c in colores[1:]:
        if c == rachas[-1]:
            largos[-1] += 1
        else:
            rachas.append(c)
            largos.append(1)
    assert tuple(largos) == F.LARGOS_MODELO and rachas == ["AB", "W"] * 3


@pytest.mark.skipif(not (rutas.RAIZ / "recursos" / "huanuco-QU10001.csv").exists(), reason="la ficha CSV no va a git")
def test_formato_igual_al_csv():
    with open(rutas.RAIZ / "recursos" / "huanuco-QU10001.csv", encoding="utf-8") as f:
        filas = {r["cuerda"]: int(r["valor"]) for r in csv.DictReader(f)}
    assert [filas[str(i)] for i in range(7, 22)] == LOCAL


def test_registrado():
    assert detectores.REGISTRO_DETECTORES["formato_local"].idea_id == "VF-01"
    with pytest.raises(detectores.ErrorParametros):
        detectores.obtener("formato_local", {"lecturas": ["otra"]})


# ---------------------------------------------------------------------------------------------------------
# Puntaje
# ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("escala", [1.0, 0.25, 0.5, 2.0, 3.7])
@pytest.mark.parametrize("lectura", ["grupos", "colores"])
def test_copia_a_cualquier_escala_da_cero(escala, lectura):
    det = detectores.obtener("formato_local")
    q = con_formato(escala, lectura)
    r = det.puntuar(q, None, "directa")
    assert r.puntaje == pytest.approx(0.0, abs=0.02)          # el redondeo a enteros deja un error chico
    assert r.detalle["lectura"] == lectura
    assert [e["desde"] for e in r.evidencia][0] == 8 and r.evidencia[-1]["hasta"] == 22
    assert r.detalle["escala_estimada"] == pytest.approx(escala, rel=0.05)


def test_lectura_invertida():
    det = detectores.obtener("formato_local")
    q = con_formato(2.0, "grupos")
    qr = quipu_formato(q.valor[::-1], [4, 3] + list(F.LARGOS_MODELO[::-1]) + [5, 3])
    r = det.puntuar(qr, None, "invertida")
    assert r.puntaje == pytest.approx(0.0, abs=1e-9)
    # la evidencia vuelve al orden original: la parte local está en las cuerdas 7 a 21 de qr leído al derecho
    assert min(e["desde"] for e in r.evidencia) == 7 and max(e["hasta"] for e in r.evidencia) == 21
    assert det.puntuar(qr, None, "directa").puntaje < -0.5


def test_vacio_no_es_cero():
    """Una cuerda sin valor deja su tramo sin total (falta), no lo pone en 0: la copia sigue en 0 si quedan 4 totales."""
    det = detectores.obtener("formato_local")
    q = con_formato(1.0, "grupos")
    v = q.valor.copy()
    v[8 + 4] = np.nan          # una cuerda de los tejedores
    r = det.puntuar(q.con_valores(v), None, "directa")
    assert r.puntaje == pytest.approx(0.0, abs=1e-9)
    assert r.evidencia[1]["suma"] is None and r.detalle["vacios"] == 1
    assert r.detalle["D_prop"] == pytest.approx(0.0, abs=1e-9)
    # con 4 totales todavía se evalúa; con 3, no
    v[8] = np.nan                       # extractores sin total: quedan 4
    r4 = det.puntuar(q.con_valores(v), None, "directa")
    assert r4.puntaje > F.SIN_SEGMENTO and sum(e["suma"] is not None for e in r4.evidencia) == 4
    v[8 + 6] = np.nan                   # pastores sin total: quedan 3
    assert det.puntuar(q.con_valores(v), None, "directa").puntaje == F.SIN_SEGMENTO


def test_tolerancia_de_largo():
    det = detectores.obtener("formato_local")
    vals = [50.0] * 3 + [120, 60, 120, 60, 60, 400, 40, 240, 40, 40, 40, 60, 40, 40, 40, 40] + [50.0] * 3
    tam = [3, 5, 2, 1, 4, 1, 3, 3]     # extractores con 5 cuerdas: pasa con tolerancia 1
    q = quipu_formato(vals, tam)
    assert det.puntuar(q, None, "directa").puntaje > F.SIN_SEGMENTO
    det0 = detectores.obtener("formato_local", {"tolerancia_largo": 0})
    assert det0.puntuar(q, None, "directa").puntaje == F.SIN_SEGMENTO


def test_colores_deben_alternar():
    det = detectores.obtener("formato_local", {"lecturas": ["colores"]})
    q = con_formato(1.0, "colores")
    assert det.puntuar(q, None, "directa").puntaje == pytest.approx(0.0, abs=1e-9)
    # tres colores en vez de dos alternados: no pasa
    cols = np.array(q.color_canon)
    cols[8 + 6] = 7                    # el pastor con un tercer color
    q3 = quipu_formato(q.valor, None, cols)
    assert det.puntuar(q3, None, "directa").puntaje < -0.5


def test_proporciones_sin_escala_y_motivo():
    """D_prop mide solo las proporciones; D_motivo, el perfil dentro de los tramos con el largo exacto."""
    det = detectores.obtener("formato_local", {"lecturas": ["grupos"]})
    # mismos totales por categoría, otras cuerdas: D_prop = 0 y D_motivo > 0
    loc = [90, 90, 90, 90, 220, 220, 240, 45, 45, 45, 45, 40, 40, 40, 40]
    q = quipu_formato([50.0] * 3 + loc + [50.0] * 3, [3] + list(F.LARGOS_MODELO) + [3])
    r = det.puntuar(q, None, "directa")
    assert r.detalle["D_prop"] == pytest.approx(0.0, abs=1e-9)
    esperado = math.sqrt((4 * (math.log(2) / 2) ** 2 + 2 * (math.log(10) / 2) ** 2
                          + (3 * (math.log(1.5) / 4) ** 2 + (3 * math.log(1.5) / 4) ** 2)) / (3 + 1 + 3 + 2))
    assert r.detalle["D_motivo"] == pytest.approx(esperado, rel=1e-9)


def test_sin_segmento_y_no_evaluable():
    det = detectores.obtener("formato_local")
    q = quipu_formato([10.0] * 12, [6, 6])
    assert not det.evaluable(q)
    assert det.puntuar(q, None, "directa").puntaje is None
    q2 = quipu_formato([10.0] * 14, [2] * 7)
    assert det.puntuar(q2, None, "directa").puntaje == F.SIN_SEGMENTO


# ---------------------------------------------------------------------------------------------------------
# Nulos: la versión rápida es igual a la de referencia
# ---------------------------------------------------------------------------------------------------------

def _ref_T(det, q):
    return [det.puntuar(q, None, d).puntaje for d in ("directa", "invertida")]


def test_nulo_valores_igual_a_referencia():
    det = detectores.obtener("formato_local")
    q = con_formato(0.5, "colores", semilla=3)
    v = q.valor.copy()
    v[[2, 15, 20]] = np.nan
    q = q.con_valores(v)
    sem = nulos.semillas_barajadas(7, "x", 0, 25)
    rapido = det.puntuar_barajadas(q, None, sem)
    nu = nulos.obtener(nulos.NULO_BASE)
    for b, s in enumerate(sem):
        assert np.allclose(rapido[b], _ref_T(det, nu.generar(q, SplitMix64(int(s)))))


def _ref_largos(q, sg, sc):
    """Referencia en Python del nulo (ii): baraja los tamaños de grupo y los largos de las rachas (colores en su orden)."""
    cg = F.cortes_grupos(q)
    cc, colc = F.cortes_colores(q)
    lg = SplitMix64(int(sg)).barajar([int(x) for x in np.diff(cg)])
    lc = SplitMix64(int(sc)).barajar([int(x) for x in np.diff(cc)])
    n = q.n
    fg = np.zeros(n + 1, dtype=bool)
    fg[0] = fg[n] = True
    for c in np.cumsum(lg)[:-1]:
        fg[c] = True
    cols = np.concatenate([[colc[t]] * lc[t] for t in range(len(lc))])
    # colores con el mismo número para dos rachas vecinas no se dan (las rachas alternan por construcción)
    return quipu_formato(q.valor, list(lg), cols)


def test_nulo_largos_igual_a_referencia():
    det = detectores.obtener("formato_local")
    rng = SplitMix64(11)
    vals = [float(1 + rng.entero(300)) for _ in range(30)]
    vals[5] = np.nan
    tam = [3, 4, 2, 1, 4, 1, 3, 5, 2, 5]
    cols = [0, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 2, 2, 3, 4, 4, 4, 2, 3, 3, 5, 5, 5, 5, 2, 3]
    q = quipu_formato(vals, tam, cols)
    sem = nulos.semillas_barajadas(5, "g", 0, 20)
    semc = nulos.semillas_barajadas(5, "c", 0, 20)
    rapido = det.puntuar_barajadas(q, None, sem, "barajar_largos_de_tramo", semc)
    for b in range(20):
        assert np.allclose(rapido[b], _ref_T(det, _ref_largos(q, sem[b], semc[b])))


def test_nulos_rompen_el_formato():
    det = detectores.obtener("formato_local")
    q = con_formato(0.5, "grupos", semilla=5)
    sem = nulos.semillas_barajadas(1, "u", 0, 200)
    for nu in F.NULOS_VF:
        m = det.puntuar_barajadas(q, None, sem, nu)
        assert np.nanmax(m, axis=1).mean() < -0.3


def test_besag_clifford():
    det = detectores.obtener("formato_local")
    q = con_formato(0.5, "grupos", semilla=5)
    p, b, ge, t = F.p_besag_clifford(det, q, nulos.NULO_BASE, 1, h=10, B_max=300)
    assert t == pytest.approx(0.0, abs=0.02) and p == pytest.approx(1 / 301) and b == 300
    # un quipu sin formato: para pronto
    q2 = quipu_formato([float(10 + i) for i in range(30)], [3] * 10)
    p2, b2, ge2, t2 = F.p_besag_clifford(det, q2, nulos.NULO_BASE, 1, h=10, B_max=300)
    assert p2 == 1.0 and b2 == 10


def test_nulo_valores_con_grupos_igual_a_referencia():
    det = detectores.obtener("formato_local")
    q = con_formato(2.0, "grupos", semilla=9)
    v = q.valor.copy()
    v[[0, 12, 25]] = np.nan
    q = q.con_valores(v)
    sem = nulos.semillas_barajadas(3, "y", 0, 25)
    rapido = det.puntuar_barajadas(q, None, sem)
    nu = nulos.obtener(nulos.NULO_BASE)
    for b, s in enumerate(sem):
        assert np.allclose(rapido[b], _ref_T(det, nu.generar(q, SplitMix64(int(s)))))


def test_mejor_de_varias_ventanas():
    """Con dos ventanas que pasan la estructura, gana la de proporciones del modelo."""
    det = detectores.obtener("formato_local", {"lecturas": ["grupos"]})
    mala = [10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10]
    buena = [round(x * 0.5) for x in LOCAL]
    q = quipu_formato(mala + buena, list(F.LARGOS_MODELO) * 2)
    r = det.puntuar(q, None, "directa")
    assert r.puntaje == pytest.approx(0.0, abs=1e-9) and r.evidencia[0]["desde"] == 15


def test_sin_motivo():
    """`usar_motivo: false` (sensibilidad declarada): el puntaje es solo −D_prop."""
    det = detectores.obtener("formato_local", {"lecturas": ["grupos"], "usar_motivo": False})
    loc = [90, 90, 90, 90, 220, 220, 240, 45, 45, 45, 45, 40, 40, 40, 40]
    q = quipu_formato([50.0] * 3 + loc + [50.0] * 3, [3] + list(F.LARGOS_MODELO) + [3])
    assert det.puntuar(q, None, "directa").puntaje == pytest.approx(0.0, abs=1e-9)
    sem = nulos.semillas_barajadas(2, "z", 0, 10)
    rapido = det.puntuar_barajadas(q, None, sem)
    nu = nulos.obtener(nulos.NULO_BASE)
    for b, s in enumerate(sem):
        assert np.allclose(rapido[b], _ref_T(det, nu.generar(q, SplitMix64(int(s)))))


# ---------------------------------------------------------------------------------------------------------
# El script de validación (herramientas/vf01.py)
# ---------------------------------------------------------------------------------------------------------

def _vf01():
    import sys
    sys.path.insert(0, str(rutas.RAIZ / "herramientas"))
    import vf01
    return vf01


def test_region_por_palabras_enteras():
    vf = _vf01()
    assert vf.region("Playa Miller #6, Arica, Chile") == "otra"
    assert vf.region("Ica/Pisco") == "Ica" and vf.region("Between Ica and Pisco") == "Ica"
    assert vf.region("Incahuasi") == "Lima" and vf.region("Huaquerones") == "Lima" and vf.region("Pachacamac") == "Lima"
    assert vf.region("Leymebamba") == "otra" and vf.region(None) == "sin dato" and vf.region(float("nan")) == "sin dato"


def test_grupos_de_la_variante():
    vf = _vf01()
    assert len(vf.GRUPOS_6) == 26
    tam = np.diff(np.flatnonzero(np.diff([0] + vf.GRUPOS_6 + [99]) != 0))
    assert list(tam) == [6, 4, 2, 1, 4, 1, 3, 3, 1, 1]


def test_puestos_igual_que_revision_estadistica():
    vf = _vf01()
    import revision_estadistica as rv
    rng = np.random.default_rng(0)
    fondo = {f"Q{i}": float(x) for i, x in enumerate(rng.normal(size=50))}
    fondo["Q3"] = np.nan
    s = rng.normal(size=20)
    s[4] = np.nan
    anf = np.array([f"Q{i}" for i in rng.integers(0, 50, size=20)])
    assert np.array_equal(vf.puestos(s, anf, fondo), rv.puestos_contra(s, anf, fondo))
