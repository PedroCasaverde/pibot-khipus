"""Pruebas de VF-02 «formato local con largos libres» (quipu_lab/detectores/formato_libre.py). Solo quipus sintéticos."""
import math

import numpy as np
import pytest

from quipu_lab import datos, detectores, nulos, rutas
from quipu_lab.aleatorio import SplitMix64
from quipu_lab.detectores import ErrorParametros
from quipu_lab.detectores import formato as F
from quipu_lab.detectores import formato_libre as L


def quipu_sint(valores, tam_grupos=None, colores=None, unidad="X/KH0"):
    """Quipu sintético con grupos (tamaños en orden) y colores canónicos (−1 = sin color). Igual que en test_formato."""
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


def variante_libre(largos, escala=1.0, semilla=3):
    """Las 6 categorías con `largos` cuerdas cada una y totales R_k × escala, repartidos con pesos al azar."""
    rng = SplitMix64(semilla)
    cats = []
    for k, Lk in enumerate(largos):
        w = [0.25 + 0.75 * rng.uniforme() for _ in range(Lk)]
        tot = F.TOTALES_MODELO[k] * escala
        cats.append([float(max(1, round(tot * x / sum(w)))) for x in w])
    return cats


def con_variante(largos, escala=1.0, lectura="grupos", antes=(3, 5), despues=(3, 4), semilla=1):
    rng = SplitMix64(semilla)
    cats = variante_libre(largos, escala, semilla + 1)
    rel_a = [float(1 + rng.entero(90)) for _ in range(sum(antes))]
    rel_d = [float(1 + rng.entero(90)) for _ in range(sum(despues))]
    vals = rel_a + [v for c in cats for v in c] + rel_d
    if lectura == "grupos":
        return quipu_sint(vals, list(antes) + list(largos) + list(despues), None)
    cols = [2 + (i % 5) for i in range(sum(antes))]
    for k, Lk in enumerate(largos):
        cols += [0 if k % 2 == 0 else 1] * Lk
    cols += [2 + (i % 5) for i in range(sum(despues))]
    return quipu_sint(vals, None, cols)


@pytest.fixture(scope="module")
def det():
    return detectores.obtener("formato_libre")


# ---------------------------------------------------------------------------------------------------------
# Parámetros y registro
# ---------------------------------------------------------------------------------------------------------

def test_registrado_y_parametros(det):
    assert det.idea_id == "VF-02"
    assert det.parametros["tolerancia_largo"] == L.TOLERANCIA_LIBRE
    assert det.parametros["usar_motivo"] is False
    assert det.parametros["min_tramos_con_total"] == 4


def test_no_admite_filtro_de_largos_ni_motivos():
    with pytest.raises(ErrorParametros):
        detectores.obtener("formato_libre", {"tolerancia_largo": 1})
    with pytest.raises(ErrorParametros):
        detectores.obtener("formato_libre", {"usar_motivo": True})


def test_sensibilidad_seis_totales_se_puede_pedir():
    d = detectores.obtener("formato_libre", {"min_tramos_con_total": 6})
    assert d.parametros["min_tramos_con_total"] == 6


# ---------------------------------------------------------------------------------------------------------
# Puntaje
# ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("lectura", ["grupos", "colores"])
@pytest.mark.parametrize("escala", [0.5, 1.0, 3.0])
def test_largos_libres_proporcionales_dan_casi_cero(det, lectura, escala):
    q = con_variante([2, 5, 3, 1, 2, 6], escala, lectura)
    T = L.T_real(det, q)
    assert T > -0.05                                   # solo el redondeo separa de 0
    vf01 = detectores.obtener("formato_local")
    assert F.T_real(vf01, q) == F.SIN_SEGMENTO         # VF-01 no lo ve: los largos no son 4-2-1-4-1-3 (±1)


def test_invertido_tambien(det):
    q = con_variante([2, 5, 3, 1, 2, 6], 2.0, "grupos")
    # con el quipu dado vuelta (valores y grupos) el puntaje es el mismo
    tam = [3, 5, 2, 5, 3, 1, 2, 6, 3, 4][::-1]
    qi = quipu_sint(np.where(np.isnan(q.valor), None, q.valor)[::-1].tolist(), tam)
    assert L.T_real(det, qi) == pytest.approx(L.T_real(det, q))


def test_igual_a_la_ficha_exacta(det):
    q = con_variante(list(F.LARGOS_MODELO), 1.0, "grupos")
    assert L.T_real(det, q) > -0.05


def test_proporciones_al_reves_puntuan_mal(det):
    # los totales en otro orden no son el formato (el orden invertido sí lo es: se lee en los dos sentidos)
    c0 = variante_libre([2, 2, 2, 2, 2, 2], 1.0)
    cats = [c0[i] for i in (4, 2, 0, 5, 1, 3)]
    vals = [5.0] * 3 + [v for c in cats for v in c] + [5.0] * 3
    q = quipu_sint(vals, [3, 2, 2, 2, 2, 2, 2, 3])
    assert L.T_real(det, q) < -0.5


def test_vacio_deja_el_total_faltante_y_pide_cuatro(det):
    largos = [2, 2, 2, 2, 2, 2]
    cats = variante_libre(largos, 1.0)
    vals = [v for c in cats for v in c]
    # tres tramos con un vacío: quedan 3 totales < 4, no hay segmento
    for k in (0, 2, 4):
        vals[2 * k] = None
    q = quipu_sint(vals, largos)
    assert L.T_real(det, q) == F.SIN_SEGMENTO
    # dos tramos con vacío: quedan 4 totales y el segmento vale casi 0
    vals = [v for c in cats for v in c]
    vals[0] = None
    vals[4] = None
    q = quipu_sint(vals, largos)
    assert L.T_real(det, q) > -0.05


def test_colores_deben_alternar(det):
    q = con_variante([2, 5, 3, 1, 2, 6], 1.0, "colores")
    cc = np.asarray(q.color_canon).copy()
    # tres colores en la parte local: ya no hay dos colores alternados
    ini = 8
    cc[ini + 2 + 5: ini + 2 + 5 + 3] = 7
    q2 = quipu_sint(np.where(np.isnan(q.valor), None, q.valor).tolist(), None, cc)
    assert L.T_real(det, q2) < L.T_real(det, q) - 0.01 or L.T_real(det, q2) == F.SIN_SEGMENTO


# ---------------------------------------------------------------------------------------------------------
# Nulo (iii): la versión rápida es igual a la de referencia (nulos.BarajarOrdenDeGrupos + T_real)
# ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("lectura", ["grupos", "colores"])
def test_nulo_orden_igual_a_referencia(det, lectura):
    if lectura == "grupos":
        q = con_variante([2, 5, 3, 1, 2, 6], 1.5, "grupos", antes=(3, 1, 5), despues=(3, 2, 4))
    else:
        # colores y grupos a la vez: grupos de 4 cuerdas que cortan las rachas
        base = con_variante([2, 5, 3, 1, 2, 6], 1.5, "colores")
        n = base.n
        tam = [4] * (n // 4) + ([n % 4] if n % 4 else [])
        q = quipu_sint(np.where(np.isnan(base.valor), None, base.valor).tolist(), tam, np.asarray(base.color_canon))
    sem = nulos.semillas_barajadas(7, q.unidad_id, 0, 40)
    rapido = det.puntuar_barajadas(q, None, sem, L.NULO_ORDEN)
    gen = nulos.obtener(L.NULO_ORDEN)
    for b, s in enumerate(sem):
        qb = gen.generar(q, SplitMix64(int(s)))
        ref = [det.puntuar(qb, None, d).puntaje for d in ("directa", "invertida")]
        assert rapido[b, 0] == pytest.approx(ref[0], abs=1e-12)
        assert rapido[b, 1] == pytest.approx(ref[1], abs=1e-12)


def test_nulo_orden_con_un_grupo_cae_a_n101(det):
    q = con_variante([2, 5, 3, 1, 2, 6], 1.0, "colores")      # un solo grupo
    assert len(F.cortes_grupos(q)) == 2
    sem = nulos.semillas_barajadas(11, q.unidad_id, 0, 20)
    a = det.puntuar_barajadas(q, None, sem, L.NULO_ORDEN)
    gen = nulos.obtener(L.NULO_ORDEN)
    for b, s in enumerate(sem):
        qb = gen.generar(q, SplitMix64(int(s)))
        ref = [det.puntuar(qb, None, d).puntaje for d in ("directa", "invertida")]
        assert a[b, 0] == pytest.approx(ref[0], abs=1e-12)
        assert a[b, 1] == pytest.approx(ref[1], abs=1e-12)


def test_rechaza_nulo_desconocido(det):
    q = con_variante([2, 5, 3, 1, 2, 6], 1.0, "grupos")
    with pytest.raises(ErrorParametros):
        det.puntuar_barajadas(q, None, np.array([1], dtype=np.uint64), "generador_contable")


# ---------------------------------------------------------------------------------------------------------
# p: la variante escondida le gana a los tres nulos; el azar no
# ---------------------------------------------------------------------------------------------------------

def test_p_bajo_para_variante_y_alto_para_azar(det):
    antes, despues = (3, 4, 2, 5, 3), (4, 3, 2, 5)
    q = con_variante([2, 5, 3, 1, 2, 6], 2.0, "grupos", antes=antes, despues=despues)
    ps = [L.p_besag_clifford(det, q, nulo, 5, B_max=2000)[0] for nulo in L.NULOS_VF02]
    assert max(ps) < 0.05
    rng = SplitMix64(99)
    vals = [float(1 + rng.entero(300)) for _ in range(q.n)]
    qa = quipu_sint(vals, list(antes) + [2, 5, 3, 1, 2, 6] + list(despues))
    pa = [L.p_besag_clifford(det, qa, nulo, 5, B_max=2000)[0] for nulo in L.NULOS_VF02]
    assert max(pa) > 0.05


def test_semillas_de_besag_clifford_como_vf01(det):
    q = con_variante([2, 5, 3, 1, 2, 6], 1.0, "grupos", antes=(3, 4, 2), despues=(4, 3))
    p1, b1, _, _ = L.p_besag_clifford(det, q, L.NULO_ORDEN, 5, B_max=300)
    p2, b2, _, _ = L.p_besag_clifford(det, q, L.NULO_ORDEN, 5, B_max=300)
    assert (p1, b1) == (p2, b2)
    sem = np.array([rutas.semilla_barajada(5, f"{L.NULO_ORDEN}|{q.unidad_id}", b) for b in range(b1)], dtype=np.uint64)
    m = det.puntuar_barajadas(q, None, sem, L.NULO_ORDEN)
    T = L.T_real(det, q)
    ge = int(np.sum(np.nanmax(m, axis=1) >= T - 1e-12))
    assert ge == min(10, ge) and (p1 == pytest.approx(10 / b1) if ge == 10 else p1 == pytest.approx((ge + 1) / 301))
