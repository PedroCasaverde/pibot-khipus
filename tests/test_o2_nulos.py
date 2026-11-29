"""Pruebas de la O2: los nulos por grupo (N1-30), el generador contable (N4-06), N1-27 y los filtros NV-02 y N1-08.

Cada nulo tiene una versión de referencia (`generar`, Python puro) y una rápida (numba, dentro de las barajadas): se comprueba
que dan **exactamente** lo mismo, que cada nulo conserva lo que dice conservar y que los filtros no cambian con el barajado.
"""
import numpy as np
import pytest

from conftest import VALORES_FICHA, necesita_datos, quipu_de
from quipu_lab import detectores, nulos, plantillas
from quipu_lab.aleatorio import SplitMix64
from test_nucleo import quipu_al_azar

NUEVOS = ["barajar_dentro_de_grupo", "barajar_orden_de_grupos", "generador_contable"]


def reserva_de_prueba():
    """Una reserva que cubre las 12 clases (valores redondos y no redondos de cada banda)."""
    vals = [0, 3, 4, 7, 10, 20, 30, 12, 25, 36, 40, 60, 90, 45, 71, 99, 100, 150, 200, 120, 155, 299, 300, 400, 500, 340, 555, 999,
            1000, 1200, 5000, 1001, 2345, 7777]
    return nulos.reserva_de_valores(np.array(vals, dtype=float))


def con_reserva_de_prueba():
    """Pone el generador contable a usar la reserva de prueba (no necesita datos)."""
    nulos.REGISTRO_NULOS["generador_contable"] = nulos.GeneradorContable(reserva_de_prueba())


@pytest.fixture(autouse=True)
def _reserva():
    anterior = nulos.REGISTRO_NULOS["generador_contable"]
    con_reserva_de_prueba()
    yield
    nulos.REGISTRO_NULOS["generador_contable"] = anterior


def quipu_con_grupos(rng, n_max=30, p_vacio=0.3):
    v = quipu_al_azar(rng, n_max, p_vacio)
    n = len(v)
    cortes = [k for k in range(1, n) if rng.random() < 0.25]
    return quipu_de([None if x != x else float(x) for x in v], borde_grupo=cortes)


# ---------------------------------------------------------------------------------------------------------
# Rápida = referencia
# ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("nombre", NUEVOS)
def test_cadena_rapida_igual_a_la_referencia_de_cada_nulo(nombre):
    rng = np.random.default_rng(101)
    f = plantillas.ficha_QU10001()
    nulo = nulos.obtener(nombre)
    for det_nombre in ("cadena_ordenada", "cadena_con_huecos"):
        det = detectores.obtener(det_nombre, {})
        for caso in range(60):
            q = quipu_con_grupos(rng)
            sem = np.array([int(rng.integers(0, 2 ** 62)) for _ in range(3)], dtype=np.uint64)
            rapido = det.puntuar_barajadas(q, f, sem, nombre)
            lento = np.empty_like(rapido)
            for b, s in enumerate(sem):
                qb = nulo.generar(q, SplitMix64(int(s)))
                for c, d in enumerate(("directa", "invertida")):
                    r = det.puntuar(qb, f, d)
                    lento[b, c] = np.nan if r.puntaje is None else r.puntaje
            assert np.allclose(rapido, lento, equal_nan=True), (nombre, det_nombre, caso)


def test_el_nulo_base_pasa_por_el_mismo_camino_de_siempre():
    """Pedir el nulo base con su nombre da lo mismo que no pedir ninguno (no se toca la huella de lo ya calibrado)."""
    f = plantillas.ficha_QU10001()
    det = detectores.obtener("cadena_ordenada", {})
    q = quipu_de(VALORES_FICHA)
    sem = np.array([5, 6, 7], dtype=np.uint64)
    assert np.array_equal(det.puntuar_barajadas(q, f, sem), det.puntuar_barajadas(q, f, sem, nulos.NULO_BASE))


def test_n1_27_da_las_mismas_barajadas_que_n1_01():
    rng = np.random.default_rng(3)
    for caso in range(50):
        q = quipu_con_grupos(rng)
        a = nulos.obtener("barajar_valores_vacios_fijos").generar(q, SplitMix64(caso))
        b = nulos.obtener("barajar_valores_colores_fijos").generar(q, SplitMix64(caso))
        assert np.array_equal(a.valor, b.valor, equal_nan=True)


# ---------------------------------------------------------------------------------------------------------
# Lo que conserva cada nulo
# ---------------------------------------------------------------------------------------------------------

def _tramos(q):
    return list(zip(*nulos.segmentos_de_grupo(q)))


def test_dentro_de_grupo_conserva_los_valores_de_cada_grupo_y_los_vacios():
    rng = np.random.default_rng(4)
    nulo = nulos.obtener("barajar_dentro_de_grupo")
    for caso in range(200):
        q = quipu_con_grupos(rng)
        b = nulo.generar(q, SplitMix64(caso))
        assert np.array_equal(np.isnan(b.valor), np.isnan(q.valor))
        assert np.array_equal(b.vmin[np.isnan(b.valor)], q.vmin[np.isnan(q.valor)])
        assert np.array_equal(b.frontera_grupo, q.frontera_grupo) and np.array_equal(b.frontera_color, q.frontera_color)
        for a, z in _tramos(q):
            assert sorted(b.valor[a:z][~np.isnan(b.valor[a:z])]) == sorted(q.valor[a:z][~np.isnan(q.valor[a:z])])
            # el total de cada grupo no cambia
            assert np.nansum(b.valor[a:z]) == np.nansum(q.valor[a:z])


def test_dentro_de_grupo_con_un_solo_grupo_es_n1_01():
    rng = np.random.default_rng(5)
    for caso in range(40):
        v = quipu_al_azar(rng)
        q = quipu_de([None if x != x else float(x) for x in v], borde_grupo=[])      # sin cortes: un solo grupo
        a = nulos.obtener("barajar_valores_vacios_fijos").generar(q, SplitMix64(caso))
        b = nulos.obtener("barajar_dentro_de_grupo").generar(q, SplitMix64(caso))
        assert np.array_equal(a.valor, b.valor, equal_nan=True)


def test_orden_de_grupos_conserva_lo_que_dice_conservar():
    rng = np.random.default_rng(6)
    nulo = nulos.obtener("barajar_orden_de_grupos")
    movio = 0
    for caso in range(200):
        q = quipu_con_grupos(rng)
        b = nulo.generar(q, SplitMix64(caso))
        assert b.n == q.n
        assert sorted(b.valor[~np.isnan(b.valor)]) == sorted(q.valor[~np.isnan(q.valor)])
        if len(_tramos(q)) < 2:                # un solo grupo: cae a N1-01 (otra prueba)
            continue
        # los grupos de salida son los de entrada, completos y en su orden interno, solo que en otro lugar
        entrada = sorted(tuple(np.nan_to_num(q.valor[a:z], nan=-1)) + tuple(q.vmax[a:z]) for a, z in _tramos(q))
        salida = sorted(tuple(np.nan_to_num(b.valor[a:z], nan=-1)) + tuple(b.vmax[a:z]) for a, z in _tramos(b))
        assert entrada == salida
        assert sorted(z - a for a, z in _tramos(q)) == sorted(z - a for a, z in _tramos(b))
        # los vacíos conservan su rango
        assert sorted(zip(q.vmin[np.isnan(q.valor)], q.vmax[np.isnan(q.valor)])) == sorted(zip(b.vmin[np.isnan(b.valor)], b.vmax[np.isnan(b.valor)]))
        movio += not np.array_equal(b.valor, q.valor, equal_nan=True)
    assert movio > 60                      # de verdad cambia el orden


def test_orden_de_grupos_con_un_solo_grupo_cae_a_n1_01():
    rng = np.random.default_rng(7)
    for caso in range(40):
        v = quipu_al_azar(rng)
        q = quipu_de([None if x != x else float(x) for x in v], borde_grupo=[])
        a = nulos.obtener("barajar_valores_vacios_fijos").generar(q, SplitMix64(caso))
        b = nulos.obtener("barajar_orden_de_grupos").generar(q, SplitMix64(caso))
        assert np.array_equal(a.valor, b.valor, equal_nan=True)


def test_orden_de_grupos_con_bordes_exigidos_no_se_acepta_en_silencio():
    q = quipu_con_grupos(np.random.default_rng(1))
    det = detectores.obtener("cadena_ordenada", {"exigir_borde_grupo": True})
    with pytest.raises(NotImplementedError):
        det.puntuar_barajadas(q, plantillas.ficha_QU10001(), np.array([1], dtype=np.uint64), "barajar_orden_de_grupos")


def test_generador_contable_conserva_largo_vacios_grupos_y_clases():
    rng = np.random.default_rng(8)
    nulo = nulos.obtener("generador_contable")
    cambio = 0
    for caso in range(200):
        q = quipu_con_grupos(rng)
        b = nulo.generar(q, SplitMix64(caso))
        assert b.n == q.n and np.array_equal(np.isnan(b.valor), np.isnan(q.valor))
        assert np.array_equal(b.vmin[np.isnan(b.valor)], q.vmin[np.isnan(q.valor)])
        assert np.array_equal(b.frontera_grupo, q.frontera_grupo) and np.array_equal(b.frontera_color, q.frontera_color)
        # cada posición conserva su clase (redonda o no, y su banda de tamaño)
        assert np.array_equal(nulos.clase_de_valores(b.valor), nulos.clase_de_valores(q.valor))
        cambio += not np.array_equal(b.valor, q.valor, equal_nan=True)
    assert cambio > 150                     # y los valores sí cambian


@necesita_datos
def test_el_generador_contable_con_la_reserva_del_corpus_destruye_la_ficha():
    nulos.REGISTRO_NULOS["generador_contable"] = nulos.GeneradorContable()      # reserva real, no la de prueba
    f = plantillas.ficha_QU10001()
    det = detectores.obtener("cadena_ordenada", {})
    q = quipu_de(VALORES_FICHA)
    assert det.puntuar(q, f).puntaje == 0.0
    m = det.puntuar_barajadas(q, f, nulos.semillas_barajadas(1, "x", 0, 100), "generador_contable")
    # una cadena de tres bloques suelta (800 · 700 · 500) sale por azar en una parte de las barajadas (en N1-01, el 15 %); la ficha
    # entera en orden, con sus seis bloques, no: aquí se mira la parte fácil
    assert np.mean(m.max(axis=1) > -1e-9) < 0.5 and m.mean() < -0.02


def test_una_clase_vacia_de_la_reserva_usa_la_mas_cercana_igual_en_las_dos_versiones():
    pool, off = nulos.reserva_de_valores(np.array([10.0, 20.0, 400.0, 500.0, 15.0]))     # faltan casi todas las clases
    nulo = nulos.GeneradorContable((pool, off))
    f = plantillas.ficha_QU10001()
    det = detectores.obtener("cadena_ordenada", {})
    q = quipu_de([0, 3, 70, 400, None, 1500, 12, 800])
    sem = np.array([1, 2, 3], dtype=np.uint64)
    nulos.REGISTRO_NULOS["generador_contable"] = nulo
    rapido = det.puntuar_barajadas(q, f, sem, "generador_contable")
    for b, s in enumerate(sem):
        qb = nulo.generar(q, SplitMix64(int(s)))
        assert rapido[b, 0] == pytest.approx(det.puntuar(qb, f, "directa").puntaje, abs=1e-12)


def test_clase_de_valores():
    c = nulos.clase_de_valores(np.array([0, 5, 10, 39, 40, 99, 100, 299, 300, 999, 1000, 12345, np.nan]))
    assert list(c) == [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 1]       # el vacío (nan) se trata como 0, solo para no fallar
    assert nulos.clase_de_valores(np.array([10.0]))[0] == 3     # banda 1 (10–39), redondo
    assert nulos.clase_de_valores(np.array([11.0]))[0] == 2     # banda 1, no redondo
    assert nulos.clase_de_valores(np.array([1000.0]))[0] == 11  # banda 5, redondo
    assert nulos.clase_de_valores(np.array([0.0]))[0] == 1      # el cero es redondo de la banda 0


def test_reserva_de_valores_ordena_por_clase():
    pool, off = reserva_de_prueba()
    assert off[0] == 0 and off[-1] == len(pool) and (np.diff(off) > 0).all()
    for c in range(nulos.N_CLASES):
        assert (nulos.clase_de_valores(pool[off[c]:off[c + 1]]) == c).all()


# ---------------------------------------------------------------------------------------------------------
# Filtros (NV-02 y N1-08)
# ---------------------------------------------------------------------------------------------------------


@necesita_datos
def test_los_nulos_nuevos_corren_sobre_fichas_reales_y_conservan_el_multiconjunto(corpus):
    elegibles = [q for q in corpus if q.elegible][:25]
    for nombre in ("barajar_dentro_de_grupo", "barajar_orden_de_grupos"):
        nulo = nulos.obtener(nombre)
        for k, q in enumerate(elegibles):
            b = nulo.generar(q, SplitMix64(k))
            assert sorted(b.valor[~np.isnan(b.valor)]) == sorted(q.valor[~np.isnan(q.valor)])
            assert np.array_equal(np.isnan(b.valor).sum(), np.isnan(q.valor).sum())


def test_una_cuerda_sin_grupo_forma_su_propio_grupo():
    """N1-30: «las cuerdas sin grupo forman un grupo cada una». Antes quedaban pegadas a los dos grupos vecinos."""
    q = quipu_de([10, 20, 30, 40, 50], borde_grupo=[])
    q.grupo_ordinal[:] = [0, 0, -1, 1, 1]
    ini, fin = nulos.segmentos_de_grupo(q)
    assert list(zip(ini, fin)) == [(0, 2), (2, 3), (3, 5)]
    for caso in range(30):
        b = nulos.obtener("barajar_dentro_de_grupo").generar(q, SplitMix64(caso))
        assert sorted(b.valor[:2]) == [10, 20] and b.valor[2] == 30 and sorted(b.valor[3:]) == [40, 50]


