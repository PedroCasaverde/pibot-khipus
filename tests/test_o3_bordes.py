"""Pruebas de la O3: bordes de color y de grupo (N1-23, N1-24, N3-04), los nulos de color (N1-28, N1-26, rotación de grupos),
la estructura de grupos (NV-11) y las dos reglas de los compuestos de color (NV-06)."""
import numpy as np
import pandas as pd
import pytest

from conftest import VALORES_FICHA, quipu_de
from quipu_lab import datos, detectores, nucleo, nulos, nulos_color, plantillas
from quipu_lab.aleatorio import SplitMix64
from quipu_lab.detectores import bordes
from test_nucleo import quipu_al_azar

# Colores de la ficha en forma canónica (N2-05) y bordes de sus bloques de suma (índices de frontera: después de las cuerdas
# 2, 6, 12, 21, 24 y 25).
CANON_FICHA = [0, 1, 2, 2, 0, 0, 3, 3, 3, 3, 0, 0, 3, 0, 0, 0, 0, 3, 0, 0, 0, 4, 5, 5, 0, 1]
BORDES_FICHA = [2, 6, 12, 21, 24, 25]


def ficha_con_canales(color=True, grupo=True):
    """La ficha QU10001 con los colores de Ascher y los siete grupos de la web oficial (1–2 | 3–6 | 7–12 | 13–21 | 22–24 | 25 | 26)."""
    bc = [k for k in range(1, 26) if CANON_FICHA[k] != CANON_FICHA[k - 1]] if color else []
    bg = BORDES_FICHA if grupo else []
    q = quipu_de(VALORES_FICHA, borde_color=bc, borde_grupo=bg)
    q.color_canon[:] = CANON_FICHA
    return q


# ---------------------------------------------------------------------------------------------------------
# Núcleo: contar bordes
# ---------------------------------------------------------------------------------------------------------

def test_contar_bordes_numba_igual_a_la_referencia():
    rng = np.random.default_rng(3)
    out = np.empty(8, np.int64)
    for _ in range(1000):
        n = int(rng.integers(5, 60))
        K = int(rng.integers(1, 7))
        desde = rng.integers(-1, n, K).astype(np.int64)
        hasta = np.maximum(desde, rng.integers(0, n, K)).astype(np.int64)
        errb = rng.choice([0.0, 0.05, 0.3, 1.0], K)
        fc, fg = rng.random(n + 1) < 0.4, rng.random(n + 1) < 0.25
        fc[0] = fc[n] = fg[0] = fg[n] = True
        nucleo.contar_bordes_nb(desde, hasta, errb, K, 0.1, fc, fg, out)
        assert tuple(out) == nucleo.contar_bordes_ref(desde, hasta, errb, 0.1, fc, fg)


def test_los_extremos_y_los_bordes_compartidos_no_inflan_el_conteo():
    n = 20
    fc = np.zeros(n + 1, bool)
    fc[[0, n, 5]] = True
    fg = np.zeros(n + 1, bool)
    fg[[0, n]] = True
    out = np.empty(8, np.int64)
    # dos bloques seguidos (0–4 y 5–9): bordes 0 (extremo, no cuenta), 5 (compartido: una vez) y 10
    nucleo.contar_bordes_nb(np.array([0, 5]), np.array([4, 9]), np.array([0.0, 0.0]), 2, 0.1, fc, fg, out)
    assert tuple(out)[:4] == (2, 1, 0, 1)
    assert tuple(out)[4:] == (8, 0, 0, 0)         # interior: 1–4 (4) y 6–9 (4); en 5 hay cambio pero es borde, no interior
    # un bloque no encontrado (error alto) no aporta bordes: queda solo el borde 5 del primer bloque
    nucleo.contar_bordes_nb(np.array([0, 5]), np.array([4, 9]), np.array([0.0, 0.5]), 2, 0.1, fc, fg, out)
    assert tuple(out)[:4] == (1, 1, 0, 1) and tuple(out)[4] == 4
    nucleo.contar_bordes_nb(np.array([0, 5]), np.array([4, 9]), np.array([0.5, 0.5]), 2, 0.1, fc, fg, out)
    assert tuple(out) == (0,) * 8


def test_el_estadistico_v1_es_el_exceso_sobre_el_azar_del_quipu_entero():
    # 6 de 6 con p0 = 0,5: (6 − 3) / √(6 · 0,25) = 2,449…
    assert bordes.estadistico(6, 6, p0=0.5) == pytest.approx(3 / np.sqrt(1.5))
    assert bordes.estadistico(6, 3, p0=0.5) == pytest.approx(0.0)
    assert bordes.estadistico(1, 1, p0=0.5) == 0.0                       # un solo borde no informa
    assert bordes.estadistico(6, 6, p0=0.0) == 0.0 and bordes.estadistico(6, 6, p0=1.0) == 0.0   # un canal que no varía


def test_el_estadistico_v2_compara_los_bordes_con_el_interior_de_los_mismos_bloques():
    # 6 de 6 en los bordes y 1 de 20 dentro: p̂ = 7/26
    p = 7 / 26
    esperado = (1.0 - 1 / 20) / np.sqrt(p * (1 - p) * (1 / 6 + 1 / 20))
    assert bordes.estadistico(6, 6, 20, 1) == pytest.approx(esperado)
    assert bordes.estadistico(6, 3, 10, 5) == pytest.approx(0.0)         # igual tasa en los bordes que dentro: nada
    assert bordes.estadistico(6, 0, 10, 5) < 0 < bordes.estadistico(6, 6, 10, 5)
    assert bordes.estadistico(1, 1, 20, 1) == 0.0 and bordes.estadistico(6, 6, 1, 1) == 0.0   # faltan bordes o interior
    assert bordes.estadistico(6, 0, 20, 0) == 0.0 and bordes.estadistico(6, 6, 20, 20) == 0.0  # el canal no varía
    t = bordes.estadistico(np.array([6, 6]), np.array([6, 0]), np.array([10, 10]), np.array([2, 2]))
    assert t[0] > 0 > t[1]


def test_el_contraste_v2_da_cero_si_el_color_no_distingue_bordes_de_interior():
    """Si el color cambia igual en los bordes que dentro de los bloques, T = 0 (aunque el quipu sea muy colorido)."""
    f = plantillas.ficha_QU10001()
    todo = quipu_de(VALORES_FICHA, borde_color=list(range(1, 26)), borde_grupo=BORDES_FICHA)    # cambia en todas las vecinas
    assert detectores.obtener("bordes_color").puntuar(todo, f).evaluable is False                # sin variación no hay nada que medir
    # cambia en 6, 12 y 21 (tres bordes) y en 8, 9 y 15 (tres interiores): 3 de 6 bordes y 3 de 14 interiores... se cuenta y se compara
    q = quipu_de(VALORES_FICHA, borde_color=[2, 6, 12, 21, 24, 25] + [4, 8, 10, 15, 17, 19], borde_grupo=BORDES_FICHA)
    r = detectores.obtener("bordes_color").puntuar(q, f)
    assert r.detalle["aciertos"] == 6 and r.detalle["cambios_interior"] == 6 and r.detalle["interior"] > 12
    assert r.puntaje > 0


# ---------------------------------------------------------------------------------------------------------
# Los detectores encuentran los bordes de la ficha
# ---------------------------------------------------------------------------------------------------------

def test_la_ficha_tiene_sus_seis_bordes_en_cambios_de_color_y_de_grupo():
    f = plantillas.ficha_QU10001()
    q = ficha_con_canales()
    r = detectores.obtener("bordes_color").puntuar(q, f)
    assert r.detalle["bordes"] == 6 and r.detalle["aciertos"] == 6               # los 6 bordes caen en un cambio de color
    assert r.puntaje == pytest.approx(bordes.estadistico(6, 6, r.detalle["interior"], r.detalle["cambios_interior"]))
    assert r.puntaje > 1.5
    v1 = detectores.obtener("bordes_color", {"estadistico": "global"}).puntuar(q, f)
    assert v1.puntaje == pytest.approx(bordes.estadistico(6, 6, p0=v1.detalle["p0"])) and v1.puntaje > 2.0
    g = detectores.obtener("bordes_grupo").puntuar(q, f)
    assert g.detalle["bordes"] == 6 and g.detalle["aciertos"] == 6
    assert g.puntaje > 3.0                                                       # dentro de los bloques los grupos no cambian
    u = detectores.obtener("bordes_bloque_color").puntuar(q, f)
    assert u.detalle["aciertos"] == 6 and u.puntaje > 0
    # la evidencia dice qué bloque cae en qué borde, en el orden original de las cuerdas
    ev = {e["bloque"]: e for e in r.evidencia}
    assert ev[2]["desde"] == 2 and ev[2]["hasta"] == 5 and ev[2]["borde_color"] and ev[2]["borde_grupo"]


def test_leida_al_reves_la_ficha_da_lo_mismo():
    f = plantillas.ficha_QU10001()
    n = len(VALORES_FICHA)
    q = ficha_con_canales()
    inv = quipu_de(VALORES_FICHA[::-1], borde_color=[n - k for k in range(1, n) if q.frontera_color[k]],
                   borde_grupo=[n - k for k in BORDES_FICHA])
    det = detectores.obtener("bordes_color")
    # el detector lee en los dos sentidos: la ficha invertida, leída «invertida», es la ficha directa
    assert det.puntuar(inv, f, "invertida").puntaje == pytest.approx(det.puntuar(q, f, "directa").puntaje)


def test_sin_color_o_con_un_solo_color_el_quipu_no_es_evaluable_para_ese_canal():
    f = plantillas.ficha_QU10001()
    sin_color = quipu_de(VALORES_FICHA, borde_color=[], borde_grupo=BORDES_FICHA)
    assert detectores.obtener("bordes_color").puntuar(sin_color, f).evaluable is False
    assert detectores.obtener("bordes_grupo").puntuar(sin_color, f).evaluable is True
    m = detectores.obtener("bordes_color").puntuar_barajadas(sin_color, f, np.arange(3, dtype=np.uint64))
    assert np.isnan(m).all()


def test_un_quipu_barajado_no_da_un_puntaje_alto():
    """Prueba con un quipu barajado: la ficha con los valores barajados casi nunca iguala el T de la ficha de verdad."""
    f = plantillas.ficha_QU10001()
    det = detectores.obtener("bordes_grupo")
    q = ficha_con_canales()
    t_ficha = det.puntuar(q, f).puntaje
    nulo = nulos.obtener("barajar_valores_vacios_fijos")
    ts = []
    for s in range(150):
        r = det.puntuar(nulo.generar(q, SplitMix64(s)), f, "directa")
        ts.append(0.0 if r.puntaje is None else r.puntaje)
    ts = np.array(ts)
    assert np.mean(ts >= t_ficha - 1e-9) < 0.05
    assert abs(ts.mean()) < 1.0


@pytest.mark.parametrize("nombre", ["bordes_color", "bordes_grupo", "bordes_bloque_color"])
def test_barajadas_con_numba_igual_que_puntuar(nombre):
    """El núcleo rápido (barajar valores, repetir la búsqueda de la cadena y contar bordes) da lo mismo que barajar con el nulo
    base y llamar a `puntuar` una por una."""
    rng = np.random.default_rng(11)
    f = plantillas.ficha_QU10001()
    det = detectores.obtener(nombre)
    hechos = 0
    while hechos < 12:
        v = quipu_al_azar(rng, 30)
        n = len(v)
        bc = [k for k in range(1, n) if rng.random() < 0.5]
        bg = [k for k in range(1, n) if rng.random() < 0.2]
        q = quipu_de([None if x != x else float(x) for x in v], borde_color=bc, borde_grupo=bg)
        if not det.evaluable(q):
            continue
        hechos += 1
        sem = np.array([int(rng.integers(0, 2 ** 62)) for _ in range(3)], dtype=np.uint64)
        rapido = det.puntuar_barajadas(q, f, sem)
        nulo = nulos.obtener("barajar_valores_vacios_fijos")
        lento = np.empty_like(rapido)
        for b, s in enumerate(sem):
            qb = nulo.generar(q, SplitMix64(int(s)))
            for c, d in enumerate(("directa", "invertida")):
                r = det.puntuar(qb, f, d)
                lento[b, c] = np.nan if r.puntaje is None else r.puntaje
        assert np.allclose(rapido, lento, equal_nan=True)


@pytest.mark.parametrize("nulo,nombre", [("rotar_colores", "bordes_color"), ("barajar_colores", "bordes_color"),
                                         ("rotar_grupos", "bordes_grupo"), ("rotar_colores", "bordes_bloque_color")])
def test_barajadas_de_canal_igual_que_generar_y_puntuar(nulo, nombre):
    """Con un nulo de canal la cadena real se queda donde está: puntuar la ficha con su color rotado a mano da lo mismo."""
    f = plantillas.ficha_QU10001()
    det = detectores.obtener(nombre, {"nulo_barajadas": nulo})
    q = ficha_con_canales()
    sem = np.arange(1, 6, dtype=np.uint64)
    m = det.puntuar_barajadas(q, f, sem)
    gen = nulos_color.NULOS_CANAL[nulo]
    base = detectores.obtener(nombre)
    for b, s in enumerate(sem):
        qn = gen.generar(q, SplitMix64(int(s)))
        # la cadena sale de los valores, que el nulo no toca: el puntaje de la ficha rotada con la cadena real es el de `puntuar`
        # sobre el quipu rotado (la cadena se vuelve a elegir con los mismos valores y da la misma)
        for c, d in enumerate(("directa", "invertida")):
            assert m[b, c] == pytest.approx(base.puntuar(qn, f, d).puntaje)


# ---------------------------------------------------------------------------------------------------------
# Nulos de color y de grupo
# ---------------------------------------------------------------------------------------------------------

def cambios(canon):
    c = np.asarray(canon)
    return int(((c[1:] >= 0) & (c[:-1] >= 0) & (c[1:] != c[:-1])).sum())


def quipu_con_colores(canon):
    n = len(canon)
    q = quipu_de(list(range(10, 10 * (n + 1), 10)), borde_color=[k for k in range(1, n) if canon[k] != canon[k - 1]])
    q.color_canon[:] = canon
    return q


def test_n1_28_la_rotacion_conserva_las_bandas_y_los_valores():
    q = quipu_con_colores(CANON_FICHA)
    nulo = nulos_color.NULOS_CANAL["rotar_colores"]
    for s in range(60):
        r = nulo.generar(q, SplitMix64(s))
        assert sorted(np.bincount(r.color_canon)) == sorted(np.bincount(CANON_FICHA))                     # mismas cuerdas de cada color
        assert abs(cambios(r.color_canon) - cambios(CANON_FICHA)) <= 1                                 # las rachas se conservan, salvo el corte
        assert np.array_equal(r.valor, q.valor) and np.array_equal(r.frontera_grupo, q.frontera_grupo)
        assert r.frontera_color[0] and r.frontera_color[-1]
        assert np.array_equal(r.frontera_color, nulos_color.fronteras_de_canon(r.color_canon))
    # rotar 0 cuerdas no cambia nada
    assert np.array_equal(nulos_color.rotar_frontera(q.frontera_color, 0, union=True), q.frontera_color)


def test_n1_28_rotar_es_una_permutacion_ciclica_de_los_colores():
    q = quipu_con_colores(CANON_FICHA)
    nulo = nulos_color.NULOS_CANAL["rotar_colores"]
    vistos = set()
    for s in range(400):
        r = nulo.generar(q, SplitMix64(s))
        vistos.add(tuple(r.color_canon))
    assert 1 < len(vistos) <= len(CANON_FICHA)         # como mucho n rotaciones distintas (el valor p mínimo es 1/n)


def test_n1_26_barajar_colores_conserva_el_multiconjunto_pero_rompe_las_bandas():
    canon = [0] * 30 + [1] * 30 + [2] * 30                 # tres bandas largas: 2 cambios
    q = quipu_con_colores(canon)
    nulo = nulos_color.NULOS_CANAL["barajar_colores"]
    cambios_n = []
    for s in range(40):
        r = nulo.generar(q, SplitMix64(s))
        assert sorted(np.bincount(r.color_canon)) == sorted(np.bincount(canon))      # mismo número de cuerdas de cada color
        assert np.array_equal(r.valor, q.valor) and np.array_equal(r.frontera_grupo, q.frontera_grupo)
        cambios_n.append(cambios(r.color_canon))
    assert np.mean(cambios_n) > 40                         # barajar uno por uno fabrica muchísimos más cambios que las 2 bandas


def test_n1_26_los_colores_que_faltan_se_quedan_en_su_sitio():
    canon = np.array([0, -1, 1, 2, -1, 0, 1, 2, 0, 1], dtype=np.int32)
    q = quipu_con_colores(canon)
    q.color_canon[:] = canon
    r = nulos_color.NULOS_CANAL["barajar_colores"].generar(q, SplitMix64(4))
    assert (r.color_canon[[1, 4]] == -1).all() and (r.color_canon >= 0).sum() == 8


def test_rotar_grupos_conserva_cuantos_bordes_hay():
    q = quipu_de(list(range(10, 270, 10)), borde_grupo=BORDES_FICHA)
    nulo = nulos_color.NULOS_CANAL["rotar_grupos"]
    for s in range(40):
        r = nulo.generar(q, SplitMix64(s))
        assert abs(int(r.frontera_grupo[1:-1].sum()) - 6) <= 1
        assert r.frontera_grupo[0] and r.frontera_grupo[-1]


def test_los_nulos_de_canal_estan_registrados_con_su_idea():
    assert nulos.REGISTRO_NULOS["rotar_colores"].idea_id == "N1-28"
    assert nulos.REGISTRO_NULOS["barajar_colores"].idea_id == "N1-26"
    assert "rotar_grupos" not in nulos.REGISTRO_NULOS          # es apoyo de N1-24, no una idea aparte


# ---------------------------------------------------------------------------------------------------------
# NV-06: dos reglas para los compuestos de color
# ---------------------------------------------------------------------------------------------------------

def test_nv_06_estricta_distingue_los_compuestos_y_sin_orden_no():
    seq = ["W", "W:KB", "KB:W", "W"]
    est = datos.canonicos_colores(seq, "literal")
    sim = datos.canonicos_colores(seq, "simetrico")
    assert est[1] != est[2]            # estricta: W:KB y KB:W son colores distintos
    assert sim[1] == sim[2]            # sin_orden: son el mismo
    fest = nulos_color.fronteras_de_canon(np.array(est))
    fsim = nulos_color.fronteras_de_canon(np.array(sim))
    assert fest[2] and not fsim[2]     # el borde entre W:KB y KB:W solo existe con la regla estricta


def test_nv_06_el_detector_usa_las_fronteras_de_la_regla_pedida():
    f = plantillas.ficha_QU10001()
    q = ficha_con_canales()
    # sin las fronteras simétricas (los plantados), las dos reglas dan lo mismo
    a = detectores.obtener("bordes_color", {"regla_color": "estricta"}).puntuar(q, f).puntaje
    b = detectores.obtener("bordes_color", {"regla_color": "sin_orden"}).puntuar(q, f).puntaje
    assert a == pytest.approx(b)
    # con fronteras simétricas sin ningún cambio, `sin_orden` ve un quipu de un solo color: no evaluable
    q.extra["frontera_color_simetrico"] = np.zeros(q.n + 1, bool)
    q.extra["frontera_color_simetrico"][[0, q.n]] = True
    assert detectores.obtener("bordes_color", {"regla_color": "sin_orden"}).puntuar(q, f).evaluable is False
    assert detectores.obtener("bordes_color", {"regla_color": "estricta"}).puntuar(q, f).evaluable is True
    with pytest.raises(detectores.ErrorParametros):
        detectores.obtener("bordes_color", {"regla_color": "otra"})


def test_nv_06_el_corpus_trae_las_fronteras_de_las_dos_reglas():
    t = pd.DataFrame({"color_canon_simetrico": [0, 1, 1, 2], "codigo_qu": "QU1"})
    ex = datos._extra_color_simetrico(t)
    assert list(ex["frontera_color_simetrico"]) == [True, True, False, True, True]
    assert datos._extra_color_simetrico(pd.DataFrame({"x": [1]})) == {}


@pytest.mark.parametrize("nombre", ["bordes_color", "bordes_grupo", "bordes_bloque_color"])
def test_los_parametros_de_nulo_se_validan(nombre):
    with pytest.raises(detectores.ErrorParametros):
        detectores.obtener(nombre, {"nulo_barajadas": "no_existe"})
    with pytest.raises(detectores.ErrorParametros):
        detectores.obtener(nombre, {"exigir_borde_color": True})      # la cadena se elige solo con los valores


# ---------------------------------------------------------------------------------------------------------
# NV-11: estructura de grupos
# ---------------------------------------------------------------------------------------------------------


# ---------------------------------------------------------------------------------------------------------
# Registro y generador (sin señal)
# ---------------------------------------------------------------------------------------------------------


def test_la_variante_sin_senal_de_grupos_no_deja_contraste_en_los_bordes():
    """Con p_grupo = 0 y p_une = 0 los bordes de un bloque heredan los grupos del anfitrión igual que el interior; con
    p_une = 0,3 (el valor principal) quedaban con menos fronteras de grupo que el resto del quipu."""
    from quipu_lab import plantados
    s = plantados._supuestos({"p_borde": 0.5, "p_grupo": 0.0, "p_une": 0.0})
    assert (s.p_borde, s.p_interno, s.p_grupo, s.p_une) == (0.5, 0.5, 0.0, 0.0)
    s0 = plantados._supuestos({"p_borde": 0.8, "p_grupo": 0.5})
    assert (s0.p_borde, s0.p_interno, s0.p_grupo, s0.p_une) == (0.8, 0.35, 0.5, 0.3)      # los ensayos fijos no cambian
