"""El detector de cadena y la línea base sobre la ficha QU10001 y sobre casos con vacíos."""
import numpy as np
import pytest

from conftest import VALORES_FICHA, quipu_de, necesita_datos
from quipu_lab import detectores, nucleo, nulos, plantillas


def det(**p):
    tol = p.pop("tolerancia", "intervalo")
    return detectores.obtener("cadena_ordenada", p, tolerancia=tol)


def bloques(r):
    return [(e["desde"] + 1, e["hasta"] + 1) for e in r.evidencia if e["encontrado"]]  # en numeración de cuerdas 1…


def test_la_ficha_se_reconoce_entera(ficha_q):
    """Sobre la ficha, la cadena del Estado da 1–2 = 800, 3–6 = 700 y un 500 aparte; la de la comunidad, 7–12, 13–21 y un 500."""
    f = plantillas.ficha_QU10001()
    r_estado = det(cadenas={"estado": [800, 700, {"aparte": 500}]}).puntuar(ficha_q, f)
    assert r_estado.puntaje == 0.0 and r_estado.exacto and r_estado.n_vacios_en_bloques == 0
    assert bloques(r_estado)[:2] == [(1, 2), (3, 6)]
    r_com = det(cadenas={"comunidad": [800, 580, {"aparte": 500}]}).puntuar(ficha_q, f)
    assert r_com.puntaje == 0.0
    assert bloques(r_com)[:2] == [(7, 12), (13, 21)]
    # los dos 500 son cuerdas sueltas de 500 (las cuerdas 25 y 26), después de los bloques
    for r in (r_estado, r_com):
        ult = [e for e in r.evidencia if e["bloque"] == 3][0]
        assert ult["suma"] == 500 and ult["desde"] == ult["hasta"] and ult["desde"] >= 24
    # con las dos cadenas de la plantilla, el puntaje es el de la mejor
    r = det().puntuar(ficha_q, f)
    assert r.puntaje == 0.0 and r.evaluable


def test_los_dos_500_estan_a_la_vista(ficha_q):
    """El motor de tramos (N0-01) ve los dos 500 de la ficha: las cuerdas 25 y 26 (índices 24 y 25)."""
    tr = {(a, b) for a, b, _ in nucleo.tramos_que_suman(ficha_q.valor, 500.0)}
    assert (24, 24) in tr and (25, 25) in tr


def test_la_ficha_tiene_los_tramos_conocidos(ficha_q):
    for objetivo, esperado in ((800, 3), (700, 3), (580, 5), (500, 7)):
        n = len(nucleo.tramos_que_suman(ficha_q.valor, float(objetivo)))
        assert n == esperado, f"{objetivo}: {n} tramos, se esperaban {esperado}"
    # y el único tramo de 2000 es 3–19 (índices 2 a 18)
    assert [(a, b) for a, b, _ in nucleo.tramos_que_suman(ficha_q.valor, 2000.0)] == [(2, 18)]


def test_puntaje_continuo_con_danos(ficha_q):
    """Un nudo de más baja el puntaje un poco, no a cero: el puntaje es continuo (N0-05)."""
    f = plantillas.ficha_QU10001()
    vals = list(VALORES_FICHA)
    vals[3] += 10  # la cuerda 4 pasa de 150 a 160: el bloque 3–6 suma 710
    q = quipu_de(vals)
    r = det(cadenas={"estado": [800, 700, {"aparte": 500}]}).puntuar(q, f)
    assert r.puntaje == pytest.approx(-10 / 700, abs=1e-9)
    e = [e for e in r.evidencia if e["bloque"] == 2][0]
    assert e["suma"] == 710 and e["residuo"] == -10  # «el bloque 2 suma 710; le sobran 10 para 700»
    assert e["encontrado"]


def test_un_quipu_con_vacios_no_recibe_sumas_inventadas():
    """400 400 [vacío] 700 …: con tolerancia exacta no hay bloque de 800 que cruce el vacío ni se cuenta el vacío como 0."""
    q = quipu_de([400, None, 400, 150, 150, 200, 200])
    r = det(tolerancia="exacta", cadenas={"e": [800, 700]}).puntuar(q, plantillas.ficha_QU10001())
    # el mejor bloque de 800 es una cuerda sola de 400 (error 0,5): no se cruza el vacío ni se cuenta como 0
    assert r.puntaje == pytest.approx(-0.5, abs=1e-9)
    assert all(e["n_vacios"] == 0 and e["suma_min"] == e["suma_max"] for e in r.evidencia)
    assert r.evidencia[0]["suma"] == 400
    # con rangos, el vacío es «cualquier cosa entre 0 y U»: 400 + [vacío] + 400 es compatible con 800 pero con costo
    r2 = det(tolerancia="intervalo", cadenas={"e": [800, 700]}, costo_vacio=0.05).puntuar(q, plantillas.ficha_QU10001())
    assert r2.puntaje == pytest.approx(-0.05, abs=1e-9)
    assert not r2.exacto and r2.n_vacios_en_bloques == 1
    primero = r2.evidencia[0]
    # 400 + [vacío]: el 800 cabe en [400, 1400]. Lo que falta (residuo) es lo que se predice para la cuerda perdida: 400
    assert (primero["desde"], primero["hasta"], primero["suma"], primero["suma_max"]) == (0, 1, 400.0, 1400.0)
    assert primero["residuo"] == 400
    # un bloque hecho solo de vacíos no cuenta: no tiene ninguna cuerda con valor que lo sostenga
    solo = det(cadenas={"e": [800]}).puntuar(quipu_de([None, None, 30, 30]), plantillas.ficha_QU10001())
    assert all(e["suma"] > 0 or e["n_vacios"] == 0 for e in solo.evidencia)


def test_todo_vacio_no_es_evaluable():
    q = quipu_de([None] * 12)
    r = det().puntuar(q, plantillas.ficha_QU10001())
    assert r.puntaje is None and not r.evaluable


def test_lectura_invertida_da_los_mismos_indices_que_el_original(ficha_q):
    f = plantillas.ficha_QU10001()
    alreves = quipu_de(VALORES_FICHA[::-1])
    r = det(cadenas={"estado": [800, 700, {"aparte": 500}]}).puntuar(alreves, f, "invertida")
    assert r.puntaje == 0.0
    # los índices se reportan en el orden del quipu que se le dio (el invertido), no en el de la lectura
    for e in r.evidencia:
        assert alreves.valor[e["desde"]:e["hasta"] + 1].sum() == e["suma"]


def test_exigir_borde_de_color():
    # el bloque 800 empieza donde hay cambio de color (frontera 0) y termina donde no lo hay: no vale
    q = quipu_de([400, 400, 150, 150, 200, 200], borde_color=[2])  # solo hay frontera de color entre la cuerda 2 y la 3
    f = plantillas.ficha_QU10001()
    sin = det(cadenas={"e": [800, 700]}).puntuar(q, f)
    con = det(cadenas={"e": [800, 700]}, exigir_borde_color=True).puntuar(q, f)
    assert sin.puntaje == 0.0 and con.puntaje == 0.0  # 1–2 y 3–6 caen justo en las fronteras
    q2 = quipu_de([400, 400, 150, 150, 200, 200], borde_color=[3])  # la frontera cae dentro del bloque 700
    exigido = det(cadenas={"e": [800, 700]}, exigir_borde_color=True).puntuar(q2, f)
    libre = det(cadenas={"e": [800, 700]}).puntuar(q2, f)
    assert libre.puntaje == 0.0 and exigido.puntaje < libre.puntaje - 0.3


def test_escalas():
    q = quipu_de([200, 200, 75, 75, 100, 100])  # la ficha a la mitad
    f = plantillas.ficha_QU10001()
    uno = det(cadenas={"e": [800, 700]}).puntuar(q, f)
    mitad = det(cadenas={"e": [800, 700]}, escalas=[0.5, 1]).puntuar(q, f)
    assert uno.puntaje < -0.9 and mitad.puntaje == 0.0 and mitad.evidencia[0]["cadena"] == "e@0.5"


def test_parametros_desconocidos_se_rechazan():
    with pytest.raises(detectores.ErrorParametros):
        det(hueco=3)
    with pytest.raises(detectores.ErrorParametros):
        det(cadenas={"e": [800, {"junto": 700}]})


def test_papel_1549_tiene_su_propia_cadena_local(ficha_q):
    """Con el texto de 1549 sin las cuerdas 9 y 10, el bloque local es 620 + 600, y la ficha no lo cumple del todo."""
    p = plantillas.papel_1549()
    assert [c.numero for c in p.cuerdas if c.numero in ("9", "10")] == []
    assert p.suma_lista("estatal") == 2000
    assert p.suma_lista("local") == 620 + 600 + 500
    q = quipu_de([c.valor for c in p.cuerdas if "." not in c.numero])
    r = det().puntuar(q, p)
    assert r.puntaje == 0.0


def test_barajadas_rapidas_igual_a_las_lentas(ficha_q):
    """`puntuar_barajadas` (numba) da lo mismo que barajar con el nulo de referencia y puntuar con `puntuar`."""
    f = plantillas.ficha_QU10001()
    rng = np.random.default_rng(5)
    for nombre in ("cadena_ordenada",):
        d = detectores.obtener(nombre, {})
        for caso in range(20):
            vals = [None if rng.random() < 0.3 else int(rng.choice([20, 40, 60, 120, 400, 500])) for _ in range(int(rng.integers(5, 30)))]
            q = quipu_de(vals)
            sem = nulos.semillas_barajadas(7, f"Q{caso}", 0, 6)
            rapido = d.puntuar_barajadas(q, f, sem)
            lento = detectores.Detector.puntuar_barajadas(d, q, f, sem)
            assert np.allclose(rapido, lento, atol=1e-12, equal_nan=True), (nombre, caso)


@necesita_datos
def test_la_ficha_sintetica_gana_a_sus_barajados(ficha_q):
    """Humo de que el detector discrimina: el puntaje de la ficha (0) nunca queda por debajo de sus barajados y, en
    promedio, los supera claramente. (Algunos barajados también llegan a 0: con tantas cuerdas chicas es posible
    armar la cadena por azar; por eso hay nulo, z y calibración.)"""
    d = det()
    sem = nulos.semillas_barajadas(11, "ficha", 0, 200)
    nul = d.puntuar_barajadas(ficha_q, plantillas.ficha_QU10001(), sem).max(axis=1)
    assert (nul <= 1e-12).all()
    assert nul.mean() < -0.01


# ---------------------------------------------------------------------------------------------------------
# Correcciones de la revisión independiente (27-nov)
# ---------------------------------------------------------------------------------------------------------

def test_un_bloque_que_falta_cuesta_exactamente_uno_y_no_ocupa_cuerdas():
    f = plantillas.ficha_QU10001()
    d = det(cadenas={"e": [800, 700, {"aparte": 500}]}, min_cuerdas_con_valor=1)
    r = d.puntuar(quipu_de([500]), f)
    # los bloques de 800 y de 700 faltan (1 cada uno) sin quitarle la cuerda al 500, que se encuentra exacto
    assert r.puntaje == pytest.approx(-2.0, abs=1e-12)
    assert [e["bloque"] for e in r.evidencia if e["encontrado"]] == [3]


def test_el_puntaje_de_los_bloques_que_faltan_es_uno_por_bloque_en_la_referencia_y_en_numba():
    rng = np.random.default_rng(9)
    d_ = np.empty(8, np.int64); h_ = np.empty(8, np.int64); e_ = np.empty(8)
    for _ in range(300):
        v = rng.choice([3.0, 7.0, 11.0, 300.0, 400.0, 500.0], size=int(rng.integers(1, 6)))
        vac = np.zeros(len(v), bool)
        pmin, pmax, pn = nucleo.prefijos_nb(v, v, vac)
        fr = np.ones(len(v) + 1, bool)
        obj = np.array([800.0, 700.0, 500.0]); hu = np.array([0, 0, 5], dtype=np.int64)
        t1 = nucleo.mejor_cadena_nb(pmin, pmax, pn, fr, obj, hu, 6, 1, 0.0, 0.05, True, d_, h_, e_)
        t2 = nucleo.mejor_cadena_ref(list(pmin), list(pmax), list(pn), list(fr), list(obj), list(hu), 6, 1, 0.0, 0.05)
        assert t1 == pytest.approx(t2, abs=1e-12)
        assert t1 >= -3.0 - 1e-12                    # nunca peor que «los tres bloques faltan»


def test_un_vacio_nuevo_no_hereda_el_valor_viejo(ficha_q):
    v = ficha_q.valor.copy()
    v[0] = np.nan
    ficha_q.tope_u = 1000.0
    q = ficha_q.con_valores(v)
    assert q.vmin[0] == 0.0 and q.vmax[0] == 1000.0       # pasa a [0, U], no a [400, 400]
    assert (q.vmin[1:] == ficha_q.vmin[1:]).all()


@necesita_datos
def test_espacio_entre_grupos_nunca_es_cero_ni_negativo(limpios):
    from quipu_lab import datos
    g = datos.construir_grupos(limpios)
    e = g["espacio_hasta_siguiente_cm"].dropna()
    assert len(e) > 0 and (e > 0).all()


@necesita_datos
def test_los_quipus_del_corpus_traen_su_tope_u(corpus):
    q = next(x for x in corpus if np.isnan(x.valor).any())
    assert q.tope_u >= q.vmin[np.isnan(q.valor)].max()
