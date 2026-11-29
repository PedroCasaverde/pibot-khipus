"""Pruebas del generador de plantados (N6-10): determinismo, estructura de cada tipo, daños y supuestos de color y grupo."""
from __future__ import annotations

import numpy as np
import pytest

from quipu_lab import config as cfgmod
from quipu_lab import plantados
from quipu_lab.aleatorio import SplitMix64
from quipu_lab.datos import Quipu

from conftest import quipu_de

pytestmark = pytest.mark.filterwarnings("ignore")


def _anfitriones(k: int = 40, n: int = 60) -> list[Quipu]:
    """Anfitriones sintéticos: n cuerdas con valores y vacíos, grupos cada 10 cuerdas, colores al azar."""
    res = []
    for i in range(k):
        rng = SplitMix64(1000 + i)
        v = [None if rng.uniforme() < 0.3 else float(1 + rng.entero(300)) for _ in range(n)]
        q = quipu_de(v, borde_color=[j for j in range(1, n) if rng.uniforme() < 0.5],
                     borde_grupo=[j for j in range(10, n, 10)], unidad=f"QU{i:04d}/KH{i:04d}")
        q.elegible = True
        q.color_canon = np.array([rng.entero(5) for _ in range(n)], dtype=np.int32)
        q.tope_u = 400.0
        res.append(q)
    return res


def _spec(**kw) -> dict:
    s = {"tipos": ["homologo"], "niveles_ruido": [0.0], "ensayos": 20, "escalas": [0.5, 2.0], "semilla_ensayos": 11,
         "p_borde": 0.8, "p_grupo": 0.5, "plantillas_origen": ["ficha_QU10001"]}
    s.update(kw)
    return s


def test_determinismo_e_independencia():
    corpus = _anfitriones()
    spec = _spec(tipos=["copia", "homologo", "escalado", "parcial"], niveles_ruido=[0.0, 0.2], ensayos=5)
    a = plantados.generar_todos(spec, corpus)
    b = plantados.generar_todos(spec, corpus)
    assert plantados.huella_ensayos(a) == plantados.huella_ensayos(b)
    # un ensayo suelto da lo mismo que dentro del conjunto: no depende de los demás
    for p in (a[0], a[17], a[-1]):
        solo = plantados.generar({"plantados": spec}, corpus, p.id_ensayo)[0]
        assert plantados.huella_plantado(solo) == plantados.huella_plantado(p)
    otra = plantados.generar_todos({**spec, "semilla_ensayos": 12}, corpus)
    assert plantados.huella_ensayos(otra) != plantados.huella_ensayos(a)


def test_copia_sin_ruido_es_la_ficha():
    p = plantados.generar_todos(_spec(tipos=["copia"], ensayos=3), _anfitriones())[0]
    ficha = [400, 400, 150, 150, 200, 200, 120, 60, 120, 60, 400, 40, 240, 40, 40, 40, 60, 40, 40, 40, 40, 68, 40, 40, 500, 500]
    assert p.quipu.valor[p.inicio:p.inicio + 26].tolist() == ficha
    objetivos = [(b["bloque"], b["objetivo"], b["suma"]) for b in p.bloques_verdad]
    assert objetivos == [("estatal-1", 800, 800), ("estatal-2", 700, 700), ("local-1", 800, 800), ("local-2", 580, 580),
                         ("estatal-aparte", 500, 500), ("local-aparte", 500, 500)]
    assert p.quipu.n == 60 and p.danos == []


@pytest.mark.parametrize("plantilla", ["ficha_QU10001", "papel_1549"])
def test_homologo_sin_ruido_cumple_las_sumas(plantilla):
    L = plantados.generar_todos(_spec(plantillas_origen=[plantilla], ensayos=40), _anfitriones())
    for p in L:
        assert p.quipu.n == 60                                  # el tramo reemplaza cuerdas: el largo no cambia
        assert len(p.bloques_verdad) == 6
        previo = -1
        for b in p.bloques_verdad:
            assert b["suma"] == b["objetivo"], (p.unidad_id, b)  # sin ruido, cada bloque suma justo su objetivo
            assert b["desde"] > previo                            # en orden y sin solaparse
            previo = b["hasta"]
            largo = b["hasta"] - b["desde"] + 1
            assert (1 <= largo <= 5) if b["bloque"].endswith("aparte") else (2 <= largo <= 9)
        # todo el tramo son múltiplos de 10 y no hay vacíos
        t = p.quipu.valor[p.inicio:p.inicio + p.largo]
        assert not np.isnan(t).any() and np.all(t % 10 == 0)
        # el hueco entre el último bloque de cada lista y su 500 cabe en `hueco_max` = 20 del detector
        bl = {b["bloque"]: b for b in p.bloques_verdad}
        assert bl["estatal-aparte"]["desde"] - bl["estatal-2"]["hasta"] - 1 <= 18
        assert bl["local-aparte"]["desde"] - bl["local-2"]["hasta"] - 1 <= 18


def test_escalado_y_parcial():
    esc = plantados.generar_todos(_spec(tipos=["escalado"], ensayos=10), _anfitriones())
    assert {p.escala for p in esc} == {0.5, 2.0}
    for p in esc:
        for b in p.bloques_verdad:
            assert abs(b["suma"] - b["objetivo"]) <= 0.5 * (b["hasta"] - b["desde"] + 1)  # el redondeo mueve ≤ 0,5 por cuerda
        assert p.bloques_verdad[0]["objetivo"] in (400.0, 1600.0)
    par = plantados.generar_todos(_spec(tipos=["parcial"], ensayos=10), _anfitriones())
    assert {p.variante for p in par} == {"estado", "comunidad"}
    for p in par:
        nombres = [b["bloque"] for b in p.bloques_verdad]
        assert nombres == (["estatal-1", "estatal-2", "estatal-aparte"] if p.variante == "estado"
                           else ["local-1", "local-2", "local-aparte"])


def test_cada_ensayo_usa_un_anfitrion_valido_y_barajado():
    corpus = _anfitriones()
    for p in plantados.generar_todos(_spec(ensayos=15), corpus):
        host = next(q for q in corpus if q.unidad_id == p.anfitrion)
        assert host.n >= plantados.MIN_CUERDAS_ANFITRION and host.elegible
        fuera = np.ones(p.quipu.n, dtype=bool)
        fuera[p.inicio:p.inicio + p.largo] = False
        # fuera del tramo, los vacíos del anfitrión siguen en su sitio
        assert np.array_equal(np.isnan(p.quipu.valor[fuera]), np.isnan(host.valor[fuera]))
        # los vacíos nuevos tienen el rango [0, U]; los viejos, el suyo
        assert np.all(p.quipu.vmin[np.isnan(p.quipu.valor)] >= 0)


def test_los_vacios_de_un_anfitrion_chico_no_se_pasan():
    corpus = _anfitriones(k=10, n=plantados.MIN_CUERDAS_ANFITRION)
    for p in plantados.generar_todos(_spec(niveles_ruido=[0.3], ensayos=30), corpus):
        assert p.quipu.n == plantados.MIN_CUERDAS_ANFITRION and p.inicio + p.largo <= p.quipu.n


def test_largo_de_las_rachas_de_vacios():
    rng = SplitMix64(5)
    x = np.array([plantados._sorteo(rng, plantados._LARGO_RACHA) for _ in range(40000)])
    assert np.median(x) == 1 and np.percentile(x, 75) <= 2 and 8 <= np.percentile(x, 95) <= 10   # perfil: 1, 2, 9


def test_mas_dano_al_final_del_quipu():
    assert plantados._multiplicador_posicion(0.0) < 1 < plantados._multiplicador_posicion(1.0)
    # con ruido 30 %, el final del anfitrión recibe más daños que el principio (sobre un tramo largo y repetido)
    rng = SplitMix64(9)
    tramo = [{"valor": 100.0, "bloque": "b", "token": "p:W"} for _ in range(200)]
    ini = fin = 0
    for _ in range(300):
        _, danos = plantados.estropear(rng, tramo, 0.3, 0, 200)
        ini += sum(1 for d in danos if d["en"] < 100)
        _, danos = plantados.estropear(rng, tramo, 0.3, 1000, 1200)
        fin += sum(1 for d in danos if d["en"] < 100)
    assert fin > ini * 1.15


def test_proporciones_de_los_danos():
    """ℓ es la fracción de **cuerdas** dañadas, y de ellas la mitad queda vacía (en rachas), 20 % ±1 nudo, 10 % decenas por
    centenas, 10 % color y 10 % cuerda insertada o borrada (diseño §2bis.1)."""
    rng = SplitMix64(3)
    n = 400
    tramo = [{"valor": 100.0, "bloque": "b", "token": "p:W"} for _ in range(n)]
    cuerdas = {}
    veces = 300
    for _ in range(veces):
        _, danos = plantados.estropear(rng, tramo, 0.2, 0, n)
        for d in danos:
            t = "inserta_borra" if d["tipo"] in ("inserta", "borra") else d["tipo"]
            cuerdas[t] = cuerdas.get(t, 0) + (d["largo"] if d["tipo"] == "vacio" else 1)
    total = sum(cuerdas.values())
    assert abs(total / (veces * n) - 0.2) < 0.015            # fracción de cuerdas dañadas = ℓ
    assert abs(cuerdas["vacio"] / total - 0.5) < 0.04
    for t, esperado in (("nudo", 0.2), ("decimal", 0.1), ("color", 0.1), ("inserta_borra", 0.1)):
        assert abs(cuerdas[t] / total - esperado) < 0.03, t
    assert plantados.estropear(rng, tramo, 0.0, 0, n)[1] == []


def test_la_fraccion_de_vacios_sigue_a_ell():
    rng = SplitMix64(4)
    tramo = [{"valor": 100.0, "bloque": "b", "token": "p:W"} for _ in range(400)]
    for nivel in (0.1, 0.2, 0.3):
        vac = 0
        for _ in range(200):
            t, _ = plantados.estropear(rng, tramo, nivel, 0, 400)
            vac += sum(np.isnan(c["valor"]) for c in t)
        assert abs(vac / (200 * 400) - nivel / 2) < 0.012      # la mitad de las cuerdas dañadas


def test_los_vacios_nuevos_llevan_el_tope_de_la_ficha_plantada():
    """Los vacíos del tramo tienen U = p99 de los valores de la ficha ya plantada, no el del anfitrión (que es mucho menor)."""
    corpus = _anfitriones()
    for q in corpus:
        q.tope_u = 20.0                                         # un anfitrión de valores chicos
    for p in plantados.generar_todos(_spec(niveles_ruido=[0.3], ensayos=20), corpus):
        v = p.quipu.valor
        u = float(np.ceil(np.percentile(v[~np.isnan(v)], 99, method="higher")))
        assert p.quipu.tope_u == u and u > 100
        assert np.all(p.quipu.vmax[np.isnan(v)] == u)
        assert np.all(p.quipu.vmin[np.isnan(v)] <= u)


def test_ensayos_guardados_que_ya_no_coinciden_se_rechazan(tmp_path, monkeypatch):
    corpus = _anfitriones()
    spec = _spec(tipos=["homologo"], niveles_ruido=[0.0, 0.2], ensayos=10)
    monkeypatch.setattr(plantados.rutas, "SALIDAS", tmp_path)
    a = plantados.cargar_o_crear(spec, corpus)
    b = plantados.cargar_o_crear(spec, corpus)              # segunda vez: se lee y se verifica
    assert plantados.huella_ensayos(a) == plantados.huella_ensayos(b)
    # si el generador cambia sin subir la versión, el ensayo guardado ya no coincide y se detiene
    monkeypatch.setattr(plantados, "_LARGO_RACHA", ((5, 1.0),))
    with pytest.raises(ValueError, match="VERSION_GENERADOR"):
        plantados.cargar_o_crear(spec, corpus)
    # la ruta no depende del tipo de número ni del campo `nombre`
    assert plantados.ruta_ensayos(_spec(niveles_ruido=[0, 0.2])) == plantados.ruta_ensayos(_spec(niveles_ruido=[0.0, 0.2], nombre="x"))


def _tasa_color_en_bordes(p_borde: float, p_interno: float = 0.35) -> tuple[float, float]:
    sup = plantados.Supuestos(p_borde, p_interno, 0.5, 0.3)
    bordes = internos = nb = ni = 0
    for i in range(300):
        rng = SplitMix64(70 + i)
        host = _anfitriones(1)[0]
        tramo = plantados._tramo_homologo(rng, plantados.plantillas.ficha_QU10001(), plantados._ORDEN_COMPLETO,
                                          plantados._tamanos(rng, plantados._ORDEN_COMPLETO, 60, "homologo", 20), 1.0)
        plantados._asignar_colores(rng, tramo, "h1", None, sup)
        for k in range(1, len(tramo)):
            cambia = tramo[k]["token"] != tramo[k - 1]["token"]
            if tramo[k]["bloque"] != tramo[k - 1]["bloque"]:
                bordes += cambia
                nb += 1
            else:
                internos += cambia
                ni += 1
    return bordes / nb, internos / ni


def test_supuestos_de_color():
    b, i = _tasa_color_en_bordes(0.8)
    assert abs(b - 0.8) < 0.04 and abs(i - 0.35) < 0.04
    b, _ = _tasa_color_en_bordes(0.5)       # variante sin señal: la tasa base del corpus
    assert abs(b - 0.5) < 0.05


def test_supuestos_de_grupo():
    corpus = _anfitriones()
    def frac_bordes(p_grupo):
        L = plantados.generar_todos(_spec(p_grupo=p_grupo, ensayos=80), corpus)
        n = ok = 0
        for p in L:
            for b in p.bloques_verdad:
                for k in (b["desde"], b["hasta"] + 1):
                    if 0 < k < p.quipu.n:
                        n += 1
                        ok += bool(p.quipu.frontera_grupo[k])
        return ok / n
    assert frac_bordes(1.0) > 0.99                    # todos los bloques son grupos propios
    f0, f5 = frac_bordes(0.0), frac_bordes(0.5)
    assert f0 < 0.25 < f5 < 0.95                       # sin señal, los bordes de los bloques casi no coinciden con los de grupo


def test_ensayos_guardados_se_leen_igual(tmp_path):
    corpus = _anfitriones()
    spec = _spec(tipos=["copia", "homologo"], niveles_ruido=[0.0, 0.3], ensayos=4)
    L = plantados.generar_todos(spec, corpus)
    plantados.guardar_ensayos(L, tmp_path)
    L2 = plantados.leer_ensayos(tmp_path)
    assert [p.unidad_id for p in L2] == [p.unidad_id for p in L]
    assert plantados.huella_ensayos(L2) == plantados.huella_ensayos(L)
    assert L2[3].bloques_verdad == L[3].bloques_verdad and L2[3].danos == L[3].danos
    # un archivo alterado se detecta
    import pandas as pd
    df = pd.read_parquet(tmp_path / "ensayos.parquet")
    df.at[0, "valor"] = [1.0] * len(df.at[0, "valor"])
    df.to_parquet(tmp_path / "ensayos.parquet", index=False)
    with pytest.raises(ValueError):
        plantados.leer_ensayos(tmp_path)


def test_plan_de_ensayos_es_fijo():
    spec = _spec(plantillas_origen=["ficha_QU10001", "papel_1549"], tipos=["copia", "homologo", "escalado", "parcial"],
                 niveles_ruido=[0.0, 0.1, 0.2, 0.3], ensayos=200, senuelos_origen={"n": 50, "por_senuelo": 4, "ruido": 0.2})
    plan = plantados.plan_ensayos(spec)
    assert len(plan) == 2 * 4 * 4 * 200 + 200 and [e["id_ensayo"] for e in plan] == list(range(1, len(plan) + 1))
    assert plan[0]["plantilla"] == "ficha_QU10001" and plan[-1]["plantilla"] == "senuelo_49"
    # la huella de la carpeta no cambia con las opciones de la corrida
    a = plantados.ruta_ensayos({**spec, "fondo": True, "controles": 10})
    b = plantados.ruta_ensayos({**spec, "fondo": False, "controles": 999, "subconjunto": {"tipos": ["copia"]}})
    assert a == b


def test_gemelos():
    corpus = _anfitriones()
    L = plantados.generar_todos(_spec(tipos=["gemelo"], niveles_ruido=[0.0], ensayos=6), corpus)
    assert {p.variante for p in L} == {"ruido", "fragmento", "invertido"}
    for p in L:
        host = next(q for q in corpus if q.unidad_id == p.anfitrion)
        if p.variante == "ruido":
            assert np.array_equal(p.quipu.valor, host.valor, equal_nan=True)
        elif p.variante == "invertido":
            assert np.array_equal(p.quipu.valor, host.valor[::-1], equal_nan=True)
        else:
            assert p.quipu.n == host.n // 2


def test_configuracion_de_calibracion_valida():
    from quipu_lab import registro
    d = registro.config_para("N0-02", "calibracion")
    assert d["tipo"] == "plantados" and d["plantados"]["ensayos"] == 200
    with pytest.raises(cfgmod.ErrorConfig):
        registro.config_para("N0-02", "calibracion", plantados={**d["plantados"], "no_existe": 1})


def test_nudos_con_el_sistema_de_locke():
    n = plantados.nudos_locke(np.array([400.0, 123.0, 41.0, 7.0, 1.0, 0.0, np.nan, 1050.0]))
    esperado = [(4, 0, 0), (3, 1, 0), (4, 0, 1), (0, 1, 0), (0, 0, 1), (0, 0, 0)]
    assert [tuple(map(int, f)) for f in n[:6]] == esperado
    assert np.isnan(n[6]).all() and tuple(n[7]) == (6, 0, 0)       # 105 decenas: 1 + 0 + 5
    # los nudos se derivan del valor de cualquier quipu (plantado, barajado o real) al usarlos; no se guardan en el quipu
    p = plantados.generar_todos(_spec(ensayos=2), _anfitriones())[0]
    assert plantados.nudos_locke(p.quipu.valor).shape == (p.quipu.n, 3)
