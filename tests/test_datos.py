"""Pruebas de la limpieza (E0): las cifras del LEEME, los vacíos y las tablas de grupos."""
import numpy as np
import pandas as pd
import pytest

from conftest import necesita_datos
from quipu_lab import datos, plantillas

pytestmark = necesita_datos


def test_cifras_del_leeme(limpios):
    c = datos.comprobar_cifras(limpios)  # lanza AssertionError si no coinciden
    assert c["cuerdas"] == 37526
    assert c["quipus_con_cuerdas"] == 582
    assert c["filas_completas"] == 24680
    assert c["elegibles"] == 445


def test_los_vacios_nunca_son_cero(limpios):
    sin_suma = limpios["estado_valor"] != "suma_de_valores_registrados"
    assert limpios.loc[sin_suma, "valor"].isna().all()
    assert not (limpios["valor"].dropna() == 0).any()
    # y el valor parcial nunca se usa como valor
    assert limpios.loc[sin_suma, "valor_min"].notna().all()


def test_intervalos_de_los_vacios(limpios):
    con = limpios["valor"].notna()
    assert (limpios.loc[con, "valor_min"] == limpios.loc[con, "valor"]).all()
    assert (limpios.loc[con, "valor_max"] == limpios.loc[con, "valor"]).all()
    sin = ~con
    assert (limpios.loc[sin, "valor_min"] <= limpios.loc[sin, "valor_max"]).all()
    nudos_cero = limpios["estado_valor"] == "sin_nudos_registrados"
    assert (limpios.loc[nudos_cero, "valor_min"] == 0).all()
    assert (limpios.loc[nudos_cero, "valor_max"] > 0).all()


def test_orden_consecutivo_por_ficha(limpios):
    for _, t in limpios.groupby(["codigo_qu", "codigo_kh"]):
        assert (t["orden"].to_numpy() == np.arange(len(t))).all()


def test_cuerda_uid_unico_y_unidades_con_dos_fichas(limpios):
    assert limpios["cuerda_uid"].is_unique
    fichas = limpios.groupby("codigo_qu")["codigo_kh"].nunique()
    assert (fichas > 1).sum() == 5            # las 5 unidades con dos fichas KH
    assert limpios.groupby(["codigo_qu", "codigo_kh"]).ngroups == 587


def test_duplicados_son_la_union_de_perfil_y_catalogo(limpios):
    assert len(datos.PARES_DUPLICADOS) == 8
    marcadas = set(limpios.loc[limpios["marca_duplicado"].notna(), "codigo_qu"])
    esperadas = {u for par in datos.PARES_DUPLICADOS for u in par}
    assert marcadas == esperadas
    # cada marca apunta al gemelo
    una = limpios[limpios["codigo_qu"] == "QU0048"]["marca_duplicado"].iloc[0]
    assert una == "QU0346"
    # fragmentos, lecturas invertidas y erratas
    assert set(limpios.loc[limpios["marca_fragmento"].notna(), "codigo_qu"]) == {"QU0129"}
    assert set(limpios.loc[limpios["marca_invertido"], "codigo_qu"]) == {"QU0118", "QU0458"}
    assert set(limpios.loc[limpios["errata_decimal"], "codigo_qu"]) == {"QU0313", "QU0457"}


def test_longitud_no_positiva_pasa_a_null(limpios):
    assert not (limpios["longitud_cm"].dropna() <= 0).any()
    marcadas = limpios["incidencias"].map(lambda x: "LONGITUD_NO_POSITIVA_A_NULO" in list(x))
    assert marcadas.sum() == 1778


def test_color_parcial_se_trata_como_color_que_falta(limpios):
    parcial = limpios["estado_color"] == "sin_codigo_completo"
    assert parcial.sum() == 36
    assert (limpios.loc[parcial, "color_canon_literal"] == -1).all()
    assert not limpios.loc[parcial, "borde_color"].any()


def test_tabla_de_grupos(limpios):
    g = datos.construir_grupos(limpios)
    assert g["codigo_qu"].nunique() == 581
    assert (g.groupby("codigo_qu").size() >= 2).sum() == 521
    # una fila por grupo y las cuerdas del grupo suman las de la tabla limpia (salvo las 103 sin grupo)
    assert g["n_cuerdas"].sum() == limpios["grupo_uid"].notna().sum()
    assert g.duplicated(["codigo_qu", "codigo_kh", "grupo_uid"]).sum() == 0
    # el orden de los grupos es el de aparición y el último no tiene siguiente
    ult = g.groupby(["codigo_qu", "codigo_kh"]).tail(1)
    assert ult["espacio_hasta_siguiente_cm"].isna().all()
    assert (g["orden_primera"] <= g["orden_ultima"]).all()
    # las columnas que pide la etapa están en la tabla de cuerdas
    for c in ("grupo_uid", "grupo_ordinal", "grupo_inicio_cm", "longitud_cm"):
        assert c in limpios.columns


def test_quipus_para_el_motor(corpus):
    assert len(corpus) == 587
    q = corpus[0]
    assert q.valor.shape == q.vmin.shape == q.vmax.shape
    assert len(q.frontera_color) == q.n + 1 and q.frontera_color[0] and q.frontera_color[-1]
    assert sum(1 for q in corpus if q.elegible and q.codigo_qu) >= 445


def test_forma_canonica_de_colores_de_la_ficha():
    f = plantillas.ficha_QU10001()
    esperado = [0, 1, 2, 2, 0, 0, 3, 3, 3, 3, 0, 0, 3, 0, 0, 0, 0, 3, 0, 0, 0, 4, 5, 5, 0, 1]
    assert f.secuencia_canonica_colores() == esperado


def test_forma_canonica_no_cambia_al_renombrar():
    a = ["W", "W:KB", "KB", "KB", "W", "AB"]
    renombres = {"W": "X1", "W:KB": "Z", "KB": "Q", "AB": "R"}
    b = [renombres[c] for c in a]
    assert datos.canonicos_colores(a) == datos.canonicos_colores(b)


def test_regla_simetrica_de_compuestos():
    assert datos.canonicos_colores(["W:KB", "KB:W"], "literal") == [0, 1]
    assert datos.canonicos_colores(["W:KB", "KB:W"], "simetrico") == [0, 0]
    assert datos.canonicos_colores(["W", None, "W"]) == [0, -1, 0]


def test_la_cuerda_sin_nudos_no_es_un_cero_en_la_ficha_ni_en_el_corpus(limpios):
    # 12.628 cuerdas sin nudos registrados: valor null, no 0
    n = (limpios["estado_valor"] == "sin_nudos_registrados").sum()
    assert n == 12628
    assert limpios.loc[limpios["estado_valor"] == "sin_nudos_registrados", "valor"].isna().all()
