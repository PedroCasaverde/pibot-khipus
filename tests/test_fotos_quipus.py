"""Fotos reales de los quipus (herramientas/fotos_quipus.py): reglas de emparejamiento y esquema del índice.

Las reglas se prueban sin datos y con números de inventario y códigos inventados (mismo formato que los reales).
El índice (demo/datos/datos-fotos.json) y las fotos no van a git: si no están, esas pruebas se saltan.
"""
import json
import re
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "herramientas"))

import fotos_quipus as fq  # noqa: E402

INDICE_JSON = RAIZ / "demo" / "datos" / "datos-fotos.json"
INDICE_JS = RAIZ / "demo" / "datos" / "datos-fotos.js"
hay_indice = pytest.mark.skipif(not INDICE_JSON.exists(), reason="no está demo/datos/datos-fotos.json (no va a git)")


# --- reglas (sin datos) -------------------------------------------------------------------------------------------

def test_licencias_se_nombran_y_solo_pasan_las_que_dejan_mostrar_con_credito():
    assert fq.licencia_corta("http://creativecommons.org/licenses/by-nc-sa/4.0/") == "CC BY-NC-SA 4.0"
    assert fq.licencia_corta("http://creativecommons.org/licenses/by-nc-sa/3.0/de/") == "CC BY-NC-SA 3.0 DE"
    assert fq.licencia_corta("http://creativecommons.org/publicdomain/zero/1.0/") == "CC0 1.0"
    assert fq.licencia_corta("CC0") == "CC0 1.0"
    assert fq.licencia_corta("http://rightsstatements.org/vocab/InC/1.0/") is None
    assert fq.licencia_corta("") is None and fq.licencia_corta(None) is None
    for ok in ("CC0 1.0", "CC BY 4.0", "CC BY-SA 4.0", "CC BY-NC 4.0", "CC BY-NC-SA 4.0", "CC BY-NC-SA 3.0 DE",
               "CC BY-NC-ND 4.0", "Dominio público (PDM 1.0)"):
        assert fq.se_puede_mostrar(ok), ok
    for no in (None, "", "Todos los derechos reservados", "InC"):
        assert not fq.se_puede_mostrar(no), no


def test_numeros_de_berlin_sin_la_parte_entre_parentesis():
    assert fq.numeros_berlin("V A 12345") == fq.numeros_berlin("VA12345") == {"VA12345"}
    assert fq.numeros_berlin("VA12345(A)") == {"VA12345"}          # (A) = parte del quipu, no del número del museo
    assert fq.numeros_berlin("VA12345A") == fq.numeros_berlin("V A 12345 a") == {"VA12345A"}
    assert fq.numeros_berlin("V A 12345 j") == {"VA12345J"}
    assert fq.numeros_berlin("kat.nr. VA.012345.") == {"VA12345"}
    assert fq.numeros_berlin("VA12345a & VA12345b") == {"VA12345A", "VA12345B"}
    assert fq.numeros_berlin("VA12345a(B)") == {"VA12345A"}
    assert fq.numeros_berlin("n/a") == set()
    assert fq.formato_va("VA12345") == "V A 12345" and fq.formato_va("VA12345A") == "V A 12345 a"


def test_numeros_de_gotemburgo_con_el_anio_abreviado():
    assert fq.numero_gotemburgo("1937.12.45") == fq.numero_gotemburgo("1937.12.0045") == "1937.12.0045"
    assert fq.numero_gotemburgo("31.5.7.b") == fq.numero_gotemburgo("1931.05.0007b") == "1931.05.0007b"
    assert fq.numero_gotemburgo("33.8.2") == "1933.08.0002"
    assert fq.numero_gotemburgo("009999") is None                   # número de una foto, no de un objeto
    assert fq.numero_gotemburgo("1937.12.0045") != fq.numero_gotemburgo("1937.12.0046")


def test_otros_museos_y_numeros():
    assert fq.familia_museo("Ethnologisches Museum") == "berlin"
    assert fq.familia_museo("Museum für Völkerkunde (Ethnologische Museum), Berlin, Germany") == "berlin"
    assert fq.familia_museo("Världskulturmuseet") == fq.familia_museo("Museum of World Culture, Goteborg, Sweden") == "goteborg"
    assert fq.familia_museo("Peabody Museum of Archaeology and Ethnology") is None
    assert fq.familia_museo("Museo Regional de Ica Adolfo Bermúdez Jenkins") is None
    assert fq.numeros("nmnh", "A123456-0") == fq.numeros("nmnh", "123456") == {"123456"}
    assert fq.numeros("nmai", "99/1234") == {"99/1234"}
    assert fq.numeros("linden", "012345") == fq.numeros("linden", "12345") == {"12345"}
    assert fq.numeros("linden", "M 12345") == {"M12345"}
    assert fq.numeros("cleveland", "1999.123") == {"1999.123"}


def test_cuantos_quipus_comparten_un_numero_de_museo():
    assert fq.unidades_que_comparten({"KH9001"}) == 1
    assert fq.unidades_que_comparten({"KH9001", "KH9001A", "KH9001B", "KH9001C", "KH9001D"}) == 4
    assert fq.unidades_que_comparten({"KH9001", "KH9002", "KH9003", "KH9004"}) == 4


def test_la_ficha_de_catalogo_no_cuenta_como_foto_del_quipu():
    for no in ("Karteikarte (VS)", "Karteikarte (RS)", "Zeichnung"):
        assert fq.RE_NO_ES_EL_OBJETO.search(no), no
    for si in ("Khipu", "Draufsicht", "Knotenschnur, quipu oder khipu"):
        assert not fq.RE_NO_ES_EL_OBJETO.search(si), si


def test_nombre_de_archivo():
    assert fq.archivo_foto("QU0999", 1) == "QU0999-1.webp"
    assert fq.archivo_foto("KT999", 2) == "KT999-2.webp"
    assert fq.fotografo("Fotograf*in: Erika Muster") == "Erika Muster"
    assert fq.fotografo("Fotograf*in: unbekannt") is None


# --- índice generado (fuera de git) -------------------------------------------------------------------------------

def _indice():
    return json.loads(INDICE_JSON.read_text(encoding="utf-8"))


@hay_indice
def test_indice_tiene_el_esquema_exacto_y_ninguna_foto_sin_credito_ni_licencia():
    d = _indice()
    assert set(d) == {"DATOS_FOTOS", "DATOS_FOTOS_ENLACES"}
    fotos, enlaces = d["DATOS_FOTOS"], d["DATOS_FOTOS_ENLACES"]
    assert not set(fotos) & set(enlaces), "un quipu con foto no lleva además el enlace sin foto"
    for uid, lista in fotos.items():
        assert re.fullmatch(r"(QU\d{4}/KH\d{4}|KFG-[A-Z]{2}\d{3,4}[A-D]?/[A-Z]{2}\d{3,4}[A-D]?)", uid), uid
        assert 1 <= len(lista) <= fq.MAX_FOTOS, uid
        for f in lista:
            assert tuple(f) == fq.CLAVES_FOTO, (uid, list(f))
            for k in ("titulo", "credito", "licencia", "fuente_url"):
                assert isinstance(f[k], str) and f[k].strip(), (uid, k)
            assert fq.se_puede_mostrar(f["licencia"]), (uid, f["licencia"])
            assert f["fuente_url"].startswith(("https://", "http://")), (uid, f["fuente_url"])
            assert re.fullmatch(r"fotos/[A-Za-z0-9-]+-[1-3]\.webp", f["archivo"]), f["archivo"]
            assert isinstance(f["ancho"], int) and isinstance(f["alto"], int)
            assert 0 < max(f["ancho"], f["alto"]) <= fq.LADO_MAX, (uid, f["ancho"], f["alto"])
    for uid, url in enlaces.items():
        assert isinstance(url, str) and url.startswith(("https://", "http://")), (uid, url)


@hay_indice
def test_cada_foto_existe_con_su_tamano_y_no_hay_fotos_sueltas():
    Image = pytest.importorskip("PIL.Image")
    fotos = _indice()["DATOS_FOTOS"]
    en_indice = set()
    for lista in fotos.values():
        for f in lista:
            ruta = RAIZ / "demo" / f["archivo"]
            assert ruta.exists(), f["archivo"]
            with Image.open(ruta) as im:
                assert im.format == "WEBP" and im.size == (f["ancho"], f["alto"]), f["archivo"]
                assert max(im.size) <= fq.LADO_MAX, f["archivo"]
            en_indice.add(ruta.name)
    sueltas = {p.name for p in (RAIZ / "demo" / "fotos").glob("*.webp")} - en_indice
    assert not sueltas, f"fotos sin crédito en el índice: {sorted(sueltas)[:5]}"


@hay_indice
def test_el_js_dice_lo_mismo_que_el_json():
    d = _indice()
    texto = INDICE_JS.read_text(encoding="utf-8")
    m1 = re.search(r"^window\.DATOS_FOTOS = (.*);$", texto, re.M)
    m2 = re.search(r"^window\.DATOS_FOTOS_ENLACES = (.*);$", texto, re.M)
    assert m1 and m2
    assert json.loads(m1.group(1)) == d["DATOS_FOTOS"]
    assert json.loads(m2.group(1)) == d["DATOS_FOTOS_ENLACES"]
