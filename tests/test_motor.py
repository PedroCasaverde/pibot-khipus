"""El motor: reproducibilidad, reintentos, partición, candado del preregistro y escalera de tamaños."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import RAIZ, necesita_datos, quipu_de
from quipu_lab import agregar, config, ejecutar, nulos, rutas

YAML_MINIMO = """
experimento: T-prueba
tipo: detector
ideas: [N0-02]
detector:
  nombre: cadena_ordenada
  parametros: {}
plantillas: [ficha_QU10001]
direccion: ambas
tolerancia: intervalo
nulo: {nombre: barajar_valores_vacios_fijos, modo: fijas, B: 100}
semilla: 7
corpus: oficial
quipus: {seleccion: primeros_n, n: 10}
tamano: minima
particion: {unidades_por_parte: 4}
ejecucion: {donde: local, procesos: 1}
metricas: [segundos_por_unidad]
compuerta: ninguna
prueba_tecnica: true
"""


def cfg_de(texto=YAML_MINIMO, **reemplazos):
    for a, b in reemplazos.items():
        texto = texto.replace(a, b)
    return config.desde_texto(texto)


# ---------------------------------------------------------------------------------------------------------
# Semillas
# ---------------------------------------------------------------------------------------------------------

def test_semilla_por_quipu_es_sha256_y_no_depende_de_la_parte():
    a = rutas.semilla_barajada(20261127, "QU0001", 5)
    assert a == rutas.semilla_barajada(20261127, "QU0001", 5)
    assert a != rutas.semilla_barajada(20261127, "QU0001", 6)
    assert a != rutas.semilla_barajada(20261127, "QU0002", 5)
    assert a != rutas.semilla_barajada(20261128, "QU0001", 5)
    import hashlib
    esperado = int.from_bytes(hashlib.sha256(b"20261127|QU0001|5").digest()[:8], "little")
    assert a == esperado


def test_el_nulo_conserva_multiconjunto_vacios_y_colores():
    q = quipu_de([400, None, 150, 150, None, 200, 7])
    q.color_canon[:] = [0, 1, 2, 2, 0, 3, 4]
    nulo = nulos.obtener("barajar_valores_vacios_fijos")
    from quipu_lab.aleatorio import SplitMix64
    for s in range(30):
        n = nulo.generar(q, SplitMix64(s))
        assert sorted(n.valor[~np.isnan(n.valor)]) == sorted(q.valor[~np.isnan(q.valor)])   # mismo multiconjunto
        assert (np.isnan(n.valor) == np.isnan(q.valor)).all()                               # vacíos en su sitio
        assert (n.vmax[np.isnan(n.valor)] == q.vmax[np.isnan(q.valor)]).all()               # con su rango
        assert (n.color_canon == q.color_canon).all()                                       # colores intactos
    # y cambia el orden en algunas semillas
    assert any((nulo.generar(q, SplitMix64(s)).valor != q.valor)[~np.isnan(q.valor)].any() for s in range(10))


# ---------------------------------------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------------------------------------

def test_el_motor_rechaza_campos_que_faltan_o_sobran():
    with pytest.raises(config.ErrorConfig, match="Faltan"):
        config.desde_texto(YAML_MINIMO.replace("semilla: 7\n", ""))
    with pytest.raises(config.ErrorConfig, match="no conoce"):
        config.desde_texto(YAML_MINIMO + "\nextra: 1\n")
    with pytest.raises(config.ErrorConfig):
        config.desde_texto(YAML_MINIMO.replace("modo: fijas", "modo: rapido"))
    with pytest.raises(config.ErrorConfig):
        config.desde_texto(YAML_MINIMO.replace("direccion: ambas", "direccion: izquierda"))


def test_preregistro_es_obligatorio_con_cualquier_seleccion_real():
    sin_tecnica = YAML_MINIMO.replace("prueba_tecnica: true\n", "")
    for sel in ("primeros_n", "elegibles", "todos", "lista"):
        extra = {"primeros_n": "{seleccion: primeros_n, n: 10}", "elegibles": "{seleccion: elegibles}",
                 "todos": "{seleccion: todos}", "lista": "{seleccion: lista, lista: [QU0001]}"}[sel]
        t = sin_tecnica.replace("{seleccion: primeros_n, n: 10}", extra)
        with pytest.raises(config.ErrorConfig, match="preregistro"):
            config.desde_texto(t)
        config.desde_texto(t + "\npreregistro: especificaciones/preregistro.yaml\n")  # con preregistro sí valida
    # y la prueba técnica no se puede usar para escapar con un tamaño grande ni con métricas de ranking
    with pytest.raises(config.ErrorConfig, match="prueba_tecnica"):
        config.desde_texto(YAML_MINIMO.replace("n: 10", "n: 50"))
    with pytest.raises(config.ErrorConfig, match="prueba_tecnica"):
        config.desde_texto(YAML_MINIMO.replace("metricas: [segundos_por_unidad]", "metricas: [p_valor]"))
    with pytest.raises(config.ErrorConfig, match="prueba_tecnica"):
        config.desde_texto(YAML_MINIMO.replace("tamano: minima", "tamano: mediana"))


def test_el_candado_del_preregistro_exige_git(tmp_path):
    """El archivo debe existir, estar en git y no tener cambios: si no, no se escribe el ranking real."""
    git = lambda *a: subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True)
    git("init", "-q")
    git("config", "user.email", "t@t")
    git("config", "user.name", "t")
    (tmp_path / "especificaciones").mkdir()
    pre = tmp_path / "especificaciones" / "preregistro.yaml"
    with pytest.raises(config.ErrorConfig, match="Falta"):
        config.verificar_preregistro("especificaciones/preregistro.yaml", tmp_path)
    pre.write_text("tolerancia: intervalo\n", encoding="utf-8")
    with pytest.raises(config.ErrorConfig, match="no está registrado"):
        config.verificar_preregistro("especificaciones/preregistro.yaml", tmp_path)
    git("add", "especificaciones/preregistro.yaml")
    git("commit", "-q", "-m", "preregistro")
    huella = config.verificar_preregistro("especificaciones/preregistro.yaml", tmp_path)
    assert huella == rutas.sha256_archivo(pre)
    pre.write_text("tolerancia: exacta\n", encoding="utf-8")
    with pytest.raises(config.ErrorConfig, match="cambios sin guardar"):
        config.verificar_preregistro("especificaciones/preregistro.yaml", tmp_path)


@necesita_datos
def test_el_motor_no_escribe_el_ranking_real_sin_preregistro(tmp_path):
    t = YAML_MINIMO.replace("prueba_tecnica: true\n", "") + "\npreregistro: especificaciones/preregistro_que_no_existe.yaml\n"
    with pytest.raises(config.ErrorConfig, match="Falta el preregistro"):
        ejecutar.ejecutar_parte(config.desde_texto(t), 0, tmp_path)
    assert not list(tmp_path.glob("puntajes/**/*.parquet"))


@necesita_datos
def test_escalera_de_tamanos(tmp_path):
    """`mediana` solo corre si la `minima` quedó completa; `completa` si lo está la `mediana`."""
    sin_tecnica = YAML_MINIMO.replace("prueba_tecnica: true\n", "").replace("n: 10", "n: 50").replace(
        "metricas: [segundos_por_unidad]", "metricas: [segundos_por_unidad]")
    mediana = config.desde_texto(sin_tecnica.replace("tamano: minima", "tamano: mediana") + "\npreregistro: x.yaml\n")
    with pytest.raises(ejecutar.ErrorEjecucion, match="primero tiene que estar"):
        ejecutar.verificar_escalera(mediana, tmp_path)
    (tmp_path / "experimentos").mkdir()
    (tmp_path / "experimentos" / "T-prueba-minima.json").write_text(json.dumps({"estado": "incompleto"}), encoding="utf-8")
    with pytest.raises(ejecutar.ErrorEjecucion):
        ejecutar.verificar_escalera(mediana, tmp_path)
    (tmp_path / "experimentos" / "T-prueba-minima.json").write_text(json.dumps({"estado": "completo"}), encoding="utf-8")
    ejecutar.verificar_escalera(mediana, tmp_path)


def test_tamano_recorta_la_corrida():
    c = cfg_de()
    assert c.B == 100 and c.n_quipus_tamano == 10
    c2 = cfg_de(**{"B: 100": "B: 20000"})
    assert c2.B == 100          # la mínima nunca pasa de 100 barajadas
    texto = YAML_MINIMO.replace("prueba_tecnica: true\n", "").replace("B: 100", "B: 20000")
    c3 = config.desde_texto(texto.replace("tamano: minima", "tamano: completa") + "\npreregistro: p.yaml\n")
    assert c3.B == 20000 and c3.n_quipus_tamano is None


# ---------------------------------------------------------------------------------------------------------
# Corridas
# ---------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def corpus_chico():
    from quipu_lab import datos
    if not rutas.SQLITE.exists():
        pytest.skip("no están los datos del reto")
    return datos.cargar_quipus()


def _correr(cfg, destino, corpus, partes=None):
    n = ejecutar.particionar(len(ejecutar.elegir_quipus(cfg, corpus)), cfg["particion"]["unidades_por_parte"])
    for i in (range(n) if partes is None else partes):
        ejecutar.ejecutar_parte(cfg, i, destino, corpus, verificar=False)
    return n


@necesita_datos
def test_misma_semilla_misma_huella(tmp_path, corpus_chico):
    cfg = cfg_de()
    _correr(cfg, tmp_path / "a", corpus_chico)
    _correr(cfg, tmp_path / "b", corpus_chico)
    ra = agregar.agregar(cfg, tmp_path / "a", corpus_chico)
    rb = agregar.agregar(cfg, tmp_path / "b", corpus_chico)
    assert ra["estado"] == "completo" and ra["huella_salida"] == rb["huella_salida"]
    # otra semilla da otra huella
    otra = cfg_de(**{"semilla: 7": "semilla: 8"})
    _correr(otra, tmp_path / "c", corpus_chico)
    assert agregar.agregar(otra, tmp_path / "c", corpus_chico)["huella_salida"] != ra["huella_salida"]


@necesita_datos
def test_la_huella_no_depende_de_como_se_parte(tmp_path, corpus_chico):
    """4 quipus por parte o 10 en una sola parte: mismos puntajes y mismas p, misma huella."""
    c4 = cfg_de()
    c10 = cfg_de(**{"unidades_por_parte: 4": "unidades_por_parte: 10"})
    assert _correr(c4, tmp_path / "p4", corpus_chico) == 3
    assert _correr(c10, tmp_path / "p10", corpus_chico) == 1
    assert agregar.agregar(c4, tmp_path / "p4", corpus_chico)["huella_salida"] == \
           agregar.agregar(c10, tmp_path / "p10", corpus_chico)["huella_salida"]


@necesita_datos
def test_reintento_forzado_no_duplica_ni_corrompe(tmp_path, corpus_chico):
    """Procesar dos veces la misma parte sobrescribe el archivo: ni filas dobles ni huella distinta."""
    cfg = cfg_de()
    _correr(cfg, tmp_path, corpus_chico)
    antes = agregar.agregar(cfg, tmp_path, corpus_chico)
    ruta = tmp_path / "puntajes" / cfg.id_experimento / "parte-1.parquet"
    contenido = pd.read_parquet(ruta)
    ejecutar.ejecutar_parte(cfg, 1, tmp_path, corpus_chico, verificar=False)   # el reintento de la parte 1
    ejecutar.ejecutar_parte(cfg, 1, tmp_path, corpus_chico, verificar=False)   # y otro más
    assert len(list(ruta.parent.glob("parte-*.parquet"))) == 3                 # no aparecen partes nuevas
    assert pd.read_parquet(ruta).equals(contenido)
    despues = agregar.agregar(cfg, tmp_path, corpus_chico)                     # claves sin repetir (si no, falla)
    assert despues["huella_salida"] == antes["huella_salida"]
    assert not list((tmp_path / "tmp").rglob("*.tmp"))                         # no quedan archivos a medias


@necesita_datos
def test_una_parte_que_falta_deja_el_experimento_incompleto(tmp_path, corpus_chico):
    cfg = cfg_de()
    _correr(cfg, tmp_path, corpus_chico, partes=[0, 2])
    assert agregar.agregar(cfg, tmp_path, corpus_chico)["estado"] == "incompleto"


@necesita_datos
def test_variable_de_batch_elige_la_parte(tmp_path, corpus_chico, monkeypatch):
    cfg = cfg_de()
    monkeypatch.setenv("AWS_BATCH_JOB_ARRAY_INDEX", "2")
    metas = ejecutar.ejecutar(cfg, None, tmp_path)
    assert [m["parte"] for m in metas] == [2]
    assert [p.name for p in (tmp_path / "puntajes" / cfg.id_experimento).glob("*.parquet")] == ["parte-2.parquet"]


@necesita_datos
def test_las_unidades_con_dos_fichas_se_tratan_por_separado(corpus_chico):
    """Cada ficha KH es una secuencia aparte, con su propia semilla (el texto de la semilla lleva la ficha)."""
    cuenta = ejecutar._contar_fichas(corpus_chico)
    dobles = sorted(c for c, n in cuenta.items() if n > 1)
    assert len(dobles) == 5
    multi = set(dobles)
    fichas = [q for q in corpus_chico if q.codigo_qu == dobles[0]]
    assert len(fichas) == 2 and fichas[0].unidad_id != fichas[1].unidad_id
    claves = {ejecutar.clave_semilla(q, multi) for q in fichas}
    assert len(claves) == 2                       # semillas distintas para cada ficha
    simple = next(q for q in corpus_chico if q.codigo_qu not in multi)
    assert ejecutar.clave_semilla(simple, multi) == simple.codigo_qu   # el texto de la semilla es el codigo_qu


@necesita_datos
def test_con_varios_procesos_da_lo_mismo(tmp_path, corpus_chico):
    uno = cfg_de(**{"unidades_por_parte: 4": "unidades_por_parte: 10"})
    dos = cfg_de(**{"unidades_por_parte: 4": "unidades_por_parte: 10", "procesos: 1": "procesos: 2"})
    _correr(uno, tmp_path / "u", corpus_chico)
    _correr(dos, tmp_path / "d", corpus_chico)
    assert agregar.agregar(uno, tmp_path / "u", corpus_chico)["huella_salida"] == \
           agregar.agregar(dos, tmp_path / "d", corpus_chico)["huella_salida"]


@necesita_datos
def test_besag_clifford_para_en_h_excedencias_y_es_reproducible(tmp_path, corpus_chico):
    t = YAML_MINIMO.replace("modo: fijas, B: 100", "modo: besag_clifford, B: 100, h: 5").replace(
        "unidades_por_parte: 4", "unidades_por_parte: 10")
    cfg = cfg_de(t)
    _correr(cfg, tmp_path / "a", corpus_chico)
    _correr(cfg, tmp_path / "b", corpus_chico)
    a = pd.read_parquet(tmp_path / "a" / "nulos" / cfg.id_experimento / "parte-0.parquet")
    b = pd.read_parquet(tmp_path / "b" / "nulos" / cfg.id_experimento / "parte-0.parquet")
    assert a.equals(b)
    prin = a[a["direccion"] == "mejor"]
    parados = prin[prin["parado_temprano"]]
    assert len(parados) > 0 and (parados["b_mayor_igual"] >= 5).all()
    assert (parados["b_hechas"] <= 100).all()
    # con parada temprana p = h / B' (Besag–Clifford)
    assert np.allclose(parados["p_valor"], 5 / parados["b_hechas"])
    # y B' (barajadas hechas) es el número hasta la quinta excedencia, no el de la tanda: se recalcula una unidad a mano
    from quipu_lab import detectores, plantillas
    fila = parados.iloc[0]
    q = next(x for x in corpus_chico if x.unidad_id == fila["unidad_id"])
    real = pd.read_parquet(tmp_path / "a" / "puntajes" / cfg.id_experimento / "parte-0.parquet")
    real = real[(real["unidad_id"] == q.unidad_id) & (real["direccion"] == "mejor")]["puntaje"].iloc[0]
    det = detectores.obtener("cadena_ordenada", {})
    sem = nulos.semillas_barajadas(cfg.semilla, q.codigo_qu, 0, 100)
    col = np.nanmax(det.puntuar_barajadas(q, plantillas.ficha_QU10001(), sem), axis=1)
    exced = np.flatnonzero(col >= real - 1e-12)
    assert fila["b_hechas"] == exced[4] + 1


@necesita_datos
def test_ningun_dato_del_reto_esta_en_git():
    r = subprocess.run(["git", "ls-files"], cwd=RAIZ, capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip("no es un repositorio git")
    prohibidos = [f for f in r.stdout.splitlines()
                  if f.startswith(("recursos/", "salidas/")) or f.endswith((".parquet", ".sqlite", ".zip"))]
    assert prohibidos == [], f"datos del reto o resultados dentro de git: {prohibidos[:5]}"


def test_sin_git_el_preregistro_se_acepta_solo_con_su_huella(tmp_path, monkeypatch):
    """Dentro del contenedor no hay git: la laptop pasa la huella esperada y el motor solo la compara con el archivo."""
    (tmp_path / "especificaciones").mkdir()
    pre = tmp_path / "especificaciones" / "preregistro.yaml"
    pre.write_text("tolerancia: intervalo\n", encoding="utf-8")
    monkeypatch.delenv("PREREGISTRO_SHA256", raising=False)
    with pytest.raises(config.ErrorConfig, match="Sin git"):
        config.verificar_preregistro("especificaciones/preregistro.yaml", tmp_path)
    monkeypatch.setenv("PREREGISTRO_SHA256", "0" * 64)
    with pytest.raises(config.ErrorConfig, match="Sin git"):
        config.verificar_preregistro("especificaciones/preregistro.yaml", tmp_path)
    monkeypatch.setenv("PREREGISTRO_SHA256", rutas.sha256_archivo(pre))
    assert config.verificar_preregistro("especificaciones/preregistro.yaml", tmp_path) == rutas.sha256_archivo(pre)


def test_version_del_codigo_en_el_contenedor(tmp_path, monkeypatch):
    monkeypatch.delenv("VERSION_CODIGO", raising=False)
    (tmp_path / "VERSION_CODIGO").write_text("abc123-sucio", encoding="utf-8")
    assert config.version_codigo(tmp_path) == "abc123-sucio"
    monkeypatch.setenv("VERSION_CODIGO", "z")
    assert config.version_codigo(tmp_path) == "z"


def test_los_datos_limpios_se_bajan_de_s3_si_no_estan(tmp_path, monkeypatch):
    """En AWS no hay SQLite: `leer_limpios` baja data/limpios/quipus_limpios.parquet del bucket (sin red: cliente falso)."""
    from quipu_lab import datos
    origen = tmp_path / "origen.parquet"
    pd.DataFrame({"a": [1, 2]}).to_parquet(origen)
    pedidos = []

    class ClienteFalso:
        def download_file(self, bucket, clave, destino):
            pedidos.append((bucket, clave))
            import shutil
            shutil.copy(origen, destino)

    import types, sys
    monkeypatch.setitem(sys.modules, "boto3", types.SimpleNamespace(client=lambda nombre: ClienteFalso()))
    monkeypatch.setenv("DATA_BUCKET", "hq26-datos-prueba")
    monkeypatch.setattr(rutas, "SQLITE", tmp_path / "no_existe.sqlite")
    df = datos._leer_tabla("quipus_limpios.parquet", tmp_path / "limpios")
    assert df["a"].tolist() == [1, 2]
    assert pedidos == [("hq26-datos-prueba", "data/limpios/quipus_limpios.parquet")]
    monkeypatch.delenv("DATA_BUCKET")
    with pytest.raises(FileNotFoundError):
        datos._leer_tabla("grupos_limpios.parquet", tmp_path / "otra")
