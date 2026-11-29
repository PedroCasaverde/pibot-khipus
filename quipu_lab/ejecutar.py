"""Motor de experimentos: lee un YAML, procesa su parte de los quipus y escribe sus tablas en Parquet.

Uso (en la laptop):

    python -m quipu_lab.ejecutar configs/E1-N0-02-cadena-v1.yaml
    python -m quipu_lab.ejecutar configs/E1-N0-02-cadena-v1.yaml --parte 3 --tamano mediana

En AWS Batch, si existe `AWS_BATCH_JOB_ARRAY_INDEX`, el trabajo procesa **solo su parte**. Cada parte escribe sus
archivos con **nombre fijo**: `<salidas>/<tabla>/<id_experimento>/parte-<índice>.parquet` (en S3,
`s3://<bucket>/results/<tabla>/<id_experimento>/parte-<índice>.parquet`). Se escriben primero en una carpeta
`tmp/` y después se mueven a su lugar, así un reintento de Batch sobrescribe la parte entera: no se duplica ni
queda a medias.

Reproducibilidad: la semilla de cada barajada es SHA-256(semilla, codigo_qu, b), de modo que el resultado de un quipu
no depende de qué parte lo procesó ni del orden. Con `PROCESOS` > 1 se lanzan varios procesos dentro de la parte.
"""
from __future__ import annotations

import inspect

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from . import config as cfgmod
from . import datos, detectores, esquemas, nulos, plantados as plantadosmod, plantillas, rutas
from .aleatorio import SplitMix64  # noqa: F401  (se importa para que numba compile al cargar el módulo)

TAM_CHUNK_BC = 64  # barajadas por tanda en Besag–Clifford
DESV_MIN = 1e-9    # por debajo de esto la desviación nula cuenta como 0 (quipu no evaluable)


class ErrorEjecucion(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------------------
# Unidades y partición
# ---------------------------------------------------------------------------------------------------------

def clave_semilla(q: datos.Quipu, multificha: set[str]) -> str:
    """Texto que entra al SHA-256 de la semilla: `codigo_qu` (o `codigo_qu/codigo_kh` en las unidades con dos fichas)."""
    return q.unidad_id if q.codigo_qu in multificha else q.codigo_qu


def elegir_quipus(cfg: cfgmod.Config, corpus: list[datos.Quipu]) -> list[datos.Quipu]:
    """Los quipus reales que puntúa la corrida, ya recortados por el tamaño."""
    sel = cfg["quipus"]["seleccion"]
    ordenados = sorted(corpus, key=lambda q: (q.codigo_qu, q.codigo_kh))
    if sel == "ninguno":
        return []
    if sel == "elegibles":
        res = [q for q in ordenados if q.elegible]
    elif sel == "todos":
        res = ordenados
    elif sel == "lista":
        pedidos = set(cfg["quipus"]["lista"])
        res = [q for q in ordenados if q.codigo_qu in pedidos]
        faltan = pedidos - {q.codigo_qu for q in res}
        if faltan:
            raise ErrorEjecucion(f"quipus.lista tiene códigos que no existen en el corpus: {sorted(faltan)}")
    else:  # primeros_n
        res = [q for q in ordenados if q.elegible][: int(cfg["quipus"]["n"])]
    tope = cfg.n_quipus_tamano
    return res[:tope] if tope is not None else res


def opciones_plantados(cfg: cfgmod.Config) -> dict:
    """Qué parte de los ensayos corre este tamaño. Los ensayos guardados son siempre los mismos; el tamaño solo elige
    cuántos y cuáles se puntúan (REGLAS §3: mínima = un puñado, mediana = 50 por combinación, completa = todos)."""
    p = cfg["plantados"]
    sub = p.get("subconjunto") or {}
    o = {"tipos": list(sub.get("tipos", p["tipos"])), "niveles": [float(x) for x in sub.get("niveles_ruido", p["niveles_ruido"])],
         "plantillas": list(sub.get("plantillas_origen", p["plantillas_origen"])),
         "max_numero": int(sub.get("ensayos", p["ensayos"])), "fondo_n": None if p["fondo"] else 0,
         "controles": int(p["controles"]), "hacia": dict(p.get("senuelos_hacia") or {}),
         "senuelos_origen": bool(p.get("senuelos_origen")) and not sub.get("sin_senuelos_origen"), "origen_n": int((p.get("senuelos_origen") or {}).get("n", 0))}
    t = cfg["tamano"]
    if t == "minima":
        o.update(tipos=[x for x in o["tipos"] if x in ("copia", "homologo")] or o["tipos"][:1],
                 niveles=[x for x in o["niveles"] if x in (0.0, 0.2)] or o["niveles"][:1], plantillas=o["plantillas"][:1],
                 max_numero=min(o["max_numero"], 10), fondo_n=30 if p["fondo"] else 0, controles=min(o["controles"], 30),
                 origen_n=min(o["origen_n"], 3))
        if o["hacia"]:
            o["hacia"].update(n=min(int(o["hacia"]["n"]), 3), ensayos=min(int(o["hacia"]["ensayos"]), 5))
    elif t == "mediana":
        o.update(max_numero=min(o["max_numero"], 50), controles=min(o["controles"], 200), origen_n=min(o["origen_n"], 10))
        if o["hacia"]:
            o["hacia"].update(n=min(int(o["hacia"]["n"]), 10), ensayos=min(int(o["hacia"]["ensayos"]), 20))
    return o


def unidades_calibracion(cfg: cfgmod.Config, corpus: list[datos.Quipu]) -> list[dict]:
    """Las unidades de una corrida de calibración (tipo `plantados`), en orden fijo, cada una con la clase, el ensayo y
    las plantillas con que se puntúa:

    * `plantado`: un Huánuco plantado, puntuado con la plantilla de la que salió (y con señuelos, en el subconjunto de
      la prueba de especificidad);
    * `senuelo`: un plantado hecho con una plantilla señuelo, puntuado con las plantillas reales (debe puntuar bajo);
    * `fondo`: los quipus elegibles, barajados una vez, contra los que se ordena cada plantado (§2bis.2);
    * `barajado`: quipus de control para la FPR y la calibración de p (id `B-0-k`).
    """
    spec = cfg["plantados"]
    o = opciones_plantados(cfg)
    esp = plantadosmod.spec_ensayos(spec)
    pool = corpus if cfg["corpus"] == "oficial" else datos.cargar_quipus("oficial")
    ensayos = plantadosmod.cargar_o_crear(esp, pool)
    sem = int(spec["semilla_ensayos"])
    reales = list(spec["plantillas_origen"])
    # Con qué nulo se fabrican el fondo y los controles (O2/TV-05). Por defecto N1-01, como en la O1; para comparar nulos se pide
    # `plantados.nulo_fondo` / `plantados.nulo_controles` (los ensayos plantados no cambian: no entran en su huella).
    nulo_fondo = nulos.obtener(spec.get("nulo_fondo") or nulos.NULO_BASE)
    nulo_ctrl = nulos.obtener(spec.get("nulo_controles") or nulos.NULO_BASE)
    plan = {e["id_ensayo"]: e for e in plantadosmod.plan_ensayos(esp)}
    unidades: list[dict] = []
    for p in ensayos:
        e = plan[p.id_ensayo]
        if p.plantilla.startswith("senuelo_"):
            if o["senuelos_origen"] and int(p.plantilla.split("_")[1]) < o["origen_n"]:
                unidades.append({"q": p.quipu, "clase": "senuelo", "id_ensayo": p.id_ensayo, "clave": p.unidad_id,
                                 "plantillas": reales})
            continue
        if p.tipo not in o["tipos"] or p.nivel_ruido not in o["niveles"] or p.plantilla not in o["plantillas"] \
                or e["numero"] >= o["max_numero"]:
            continue
        pls = [p.plantilla]
        h = o["hacia"]
        if h and p.tipo == "homologo" and abs(p.nivel_ruido - float(h["ruido"])) < 1e-9 and e["numero"] < int(h["ensayos"]):
            pls += [f"senuelo_{k}" for k in range(int(h["n"]))]
        unidades.append({"q": p.quipu, "clase": "plantado", "id_ensayo": p.id_ensayo, "clave": p.unidad_id, "plantillas": pls})
    elegibles = sorted([q for q in corpus if q.elegible], key=lambda q: q.unidad_id)
    if o["fondo_n"] != 0:
        for q in elegibles[: o["fondo_n"]]:
            qb = nulo_fondo.generar(q, SplitMix64(rutas.semilla_para(sem, "fondo", q.unidad_id)))
            unidades.append({"q": replace(qb, unidad_id=f"F-{q.unidad_id}"), "clase": "fondo", "id_ensayo": 0,
                             "clave": f"F-{q.unidad_id}", "plantillas": reales})
    for k in range(o["controles"]):
        rng = SplitMix64(rutas.semilla_para(sem, "control", k))
        q = elegibles[rng.entero(len(elegibles))]
        qb = nulo_ctrl.generar(q, SplitMix64(rng.siguiente()))
        unidades.append({"q": replace(qb, unidad_id=f"B-0-{k}"), "clase": "barajado", "id_ensayo": 0, "clave": f"B-0-{k}",
                         "plantillas": reales})
    return unidades


def longitudes_controles(cfg: cfgmod.Config, corpus: list[datos.Quipu]) -> dict[str, int]:
    """Largo (en cuerdas) del anfitrión de cada barajado de control `B-0-k`. Sirve para la prueba de que z no depende del
    largo del quipu (N0-11)."""
    sem = int(cfg["plantados"]["semilla_ensayos"])
    elegibles = sorted([q for q in corpus if q.elegible], key=lambda q: q.unidad_id)
    return {f"B-0-{k}": elegibles[SplitMix64(rutas.semilla_para(sem, "control", k)).entero(len(elegibles))].n
            for k in range(opciones_plantados(cfg)["controles"])}


def plantillas_de(cfg: cfgmod.Config) -> list[plantillas.Plantilla]:
    res = []
    for nombre in cfg["plantillas"]:
        if nombre == "senuelos":
            res.extend(plantillas.senuelos(50))
        else:
            res.append(plantillas.obtener(nombre))
    return res


def direcciones_de(cfg: cfgmod.Config) -> list[str]:
    return ["directa", "invertida", "mejor"] if cfg["direccion"] == "ambas" else ["directa"]


def particionar(n_unidades: int, por_parte: int) -> int:
    return max(1, -(-n_unidades // por_parte))


# ---------------------------------------------------------------------------------------------------------
# Trabajo por unidad
# ---------------------------------------------------------------------------------------------------------

_CACHE: dict = {}


def _construir_detector(cfg_d: dict):
    det = cfg_d["detector"]
    return detectores.obtener(det["nombre"], det.get("parametros") or {}, tolerancia=cfg_d["tolerancia"],
                              tolerancia_pct=cfg_d["tolerancia_pct"])


def _redondear(x):
    """Redondea a 12 cifras significativas los decimales de la evidencia, igual que la huella de las tablas."""
    if isinstance(x, float):
        return float(f"{x:.12g}")
    if isinstance(x, dict):
        return {k: _redondear(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_redondear(v) for v in x]
    return x


def _evidencia_json(ev: list[dict]) -> str:
    return rutas.json_compacto(_redondear(ev))


def _barajadas(det, q, pl, sem, nombre_nulo: str):
    """Llama a `puntuar_barajadas` con el nulo de la configuración. Los detectores que reciben el nombre del nulo como cuarto
    argumento (los de sumas) lo usan; los que fijan su nulo con un parámetro propio (`nulo_barajadas` en los de bordes, la
    estructura de grupos, etc.) no lo reciben y usan el suyo. Sin esta distinción, un nulo distinto del base daba un error de
    argumentos en esos detectores (se vio al juntar las ramas O2 y O3)."""
    if nombre_nulo == nulos.NULO_BASE:
        return det.puntuar_barajadas(q, pl, sem)
    if "nulo" in inspect.signature(det.puntuar_barajadas).parameters:
        return det.puntuar_barajadas(q, pl, sem, nombre_nulo)
    return det.puntuar_barajadas(q, pl, sem)


def procesar_unidad(args: tuple) -> dict:
    """Puntúa una unidad con cada plantilla y la baraja B veces. Devuelve filas de `puntajes` y `nulos` y, en
    modo `fijas`, el vector de z de las barajadas para el maxT.

    `args` = (cfg_d, id_experimento, quipu, clave_semilla, B, nombres_plantillas, clase_unidad, id_ensayo).
    """
    cfg_d, id_exp, q, clave, B, nombres_plantillas, clase, id_ensayo = args
    det = _CACHE.get(("det", id_exp))
    if det is None:
        det = _construir_detector(cfg_d)
        _CACHE[("det", id_exp)] = det
    direcciones = ["directa", "invertida", "mejor"] if cfg_d["direccion"] == "ambas" else ["directa"]
    nu = cfg_d["nulo"]
    modo, h = nu["modo"], int(nu.get("h", 10))
    sem_raiz = int(cfg_d["semilla"])
    t0 = time.perf_counter()
    filas_p, filas_n, zs = [], [], []
    for nombre in nombres_plantillas:
        pl = _CACHE.get(("pl", nombre))
        if pl is None:
            pl = plantillas.obtener(nombre)
            _CACHE[("pl", nombre)] = pl
        # --- puntaje real -------------------------------------------------------------------------------
        res = {"directa": det.puntuar(q, pl, "directa")}
        if "mejor" in direcciones:
            res["invertida"] = det.puntuar(q, pl, "invertida")
            vals = [(r.puntaje, d) for d, r in res.items() if r.puntaje is not None]
            res["mejor"] = replace(res[max(vals)[1]], direccion="mejor") if vals else replace(res["directa"], direccion="mejor")
        evaluable = res["directa"].evaluable
        # --- barajadas ------------------------------------------------------------------------------------
        mat = None
        b_hechas = 0
        parado = False
        if evaluable and B > 0:
            principal = "mejor" if "mejor" in direcciones else "directa"
            real_p = res[principal].puntaje
            partes = []
            ge = 0
            b_hechas = 0
            while b_hechas < B:
                hasta = min(b_hechas + (TAM_CHUNK_BC if modo == "besag_clifford" else B), B)
                sem = nulos.semillas_barajadas(sem_raiz, clave, b_hechas, hasta)
                m = _barajadas(det, q, pl, sem, nu["nombre"])
                if modo == "besag_clifford":
                    col = np.nanmax(m, axis=1) if principal == "mejor" else m[:, 0]
                    exced = np.cumsum(col >= real_p - 1e-12) + ge
                    if exced[-1] >= h:
                        corte = int(np.argmax(exced >= h)) + 1  # se para en la barajada que alcanza h excedencias
                        partes.append(m[:corte])
                        b_hechas += corte
                        parado = True
                        break
                    ge = int(exced[-1])
                partes.append(m)
                b_hechas = hasta
            mat = np.vstack(partes)
            b_hechas = len(mat)
        for d in direcciones:
            r = res[d]
            filas_p.append({
                "id_ensayo": id_ensayo, "unidad_id": q.unidad_id, "clase_unidad": clase, "es_plantado": clase == "plantado",
                "idea_id": det.idea_id, "plantilla": nombre, "direccion": d,
                "puntaje": r.puntaje, "evaluable": r.evaluable, "exacto": r.exacto,
                "n_vacios_en_bloques": r.n_vacios_en_bloques, "evidencia_json": _evidencia_json(r.evidencia)})
            fila_n = {"id_ensayo": id_ensayo, "unidad_id": q.unidad_id, "clase_unidad": clase, "idea_id": det.idea_id,
                      "plantilla": nombre, "direccion": d, "nulo": nu["nombre"], "modo": modo,
                      "semilla_base": rutas.semilla_barajada(sem_raiz, clave, 0) & ((1 << 63) - 1),
                      "b_hechas": 0, "b_mayor_igual": 0, "b_mayor": 0, "p_aleatorio": None, "media_nula": None, "desv_nula": None, "z": None,
                      "p_valor": 1.0, "parado_temprano": False}
            if mat is not None and r.puntaje is not None:
                if d == "mejor":
                    nulos_d = np.nanmax(mat, axis=1)
                else:
                    nulos_d = mat[:, 0 if d == "directa" else 1]
                ge = int(np.sum(nulos_d >= r.puntaje - 1e-12))
                gt = int(np.sum(nulos_d > r.puntaje + 1e-12))
                media = float(np.mean(nulos_d))
                desv = float(np.std(nulos_d, ddof=1)) if len(nulos_d) > 1 else 0.0
                if desv < DESV_MIN:   # una desviación de 1e-16 es ruido de redondeo, no variación: el quipu no es evaluable
                    desv = 0.0
                principal = "mejor" if "mejor" in direcciones else "directa"
                if modo == "besag_clifford" and parado and d == principal:
                    p = h / b_hechas
                else:
                    p = (ge + 1) / (b_hechas + 1)
                # valor p aleatorizado: con empates (el puntaje real igual a muchos barajados), p = (b_mayor + U·(b_igual + 1)) / (B + 1)
                # con U uniforme fijo por unidad sale uniforme si no hay estructura (el p conservador no lo es). Solo con B fijo.
                p_alea = None
                if modo == "fijas":
                    u = SplitMix64(rutas.semilla_para(sem_raiz, "p_aleatorio", clave, nombre, d)).uniforme()
                    p_alea = float((gt + u * (ge - gt + 1)) / (b_hechas + 1))
                fila_n.update({"b_hechas": int(b_hechas), "b_mayor_igual": ge, "b_mayor": gt, "p_aleatorio": p_alea,
                               "media_nula": media, "desv_nula": desv,
                               "z": (((r.puntaje - media) / desv) if desv > 0
                                     else (float("inf") if r.puntaje > media + 1e-9 else None)), "p_valor": float(p),
                               "parado_temprano": bool(parado)})
                # el maxT solo toma el máximo sobre los quipus que luego corrige (los elegibles del corpus real)
                if d == principal and modo == "fijas" and desv > 0 and q.elegible and clase == "real":
                    zs.append((nombre, ((nulos_d - media) / desv).astype(np.float64)))
            filas_n.append(fila_n)
    return {"puntajes": filas_p, "nulos": filas_n, "z_nulos": zs, "unidad_id": q.unidad_id, "idea_id": det.idea_id,
            "cpu": time.perf_counter() - t0, "clase": clase}


def calentar(cfg_d: dict, id_exp: str, q: datos.Quipu, nombre_plantilla: str) -> float:
    """Hace una pasada mínima para que numba cargue (o compile) sus funciones antes de medir el tiempo por unidad.
    Devuelve los segundos de CPU que tardó. Así `segundos_por_unidad` no incluye el arranque."""
    t0 = time.perf_counter()
    det = _construir_detector(cfg_d)
    _CACHE[("det", id_exp)] = det
    pl = plantillas.obtener(nombre_plantilla)
    _CACHE[("pl", nombre_plantilla)] = pl
    det.puntuar(q, pl, "directa")
    det.puntuar_barajadas(q, pl, nulos.semillas_barajadas(0, "calentamiento", 0, 2))
    return time.perf_counter() - t0


def _calentar_proceso(cfg_d, id_exp, q, nombre_plantilla):  # para el initializer de ProcessPoolExecutor
    calentar(cfg_d, id_exp, q, nombre_plantilla)


# ---------------------------------------------------------------------------------------------------------
# Salida: local o S3, con nombre fijo por parte
# ---------------------------------------------------------------------------------------------------------

class Salida:
    """Escribe las partes. En local: `<salidas>/<tabla>/<id>/parte-<i>.parquet`, pasando por `<salidas>/tmp/`."""

    def __init__(self, donde: str, salidas: Path | None = None):
        self.donde = donde
        self.salidas = Path(salidas or rutas.SALIDAS)
        self.bucket = os.environ.get("DATA_BUCKET") if donde != "local" else None
        if donde != "local" and not self.bucket:
            raise ErrorEjecucion("ejecucion.donde ≠ local exige la variable DATA_BUCKET")

    def ruta_local(self, tabla: str, id_exp: str, indice: int, ext: str = "parquet") -> Path:
        return self.salidas / tabla / id_exp / f"parte-{indice}.{ext}"

    def escribir(self, tabla: str, id_exp: str, indice: int, contenido, ext: str = "parquet") -> None:
        """`contenido` es una tabla pyarrow (parquet) o un texto (json)."""
        tmp_dir = self.salidas / "tmp" / id_exp
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp = tmp_dir / f"{tabla}-parte-{indice}.{ext}.tmp"
        if ext == "parquet":
            pq.write_table(contenido, tmp, compression="zstd")
        else:
            tmp.write_text(contenido, encoding="utf-8")
        if self.donde == "local":
            destino = self.ruta_local(tabla, id_exp, indice, ext)
            destino.parent.mkdir(parents=True, exist_ok=True)
            os.replace(tmp, destino)  # reemplazo atómico: un reintento sobrescribe entera la parte
        else:
            import boto3
            clave_tmp = f"tmp/{id_exp}/{tabla}-parte-{indice}.{ext}"
            clave = f"results/{tabla}/{id_exp}/parte-{indice}.{ext}"
            s3 = boto3.client("s3")
            s3.upload_file(str(tmp), self.bucket, clave_tmp)
            s3.copy_object(Bucket=self.bucket, CopySource={"Bucket": self.bucket, "Key": clave_tmp}, Key=clave)
            tmp.unlink()


# ---------------------------------------------------------------------------------------------------------
# Una parte completa
# ---------------------------------------------------------------------------------------------------------

def verificar_escalera(cfg: cfgmod.Config, salidas: Path) -> None:
    """Solo se corre `mediana` si la `minima` del mismo experimento quedó `completo`, y `completa` si lo está la `mediana`."""
    previo = {"mediana": "minima", "completa": "mediana"}.get(cfg["tamano"])
    if previo is None or cfg.prueba_tecnica:
        return
    ruta = salidas / "experimentos" / f"{cfg['experimento']}-{previo}.json"
    if not ruta.exists() or json.loads(ruta.read_text(encoding="utf-8")).get("estado") != "completo":
        raise ErrorEjecucion(f"Para correr {cfg['tamano']} primero tiene que estar `completo` el tamaño {previo} "
                             f"de {cfg['experimento']} (REGLAS.md §3: escalar en tres tamaños)")
    if cfg["tamano"] == "completa" and cfgmod.version_codigo().endswith("-sucio"):
        raise ErrorEjecucion("El tamaño completa no se corre con cambios sin guardar en git (la versión del código "
                             "terminaría en -sucio)")


def ejecutar_parte(cfg: cfgmod.Config, indice: int, salidas: Path | None = None, corpus: list | None = None,
                   verificar: bool = True) -> dict:
    """Procesa una parte y escribe sus tablas. Devuelve un resumen."""
    salidas = Path(salidas or rutas.SALIDAS)
    inicio = datetime.now(timezone.utc)
    t_reloj = time.time()
    d = cfg.d
    if cfg["tipo"] in ("combinador", "robustez"):
        raise ErrorEjecucion(f"El tipo {cfg['tipo']} se agrega en la oleada que lo necesita: la etapa 2 solo deja la interfaz")
    calibracion = cfg["tipo"] == "plantados"
    if verificar:
        verificar_escalera(cfg, salidas)
    # candado del preregistro
    pre_sha = None
    if "preregistro" in d:
        pre_sha = cfgmod.verificar_preregistro(d["preregistro"])
    elif d["quipus"]["seleccion"] != "ninguno" and not cfg.prueba_tecnica:
        raise ErrorEjecucion("Sin preregistro no se escribe el ranking real")

    corpus = corpus if corpus is not None else datos.cargar_quipus(d["corpus"])
    multificha = {c for c, n in _contar_fichas(corpus).items() if n > 1}
    por_parte = int(d["particion"]["unidades_por_parte"])
    B = cfg.B
    unidades = unidades_calibracion(cfg, corpus) if calibracion else elegir_quipus(cfg, corpus)
    n_partes = particionar(len(unidades), por_parte)
    if not 0 <= indice < n_partes:
        raise ErrorEjecucion(f"La parte {indice} no existe: hay {n_partes} partes")
    mias = unidades[indice * por_parte:(indice + 1) * por_parte]

    nombres_pl = [p.nombre for p in plantillas_de(cfg)]
    procesos = d["ejecucion"]["procesos"]
    if procesos == "auto":
        procesos = int(os.environ.get("PROCESOS", "1"))
    if calibracion:
        tareas = [(d, cfg.id_experimento, u["q"], u["clave"], B, u["plantillas"], u["clase"], u["id_ensayo"]) for u in mias]
        mias = [u["q"] for u in mias]
        if tareas:
            nombres_pl = tareas[0][5]
    else:
        tareas = [(d, cfg.id_experimento, q, clave_semilla(q, multificha), B, nombres_pl, "real", 0) for q in mias]
    timeout = d["ejecucion"].get("timeout_s")
    resultados = []
    seg_calentamiento = 0.0
    if tareas:
        seg_calentamiento = calentar(d, cfg.id_experimento, mias[0], nombres_pl[0])
    if procesos <= 1:
        for t in tareas:
            resultados.append(procesar_unidad(t))
            if timeout and time.time() - t_reloj > timeout:
                raise ErrorEjecucion(f"La parte {indice} pasó el tiempo máximo ({timeout} s)")
    else:
        with ProcessPoolExecutor(max_workers=procesos, initializer=_calentar_proceso,
                                 initargs=(d, cfg.id_experimento, mias[0], nombres_pl[0])) as ex:
            resultados = list(ex.map(procesar_unidad, tareas, chunksize=1))

    id_exp = cfg.id_experimento
    filas_p, filas_n = [], []
    for r in resultados:
        for f in r["puntajes"] + r["nulos"]:
            f["id_experimento"] = id_exp
        for f in r["puntajes"]:
            f["parte"] = indice
        filas_p.extend(r["puntajes"])
        filas_n.extend(r["nulos"])
    filas_p.sort(key=lambda f: (f["unidad_id"], f["plantilla"], f["direccion"]))
    filas_n.sort(key=lambda f: (f["unidad_id"], f["plantilla"], f["direccion"]))

    # máximos de z por barajada (maxT de Westfall–Young), solo con B fijo
    filas_m = _maximos_por_parte(resultados, id_exp, B) if d["nulo"]["modo"] == "fijas" else []

    salida = Salida(d["ejecucion"]["donde"], salidas)
    salida.escribir("puntajes", id_exp, indice, esquemas.a_tabla(filas_p, esquemas.PUNTAJES))
    salida.escribir("nulos", id_exp, indice, esquemas.a_tabla(filas_n, esquemas.NULOS))
    if filas_m:
        salida.escribir("maximos_nulos", id_exp, indice, esquemas.a_tabla(filas_m, esquemas.MAXIMOS_NULOS))
    meta = {"parte": indice, "n_partes": n_partes, "n_unidades_parte": len(mias), "n_unidades_total": len(unidades),
            "segundos_cpu": float(sum(r["cpu"] for r in resultados)), "segundos_calentamiento": seg_calentamiento,
            "segundos_reloj": time.time() - t_reloj,
            "inicio_utc": inicio.isoformat(), "fin_utc": datetime.now(timezone.utc).isoformat(), "B": B,
            "n_plantillas": len(nombres_pl), "n_direcciones_barajadas": 2 if d["direccion"] == "ambas" else 1,
            "version_codigo": cfgmod.version_codigo(), "preregistro_sha256": pre_sha, "config_sha256": cfg.sha256,
            "imagen": os.environ.get("IMAGEN", "local"),
            "huella_ensayos": _huella_ensayos(cfg) if calibracion else None,
            "detector_parametros": rutas.json_compacto(_construir_detector(d).parametros)}
    salida.escribir("partes_meta", id_exp, indice, json.dumps(meta, indent=2), ext="json")
    return meta


def _huella_ensayos(cfg: cfgmod.Config) -> str | None:
    """La huella de los ensayos guardados que usó esta corrida (el agregador comprueba que la línea base usó los mismos)."""
    ruta = plantadosmod.ruta_ensayos(cfg["plantados"]) / "huella.json"
    return json.loads(ruta.read_text(encoding="utf-8"))["huella"] if ruta.exists() else None


def _contar_fichas(corpus: list[datos.Quipu]) -> dict[str, int]:
    c: dict[str, int] = {}
    for q in corpus:
        c[q.codigo_qu] = c.get(q.codigo_qu, 0) + 1
    return c


def _maximos_por_parte(resultados: list[dict], id_exp: str, B: int) -> list[dict]:
    """Por plantilla y barajada b, el mayor z entre las unidades de esta parte (y cuál unidad lo dio)."""
    mejor: dict[str, tuple[np.ndarray, list]] = {}
    for r in sorted(resultados, key=lambda r: r["unidad_id"]):
        for plantilla, z in r["z_nulos"]:
            if plantilla not in mejor:
                mejor[plantilla] = (np.full(B, -np.inf), [""] * B)
            mz, quien = mejor[plantilla]
            if len(z) != B:
                continue
            mask = z > mz
            for b in np.flatnonzero(mask):
                quien[b] = r["unidad_id"]
            mz[mask] = z[mask]
    filas = []
    for plantilla, (mz, quien) in mejor.items():
        idea = resultados[0]["idea_id"]
        for b in range(B):
            if np.isfinite(mz[b]):
                filas.append({"id_experimento": id_exp, "idea_id": idea, "plantilla": plantilla, "b": b,
                              "max_z": float(mz[b]), "unidad_del_max": quien[b]})
    return filas


def ejecutar(cfg: cfgmod.Config, parte: int | None = None, salidas: Path | None = None) -> list[dict]:
    """Corre la parte pedida; con `AWS_BATCH_JOB_ARRAY_INDEX` solo esa; sin nada, todas (en local)."""
    corpus = datos.cargar_quipus(cfg["corpus"])
    if parte is None and os.environ.get("AWS_BATCH_JOB_ARRAY_INDEX") is not None:
        parte = int(os.environ["AWS_BATCH_JOB_ARRAY_INDEX"])
    if parte is not None:
        return [ejecutar_parte(cfg, parte, salidas, corpus)]
    unidades = unidades_calibracion(cfg, corpus) if cfg["tipo"] == "plantados" else elegir_quipus(cfg, corpus)
    n_partes = particionar(len(unidades), int(cfg["particion"]["unidades_por_parte"]))
    return [ejecutar_parte(cfg, i, salidas, corpus, verificar=(i == 0)) for i in range(n_partes)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Corre un experimento (o una parte) a partir de su YAML")
    ap.add_argument("config", help="ruta del YAML, por ejemplo configs/E1-N0-02-cadena-v1.yaml")
    ap.add_argument("--parte", type=int, default=None, help="índice de la parte (por defecto: todas en local)")
    ap.add_argument("--tamano", choices=sorted(cfgmod.TAMANOS), default=None, help="reemplaza el tamaño del YAML")
    ap.add_argument("--salidas", default=None, help="carpeta de salida (por defecto salidas/)")
    a = ap.parse_args(argv)
    cfg = cfgmod.cargar(a.config)
    if a.tamano:
        cfg = cfgmod.desde_texto(cfg.texto.replace(f"tamano: {cfg['tamano']}", f"tamano: {a.tamano}"), a.config)
    metas = ejecutar(cfg, a.parte, Path(a.salidas) if a.salidas else None)
    for m in metas:
        print(f"parte {m['parte']}/{m['n_partes']}: {m['n_unidades_parte']} quipus, {m['segundos_cpu']:.2f} s de CPU, "
              f"{m['segundos_reloj']:.2f} s de reloj")
    return 0


if __name__ == "__main__":
    sys.exit(main())
