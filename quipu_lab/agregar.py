"""Junta las partes de un experimento y calcula sus métricas.

Uso:

    python -m quipu_lab.agregar configs/E1-N0-02-cadena-v1.yaml

Hace seis cosas:

1. Lee todas las partes de `puntajes`, `nulos` y `maximos_nulos` (de `salidas/` o de S3).
2. Comprueba que estén todas las partes y que no haya filas repetidas en la clave de cada tabla.
3. Calcula la **huella** SHA-256 de `puntajes` y `nulos` ordenados por su clave (sin la columna `parte`): dos corridas
   con la misma configuración y semilla deben dar la misma huella, aunque se hayan partido distinto.
4. Llena `q_bh` (Benjamini–Hochberg) y `p_maxt` (maxT de Westfall–Young) en los quipus elegibles del corpus real.
5. Calcula las métricas pedidas que se pueden calcular con lo que hay.
6. Escribe `experimentos` (una fila) y `metricas` en `salidas/agregado/`, y el estado en `salidas/experimentos/<id>.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import config as cfgmod
from . import esquemas, evaluacion, metricas, plantados as plantadosmod, rutas

USD_VCPU_H_SPOT = 0.016  # mediciones.md §3


class ErrorAgregado(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------------------
# Lectura de partes
# ---------------------------------------------------------------------------------------------------------

def _partes_locales(salidas: Path, tabla: str, id_exp: str, ext: str) -> list[Path]:
    carpeta = salidas / tabla / id_exp
    return sorted(carpeta.glob(f"parte-*.{ext}"), key=lambda p: int(p.stem.split("-")[1])) if carpeta.exists() else []


def leer_partes(tabla: str, id_exp: str, salidas: Path, donde: str = "local") -> pd.DataFrame:
    if donde == "local":
        archivos = _partes_locales(salidas, tabla, id_exp, "parquet")
        dfs = [pq.read_table(a).to_pandas() for a in archivos]
    else:
        import boto3
        s3, bucket = boto3.client("s3"), os.environ["DATA_BUCKET"]
        prefijo = f"results/{tabla}/{id_exp}/"
        dfs = []
        with tempfile.TemporaryDirectory() as tmp:
            for pag in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefijo):
                for o in pag.get("Contents", []):
                    if o["Key"].endswith(".parquet"):
                        dest = Path(tmp) / Path(o["Key"]).name
                        s3.download_file(bucket, o["Key"], str(dest))
                        dfs.append(pq.read_table(dest).to_pandas())
    if not dfs:
        return pd.DataFrame()
    df = pd.concat(dfs, ignore_index=True)
    for c in df.columns:  # las categorías se vuelven texto al juntar partes
        if isinstance(df[c].dtype, pd.CategoricalDtype):
            df[c] = df[c].astype(str)
    return df


def leer_metas(id_exp: str, salidas: Path, donde: str = "local") -> list[dict]:
    if donde == "local":
        return [json.loads(a.read_text(encoding="utf-8")) for a in _partes_locales(salidas, "partes_meta", id_exp, "json")]
    import boto3
    s3, bucket = boto3.client("s3"), os.environ["DATA_BUCKET"]
    res = []
    for pag in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=f"results/partes_meta/{id_exp}/"):
        for o in pag.get("Contents", []):
            res.append(json.loads(s3.get_object(Bucket=bucket, Key=o["Key"])["Body"].read().decode("utf-8")))
    return sorted(res, key=lambda m: m["parte"])


# ---------------------------------------------------------------------------------------------------------
# Huella y comprobaciones
# ---------------------------------------------------------------------------------------------------------

def _texto_valor(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA:
        return ""
    if isinstance(v, (float, np.floating)):
        return format(float(v), ".12g")  # 12 cifras: robusto a diferencias de redondeo entre máquinas
    return str(v)


def huella_tabla(df: pd.DataFrame, clave: list[str], excluir: tuple[str, ...] = ("parte", "q_bh", "p_maxt")) -> str:
    """SHA-256 de una tabla ordenada por su clave. Los decimales se redondean a 12 cifras significativas."""
    if df.empty:
        return hashlib.sha256(b"").hexdigest()
    cols = [c for c in df.columns if c not in excluir]
    d = df.sort_values(clave, kind="mergesort")[cols]
    h = hashlib.sha256()
    h.update("|".join(cols).encode("utf-8") + b"\n")
    for fila in d.itertuples(index=False, name=None):
        h.update(("|".join(_texto_valor(v) for v in fila) + "\n").encode("utf-8"))
    return h.hexdigest()


def huella_salida(puntajes: pd.DataFrame, nulos: pd.DataFrame) -> str:
    a = huella_tabla(puntajes, esquemas.CLAVE_PUNTAJES)
    b = huella_tabla(nulos, esquemas.CLAVE_NULOS)
    return hashlib.sha256((a + b).encode("utf-8")).hexdigest()


def comprobar_claves(df: pd.DataFrame, clave: list[str], tabla: str) -> None:
    if not df.empty and df.duplicated(subset=clave).any():
        n = int(df.duplicated(subset=clave).sum())
        raise ErrorAgregado(f"La tabla {tabla} tiene {n} filas repetidas en su clave {clave}: una parte se escribió dos veces")


# ---------------------------------------------------------------------------------------------------------
# Corrección por pruebas múltiples
# ---------------------------------------------------------------------------------------------------------

def corregir_pruebas_multiples(nulos: pd.DataFrame, maximos: pd.DataFrame, elegibles: set[str]) -> pd.DataFrame:
    """Llena `q_bh` y `p_maxt` en las filas de la dirección principal de cada plantilla, solo para los quipus
    elegibles del corpus real. `q_bh` se calcula con los `p_valor`; `p_maxt` con los máximos de z de las barajadas
    comunes (solo existe en modo `fijas`)."""
    nulos = nulos.copy()
    nulos["q_bh"] = np.nan
    nulos["p_maxt"] = np.nan
    if nulos.empty:
        return nulos
    principal = "mejor" if (nulos["direccion"] == "mejor").any() else "directa"
    base = (nulos["direccion"] == principal) & (nulos["clase_unidad"] == "real") & (nulos["id_ensayo"] == 0)
    base &= nulos["b_hechas"] > 0   # las fichas que no son evaluables no entran a la familia de pruebas
    base &= nulos["unidad_id"].str.split("/").str[0].isin(elegibles)
    for (idea, plantilla), g in nulos[base].groupby(["idea_id", "plantilla"]):
        idx = g.index
        nulos.loc[idx, "q_bh"] = metricas.benjamini_hochberg(g["p_valor"].to_numpy())
        if not maximos.empty:
            m = maximos[(maximos["idea_id"] == idea) & (maximos["plantilla"] == plantilla)]
            if len(m):
                z = g["z"].to_numpy(dtype=float)
                ok = ~np.isnan(z)
                pm = np.full(len(g), np.nan)
                pm[ok] = metricas.p_maxt(z[ok], m["max_z"].to_numpy())
                nulos.loc[idx, "p_maxt"] = pm
    return nulos


# ---------------------------------------------------------------------------------------------------------
# Agregado
# ---------------------------------------------------------------------------------------------------------

def agregar(cfg: cfgmod.Config, salidas: Path | None = None, corpus=None) -> dict:
    salidas = Path(salidas or rutas.SALIDAS)
    donde = cfg["ejecucion"]["donde"]
    id_exp = cfg.id_experimento
    metas = leer_metas(id_exp, salidas, donde)
    if not metas:
        raise ErrorAgregado(f"No hay partes de {id_exp} en {salidas}")
    n_esperadas = metas[0]["n_partes"]
    presentes = sorted({m["parte"] for m in metas})
    estado = "completo" if presentes == list(range(n_esperadas)) else "incompleto"

    puntajes = leer_partes("puntajes", id_exp, salidas, donde)
    nulos = leer_partes("nulos", id_exp, salidas, donde)
    maximos = leer_partes("maximos_nulos", id_exp, salidas, donde)
    comprobar_claves(puntajes, esquemas.CLAVE_PUNTAJES, "puntajes")
    comprobar_claves(nulos, esquemas.CLAVE_NULOS, "nulos")
    # cada parte da el máximo de z de sus quipus en cada barajada b; el agregador toma el máximo de las partes
    if not maximos.empty:
        maximos = (maximos.sort_values(["max_z", "unidad_del_max"], ascending=[False, True], kind="mergesort")
                   .drop_duplicates(subset=esquemas.CLAVE_MAXIMOS, keep="first").reset_index(drop=True))
        comprobar_claves(maximos, esquemas.CLAVE_MAXIMOS, "maximos_nulos")

    huella = huella_salida(puntajes, nulos)

    # elegibles del corpus
    if corpus is None:
        from . import datos
        corpus = datos.cargar_quipus(cfg["corpus"])
    elegibles = {q.codigo_qu for q in corpus if q.elegible}
    nulos_c = corregir_pruebas_multiples(nulos, maximos, elegibles)

    # métricas
    principal = "mejor" if (nulos["direccion"] == "mejor").any() else "directa"
    prin = nulos[nulos["direccion"] == principal] if not nulos.empty else nulos
    n_trab = int((prin["b_hechas"]).sum()) if not prin.empty else 0   # unidades de trabajo: quipu × plantilla × barajada
    cpu = float(sum(m["segundos_cpu"] for m in metas))
    sec_unidad = cpu / n_trab if n_trab else float("nan")
    idea = puntajes["idea_id"].iloc[0] if not puntajes.empty else ""
    ahora = datetime.now(timezone.utc)
    filas_m = []
    pedidas = set(cfg["metricas"])
    if "segundos_por_unidad" in pedidas:
        filas_m.append({"id_experimento": id_exp, "idea_id": idea, "metrica": "segundos_por_unidad", "subconjunto": "",
                        "valor": sec_unidad, "n": n_trab, "compuerta": cfg["compuerta"], "fecha_utc": ahora})
    plantados_tabla = None
    if cfg["tipo"] == "plantados":
        # Calibración (nivel A): R@5, MRR, AUC, FPR, KS, especificidad… con los plantados, el fondo y los barajados.
        ensayos = plantadosmod.tabla_ensayos(cfg["plantados"])
        meta0_h = metas[0].get("huella_ensayos")
        base = None
        if cfg.get("linea_base"):
            id_base = f"{cfg['linea_base']}-{cfg['tamano']}"
            metas_b = leer_metas(id_base, salidas, donde)
            if not metas_b or sorted({m["parte"] for m in metas_b}) != list(range(metas_b[0]["n_partes"])):
                raise ErrorAgregado(f"La línea base {id_base} no está completa: corre primero su calibración")
            if metas_b[0].get("huella_ensayos") != meta0_h or meta0_h is None:
                raise ErrorAgregado(f"La línea base {id_base} usó otros ensayos (huella {metas_b[0].get('huella_ensayos')}) "
                                    f"que {id_exp} ({meta0_h}): el ΔR@5 pareado no tiene sentido")
            nb = leer_partes("nulos", id_base, salidas, donde)
            if not nb.empty:
                base = evaluacion.puestos_plantados(nb, ensayos, "plantado")
        from . import ejecutar as _ej
        largos = _ej.longitudes_controles(cfg, corpus)
        filas_cal, plantados_tabla = evaluacion.calcular(idea, puntajes, nulos, ensayos, cfg["compuerta"], base, largos)
        for f in filas_cal:
            f.update({"id_experimento": id_exp, "fecha_utc": ahora})
        filas_m.extend(filas_cal)
        pedidas = pedidas - {"frac_evaluables"}
    if "frac_evaluables" in pedidas and not puntajes.empty:
        p = puntajes[puntajes["direccion"] == principal]
        filas_m.append({"id_experimento": id_exp, "idea_id": idea, "metrica": "frac_evaluables", "subconjunto": "",
                        "valor": float(p["evaluable"].mean()), "n": int(len(p)), "compuerta": cfg["compuerta"],
                        "fecha_utc": ahora})
    NO_CALCULABLES = set() if cfg["tipo"] == "plantados" else pedidas
    no_calculadas = sorted((pedidas if cfg["tipo"] != "plantados" else set()) - {"segundos_por_unidad", "frac_evaluables"})

    meta0 = metas[0]
    exp = {
        "id_experimento": id_exp, "ideas": list(cfg["ideas"]), "tipo": cfg["tipo"], "config_yaml": cfg.texto,
        "config_sha256": cfg.sha256, "version_codigo": meta0.get("version_codigo", "desconocida"),
        "imagen": meta0.get("imagen", "local"), "corpus": cfg["corpus"], "tamano": cfg["tamano"],
        "semilla": cfg.semilla, "preregistro_sha256": meta0.get("preregistro_sha256"), "n_partes": n_esperadas,
        "inicio_utc": min(datetime.fromisoformat(m["inicio_utc"]) for m in metas),
        "fin_utc": max(datetime.fromisoformat(m["fin_utc"]) for m in metas),
        "segundos_cpu": cpu, "costo_estimado_usd": cpu / 3600 * USD_VCPU_H_SPOT if donde != "local" else 0.0,
        "huella_salida": huella, "estado": estado, "n_unidades": int(sum(m["n_unidades_parte"] for m in metas)),
        "b_por_unidad": int(meta0["B"]), "segundos_por_unidad": sec_unidad,
    }
    destino = salidas / "agregado"
    destino.mkdir(parents=True, exist_ok=True)
    pq.write_table(esquemas.a_tabla([exp], esquemas.EXPERIMENTOS), destino / f"experimentos-{id_exp}.parquet")
    pq.write_table(esquemas.a_tabla(filas_m, esquemas.METRICAS), destino / f"metricas-{id_exp}.parquet")
    pq.write_table(esquemas.a_tabla(nulos_c.to_dict("records"), esquemas.NULOS), destino / f"nulos-{id_exp}.parquet")
    if plantados_tabla is not None and len(plantados_tabla):
        pt = plantados_tabla.merge(ensayos, on="id_ensayo", how="left", suffixes=("", "_e"))
        filas_pl = []
        for r in pt.itertuples(index=False):
            filas_pl.append({"id_experimento": id_exp, "id_ensayo": int(r.id_ensayo), "id_plantado": r.unidad_id, "tipo": r.tipo,
                             "plantilla": r.plantilla, "nivel_ruido": float(r.nivel_ruido), "escala": float(r.escala),
                             "anfitrion": r.anfitrion, "inicio": int(r.inicio), "largo": int(r.largo),
                             "bloques_verdad_json": r.bloques_verdad_json, "danos_json": r.danos_json,
                             "semilla": int(r.semilla) & ((1 << 63) - 1), "puesto": int(r.puesto), "z": r.z,
                             "p_valor": r.p_valor, "en_top5": bool(r.puesto <= 5), "bloques_acertados": None})
        pq.write_table(esquemas.a_tabla(filas_pl, esquemas.PLANTADOS), destino / f"plantados-{id_exp}.parquet")
    estados = salidas / "experimentos"
    estados.mkdir(parents=True, exist_ok=True)
    resumen = {"id_experimento": id_exp, "estado": estado, "huella_salida": huella, "segundos_por_unidad": sec_unidad,
               "segundos_cpu": cpu, "n_unidades_trabajo": n_trab, "n_partes": n_esperadas,
               "prueba_tecnica": cfg.prueba_tecnica, "metricas_no_calculadas": no_calculadas,
               "veredicto": evaluacion.veredicto(filas_m)[0] if cfg["tipo"] == "plantados" else None,
               "razon": evaluacion.veredicto(filas_m)[1] if cfg["tipo"] == "plantados" else None,
               "fecha_utc": ahora.isoformat()}
    (estados / f"{id_exp}.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    return resumen


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Junta las partes de un experimento y calcula sus métricas")
    ap.add_argument("config")
    ap.add_argument("--tamano", choices=sorted(cfgmod.TAMANOS), default=None)
    ap.add_argument("--salidas", default=None)
    a = ap.parse_args(argv)
    cfg = cfgmod.cargar(a.config)
    if a.tamano:
        cfg = cfgmod.desde_texto(cfg.texto.replace(f"tamano: {cfg['tamano']}", f"tamano: {a.tamano}"), a.config)
    r = agregar(cfg, Path(a.salidas) if a.salidas else None)
    print(json.dumps(r, indent=2, ensure_ascii=False))
    return 0 if r["estado"] == "completo" else 1


if __name__ == "__main__":
    sys.exit(main())
