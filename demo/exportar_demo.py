"""Exporta los resultados reales de la etapa 4 al paquete de la demo (etapa U2, `especificaciones/contrato-demo.md`).

Lee solo archivos de resultados (nada se copia a mano):
- `salidas/etapa4/<corpus>/completa/ranking_principal_td06.parquet`, `auditoria.json`, `resumen.json`, `replicas_top5-*.npy`
  y `ranking_combinaciones.parquet` (CB-01 y N1-12 con las dos plantillas);
- `salidas/agregado/metricas-E4-CB-01-<corpus>-completa.parquet` (especificidad y LR por candidato);
- `salidas/distribucion_nula/E4-CB-01-<corpus>-completa/` y las tablas `nulos` de las corridas fijas de cada entrada;
- `salidas/agregado/experimentos-E4-*.parquet` (versión del código, huellas, preregistro);
- `salidas/3c/validacion.csv` y `ks_detalle.csv` (nivel A de CB-01: recuperación y falsas alarmas);
- `salidas/limpios/quipus_limpios.parquet` y `grupos_limpios.parquet`;
- del SQLite del reto, las tablas `quipus` (alias, museo, procedencia) y `catalogo_colores`;
- `especificaciones/tablero-ideas.csv` y `especificaciones/como-se-uso.csv`;
- top 5 final (U3): `salidas/candidatos/<id>/parte-0.parquet` (columna `puesto`), `salidas/etapa6/ranking_final.csv`
  (criterio y «en palabras»), `salidas/m1/familia_m1.parquet` (listas falsas) y
  `salidas/etapa5/multiverso_rankings_B5000.parquet` (lectura «cuerda sin nudos = 0»);
- parecido con el modelo y cuerdas que valen la suma de otras (28-nov, descriptivo): `quipu_lab/parecido.py` sobre las
  fichas de `salidas/etapa5/multiverso_rankings.parquet` (P0-principal), con N3-01 solo para puntuar.

Uso (desde la raíz del repositorio):
    .venv/Scripts/python.exe demo/exportar_demo.py            # demo/datos/datos-real.{js,json}: 20 primeros (lo publicable)
    .venv/Scripts/python.exe demo/exportar_demo.py --todos    # demo/datos/datos-equipo.{js,json}: los 587 (solo laptop)
    .venv/Scripts/python.exe demo/probar_paquete.py demo/datos/datos-real.json --real

Los dos archivos están en `.gitignore`: los resultados son privados hasta el evento y el corpus no se redistribuye.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paquete  # noqa: E402

RAIZ = paquete.RAIZ
SAL = RAIZ / "salidas"
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))  # para quipu_lab (parecido); con `python -I` la raíz no está en el camino
SQLITE = RAIZ / "recursos" / "sqlite" / "quipus_hackathon.sqlite"
COMB = "CB-01"
ENTRADAS = ["N3-01", "N0-02", "N1-24"]
CLAVE_3C = "cauchy[N3-01+N0-02+N1-24](w=1,1)"  # CB-01 tal como la congeló la 3C


def _sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with ruta.open("rb") as f:
        for trozo in iter(lambda: f.read(1 << 20), b""):
            h.update(trozo)
    return h.hexdigest()


def _experimentos(corpus: str) -> pd.DataFrame:
    """Filas de `experimentos` de las corridas que alimentan el ranking: Besag–Clifford (p del ranking) y fijas
    (histogramas) de cada entrada."""
    sufijo = "ampliado" if corpus == "ampliado" else None
    filas = []
    for i in ENTRADAS:
        for tipo in (["ampliado"] if sufijo else ["bc", "fijas"]):
            rutas = sorted(SAL.glob(f"agregado/experimentos-E4-{i}-*-corpus-{tipo}-completa.parquet"))
            if len(rutas) != 1:
                raise FileNotFoundError(f"esperaba un experimento E4 {i} {tipo} completa y hay {len(rutas)}")
            filas.append(pd.read_parquet(rutas[0]))
    return pd.concat(filas, ignore_index=True)


def _calibracion() -> dict:
    """Nivel A de CB-01 (etapa 3C, conjunto de validación): R@5 por ruido, FPR y KS del p aleatorizado."""
    v = pd.read_csv(SAL / "3c" / "validacion.csv")
    f = v[(v["conjunto"] == "validacion") & (v["clave"] == CLAVE_3C)].iloc[0]
    rec = [{"ruido": r, "valor": float(f[c]), "ic_bajo": None, "ic_alto": None, "n": None}
           for r, c in [(0.0, "R5_hom0"), (0.1, "R5_hom10"), (0.2, "R5_hom20_ficha"), (0.3, "R5_hom30")]]
    k = pd.read_csv(SAL / "3c" / "ks_detalle.csv")
    kc = k[(k["clave"] == CLAVE_3C) & (k["plantilla"] == "ficha")]
    pv = kc[kc["p"] == "p_valor"].iloc[0]
    pa = kc[kc["p"] == "p_aleatorio"].iloc[0]
    fpr = [{"alfa": a, "valor": float(pv[c]), "ic_bajo": None, "ic_alto": None, "n": int(pv["n"])}
           for a, c in [(0.01, "FPR01"), (0.05, "FPR05"), (0.10, "FPR10")]]
    ks = float(max(pa["D+ (exceso de p chicos)"], pa["D- (exceso de p grandes)"]))
    return {"recuperacion": rec, "falsas_alarmas": fpr, "ks_d": round(ks, 6), "n_anfitriones": int(f["n_pares"]),
            "fuente": "salidas/3c/validacion.csv y ks_detalle.csv (etapa 3C, validación con homólogos plantados)"}


def _corpus(dir4: Path, rk: pd.DataFrame, comb: pd.DataFrame) -> dict:
    """Lo que dice el corpus entero (pantallas 1, 4 y 7). Todo sale de archivos de la etapa 4."""
    au = json.loads((dir4 / "auditoria.json").read_text(encoding="utf-8"))
    rep = np.load(dir4 / f"replicas_top5-{COMB}-ficha_QU10001.npy")
    tc04 = au["plan_b_TC04"]
    f = rk[rk["plantilla"] == "ficha_QU10001"].sort_values("puesto")
    seis = f[f["encontrados_N3-01"] == 6]
    otras = {}
    for (c, pl), t in comb.groupby(["combinacion", "plantilla"]):
        otras[f"{c}|{pl}"] = {"q_lt_005": int((t["q_bh"] < 0.05).sum()), "q_lt_020": int((t["q_bh"] < 0.20).sum()),
                              "pmaxt_lt_005": int((t["p_maxt"] < 0.05).sum()), "m": int(len(t))}
    sol = pd.read_csv(dir4 / "ideas_solas.csv")
    sol = sol[sol["plantilla"] == "ficha_QU10001"]
    ideas = [{"idea": i, "q_lt_005": int((t["q_bh"] < 0.05).sum()), "q_lt_020": int((t["q_bh"] < 0.20).sum()), "m": int(len(t))}
             for i, t in sol.groupby("idea")]
    amp = None
    da = SAL / "etapa4" / "ampliado" / "completa" / "ranking_combinaciones.parquet"
    if da.exists():
        a = pd.read_parquet(da)
        a = a[(a["combinacion"] == COMB) & (a["plantilla"] == "ficha_QU10001")]
        amp = {"q_lt_005": int((a["q_bh"] < 0.05).sum()), "q_lt_020": int((a["q_bh"] < 0.20).sum()),
               "pmaxt_lt_005": int((a["p_maxt"] < 0.05).sum()), "m": int(len(a))}
    return {
        "m": int(au["m"]), "q_lt_005": int(au["n_q_lt_005"]), "q_lt_020": int(au["n_q_lt_020"]),
        "pmaxt_lt_005": int(au["n_pmaxt_lt_005"]),
        "prueba_conjunta": {"nombre": "TC-04", "estadistico": float(tc04["suma_real"]), "p": float(tc04["p"]),
                            "b": int(len(rep)), "replicas_max": float(rep.max()), "replicas_p95": float(np.quantile(rep, 0.95)),
                            "replicas_media": float(rep.mean())},
        "top10_gana_senuelos": int(au["top10_gana_senuelos"]), "familia_gana_senuelos": int(au["familia_gana_senuelos"]),
        "top10_bloques_N3_01": au["top10_bloques_encontrados_N3-01"],
        "top10_sin_bloques": int(sum(1 for a, b in zip(au["top10_bloques_encontrados_N3-01"],
                                                       au["top10_bloques_encontrados_N0-02"]) if a == 0 and b == 0)),
        "familia_mediana_encontrados": float(au["familia_mediana_encontrados_N3-01"]),
        "seis_de_seis": {"n_familia": int(len(seis)), "puestos": [int(x) for x in seis["puesto"].head(30)],
                         "q_min": float(seis["q_bh"].min()) if len(seis) else None,
                         "q_mediana": float(seis["q_bh"].median()) if len(seis) else None},
        "sensibilidad_q_lt_005": au["sensibilidad_n_q_lt_005_bc"], "sensibilidad_top10_q_lt_020": au["sensibilidad_top10_q_lt_020_bc"],
        "sensibilidad_siguen_top10": {k.split("|")[1]: v for k, v in au["sensibilidad_top10_siguen_en_top10"].items()
                                      if k.startswith("bc|")},
        "tamano": {"spearman": float(au["spearman_n_cuerdas"]), "top10_mediana_cuerdas": float(au["top10_mediana_cuerdas"]),
                   "familia_mediana_cuerdas": float(au["familia_mediana_cuerdas"])},
        "redondez": {"top10": float(au["redondez_top10"]), "resto": float(au["redondez_resto"])},
        "ks_monton": {k: float(v["D"]) for k, v in au["ks_monton_p_aleatorio"].items()},
        "combinaciones": otras, "ideas_solas": ideas, "ampliado": amp,
        "fuente": f"{dir4.relative_to(RAIZ).as_posix()}/auditoria.json, ranking_principal_td06.parquet y ranking_combinaciones.parquet",
    }


def _lectura_cero(candidatos: pd.DataFrame) -> dict | None:
    """Lectura «cuerda sin nudos = 0» (etapa 5, multiverso con B = 5000), alternativa declarada: cuántos quipus comparte su
    top 5 con el top 5 final y con el top 5 por p. Mismo cálculo que `herramientas/armar_entrega_7.py` (`top5_cero`)."""
    ruta = SAL / "etapa5" / "multiverso_rankings_B5000.parquet"
    if not ruta.exists():
        return None
    r = pd.read_parquet(ruta)
    cero = set(r[r["configuracion"] == "sin-nudos-cero"].sort_values("puesto")["unidad_id"].head(5))
    por_p = set(r[r["configuracion"] == "P0-principal"].sort_values("puesto")["unidad_id"].head(5))
    final = set(candidatos.loc[candidatos["puesto"] <= 5, "unidad_id"])
    return {"configuracion": "sin-nudos-cero", "n": 5, "comparte_final": len(cero & final), "comparte_p": len(cero & por_p),
            "fuente": ruta.relative_to(RAIZ).as_posix()}


def _descartes() -> list[dict]:
    t = pd.read_csv(RAIZ / "especificaciones" / "tablero-ideas.csv", dtype=str).fillna("")
    # Las entradas de CB-01 (N3-01, N0-02, N1-24) no aprobaron solas pero viven dentro de la combinación: no son descartes.
    no = t[(t["estado"] == "no aprobada") & ~t["id"].isin(ENTRADAS)].copy()
    no["_p"] = pd.to_numeric(no["prioridad"].str.extract(r"(\d+)")[0], errors="coerce").fillna(9)
    no["_r5"] = pd.to_numeric(no["metricas_clave"].str.extract(r"R@5 hom20 ficha ([0-9.]+)")[0], errors="coerce")
    no = no[no["_r5"].notna()]
    filas = [{"id": r["id"], "nombre": r["nombre"], "razon": f"R@5 = {r['_r5']:.2f}".replace(".", ","), "r5": float(r["_r5"])}
             for _, r in no.sort_values(["_p", "id"]).head(8).iterrows()]
    return filas, {"no_aprobadas": int(len(no)), "descartadas": int((t["estado"] == "descartada").sum()), "total": int(len(t))}


def _fuentes() -> list[dict]:
    c = pd.read_csv(RAIZ / "especificaciones" / "como-se-uso.csv", dtype=str).fillna("")
    return [{"nombre": r["fuente"].split(";")[0][:140], "como_se_uso": r["para_que"][:220], "etapa": r["etapa"]}
            for _, r in c.iterrows()]


def _parecido(corpus: str) -> tuple[pd.DataFrame, dict]:
    """Parecido con el modelo y cuerdas que valen la suma de otras (N0-20) de las fichas del corpus (las 448 de la
    configuración principal del multiverso de la etapa 5). Corre N3-01 solo para puntuar (sin barajadas: segundos).
    Descriptivo y posterior: no entra a ningún orden."""
    from quipu_lab import datos, parecido  # noqa: E402
    qs = {q.unidad_id: q for q in datos.cargar_quipus(corpus)}
    mv = pd.read_parquet(SAL / "etapa5" / "multiverso_rankings.parquet")
    ids = list(mv.loc[mv["configuracion"] == "P0-principal", "unidad_id"])
    filas, sumas = [], {}
    for u in ids:
        q = qs[u]
        filas.append({"unidad_id": u, **parecido.parecido_quipu(q)})
        sumas[u] = parecido.sumas_de_otras(q.valor, q.frontera_grupo)
    return pd.DataFrame(filas), sumas


def exportar(corpus: str = "oficial", todos: bool = False, n_ranking: int = 20) -> dict:
    dir4 = SAL / "etapa4" / corpus / "completa"
    ruta_rk = dir4 / "ranking_principal_td06.parquet"
    rk = pd.read_parquet(ruta_rk)
    comb = pd.read_parquet(dir4 / "ranking_combinaciones.parquet")
    id_exp = f"E4-{COMB}-{corpus}-completa"
    dn = pd.concat([pd.read_parquet(p) for p in sorted((SAL / "distribucion_nula" / id_exp).glob("parte-*.parquet"))],
                   ignore_index=True)
    nulos_fijas = {}
    for i in ENTRADAS:
        ids = dn.loc[dn["idea_id"] == i, "id_experimento"].unique()
        if len(ids) != 1:
            raise ValueError(f"distribucion_nula de {i}: esperaba una corrida y hay {list(ids)}")
        nulos_fijas[i] = pd.read_parquet(SAL / "agregado" / f"nulos-{ids[0]}.parquet")
    ruta_m = SAL / "agregado" / f"metricas-{id_exp}.parquet"
    metricas = pd.read_parquet(ruta_m) if ruta_m.exists() else None
    # etapa 6: robustez de la etapa 5 (frec_top5, rango, curva_especificacion, aguanta_papel_1549, dif_5_6) y TC-04
    ruta_m6 = SAL / "agregado" / f"metricas-E6-{COMB}-{corpus}-completa.parquet"
    if ruta_m6.exists():
        m6 = pd.read_parquet(ruta_m6)
        metricas = m6 if metricas is None else pd.concat([metricas.astype({"metrica": str, "compuerta": str}),
                                                          m6.astype({"metrica": str, "compuerta": str})], ignore_index=True)
    cuerdas = pd.read_parquet(SAL / "limpios" / ("quipus_limpios.parquet" if corpus == "oficial" else "quipus_limpios_ampliado.parquet"))
    grupos = pd.read_parquet(SAL / "limpios" / "grupos_limpios.parquet")
    with sqlite3.connect(SQLITE) as c:
        quipus_meta = pd.read_sql("select codigo_qu, alias, museo, procedencia from quipus", c)
        colores = pd.read_sql("select codigo, r, g, b from catalogo_colores", c)
    ruta_cand = SAL / "candidatos" / id_exp / "parte-0.parquet"
    candidatos = pd.read_parquet(ruta_cand) if ruta_cand.exists() else None
    descartes, conteo_tablero = _descartes()
    cor = _corpus(dir4, rk, comb)
    cor["tablero"] = conteo_tablero
    # top 5 final (etapa 6, criterio de la M1): tabla de la etapa 6 y familia de la M1
    ruta_fin = SAL / "etapa6" / "ranking_final.csv"
    final = pd.read_csv(ruta_fin) if ruta_fin.exists() else None
    ruta_fam = SAL / "m1" / "familia_m1.parquet"
    familia_m1 = pd.read_parquet(ruta_fam) if ruta_fam.exists() else None
    if familia_m1 is not None:  # cuántas fichas le ganan a todas las listas falsas con la medida pareada de la M1
        fm = familia_m1[familia_m1["plantilla"] == "ficha_QU10001"]
        cor["listas_falsas_m1"] = {"supera": int(fm["supera_senuelos"].sum()), "m": int(len(fm)), "n": int(fm["n_sen_m1"].max())}
    if candidatos is not None:
        cor["lectura_cero"] = _lectura_cero(candidatos)
    from quipu_lab import parecido as mod_parecido  # noqa: E402
    tabla_par, sumas = _parecido(corpus)
    # comprobación: con la evidencia guardada del ranking, el parecido es el mismo que el recalculado
    pa = tabla_par.set_index("unidad_id")
    for _, r in rk.iterrows():
        if r["unidad_id"] in pa.index and pd.notna(r["encontrados_N3-01"]) \
                and int(r["encontrados_N3-01"]) != int(pa.loc[r["unidad_id"], "bloques_encontrados"]):
            raise ValueError(f"parecido: los bloques encontrados no coinciden con el ranking en {r['unidad_id']}")
    paq = paquete.armar_paquete_combinacion(
        ranking=rk, cuerdas=cuerdas, grupos=grupos, quipus_meta=quipus_meta, colores=colores, nulos_fijas=nulos_fijas,
        distribucion_nula=dn, metricas=metricas, experimentos=_experimentos(corpus), id_experimento=id_exp,
        combinacion=COMB, entradas=ENTRADAS, principal="N3-01", candidatos=candidatos, corpus=cor,
        calibracion=_calibracion(), descartes=descartes, fuentes_externas=_fuentes(),
        huella_ranking=_sha256(ruta_rk), n_ranking=n_ranking, todos=todos, final=final, familia_m1=familia_m1,
        parecido=tabla_par, sumas=sumas, parecido_def=mod_parecido.DEFINICION)
    paq["meta"]["fuentes_archivos"] = sorted({ruta_rk.relative_to(RAIZ).as_posix(), (dir4 / "auditoria.json").relative_to(RAIZ).as_posix(),
                                              f"salidas/distribucion_nula/{id_exp}/", f"salidas/agregado/metricas-{id_exp}.parquet",
                                              f"salidas/agregado/metricas-E6-{COMB}-{corpus}-completa.parquet",
                                              f"salidas/candidatos/{id_exp}/parte-0.parquet",
                                              "salidas/etapa6/ranking_final.csv", "salidas/m1/familia_m1.parquet",
                                              "salidas/etapa5/multiverso_rankings_B5000.parquet",
                                              "salidas/3c/validacion.csv", "salidas/3c/ks_detalle.csv",
                                              "salidas/limpios/quipus_limpios.parquet", "recursos/sqlite (quipus, catalogo_colores)"})
    return paq


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--todos", action="store_true", help="todos los quipus (modo equipo, solo laptop: datos-equipo.*)")
    ap.add_argument("--corpus", default="oficial", choices=["oficial", "ampliado"])
    ap.add_argument("--n", type=int, default=20, help="filas del ranking con cuerdas (20 = lo publicable)")
    ap.add_argument("--salida", default=str(Path(__file__).resolve().parent / "datos"))
    a = ap.parse_args(argv)
    paq = exportar(a.corpus, a.todos, a.n)
    nombre = "datos-equipo" if a.todos else "datos-real"
    pj, pjs = paquete.escribir(paq, Path(a.salida), nombre)
    print(f"escrito {pj} ({pj.stat().st_size / 1024:.0f} KB) y {pjs.name}: {len(paq['ranking'])} filas de ranking, "
          f"{len(paq['quipus'])} quipus, {len(paq['nulos_hist'])} candidatos con histograma")
    return 0


if __name__ == "__main__":
    sys.exit(main())
