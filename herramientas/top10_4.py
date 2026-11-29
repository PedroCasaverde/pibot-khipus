"""Etapa 4: top 10 preliminar, clasificación preliminar y auditorías del ranking real (preregistro, sección `etapa_4`).

Uso:  python herramientas/top10_4.py [--tamano completa]

Lee `salidas/etapa4/oficial/<tamaño>/ranking_combinaciones.parquet` (de `herramientas/analizar_4.py`) y las tablas
`nulos` agregadas de las ideas solas, los controles y la sensibilidad. Escribe en la misma carpeta (fuera de git):
`top10.csv`, `top10.md`, `auditoria.json`, `ideas_solas.csv`, `sensibilidad.csv` y la tabla `metricas` de la combinación
(`salidas/agregado/metricas-E4-CB-01-oficial-<tamaño>.parquet`, contrato de la demo). Los resultados son privados.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "herramientas"))

from quipu_lab import datos, esquemas, gemelos, rutas  # noqa: E402
import analizar_4 as an  # noqa: E402

SAL = rutas.SALIDAS
SUMAS_FUERTES_MK = {"KH0468", "KH0082", "KH0240", "KH0081", "KH0349", "KH0428", "KH0156", "KH0258", "KH0128", "KH0192"}
URTON_CHU = [("UR255", "UR256"), ("UR259", "UR260"), ("UR264", "UR265"), ("UR267A", "UR267B"), ("UR255", "UR267A"),
             ("UR256", "UR267B"), ("UR266", "UR275"), ("UR273B", "UR266"), ("UR273B", "UR275")]
SOLAS = {"N0-16": "identidad", "N1-23": "bordes-color", "N3-04": "bordes-bloque-color", "N3-08": "baker",
         "N3-12": "huella-shazam", "NV-11": "estructura-grupos", "N0-21": "tramo-2000", "N4-09": "vecinos-rasgos"}
SENS = ("dentro-de-grupo", "orden-de-grupos", "generador-contable")


def metadatos() -> pd.DataFrame:
    c = sqlite3.connect(RAIZ / "recursos" / "sqlite" / "quipus_hackathon.sqlite")
    m = pd.read_sql("select codigo_qu, codigos_kh, alias, museo, procedencia from quipus", c)
    c.close()
    return m


def pares_td06(corpus) -> list[tuple[str, str, str]]:
    """Pares (código QU a, código QU b, motivo) que no pueden ocupar dos puestos (TD-06)."""
    pares = []
    t = pd.read_parquet(SAL / "limpios" / "quipus_limpios.parquet", columns=["codigo_qu", "marca_duplicado", "marca_fragmento"])
    for col, motivo in (("marca_duplicado", "duplicado marcado"), ("marca_fragmento", "fragmento marcado")):
        for a, b in t[t[col].notna()][["codigo_qu", col]].drop_duplicates().itertuples(index=False):
            if a != b:
                pares.append((a, str(b), motivo))
    for p in gemelos.pares_reales():
        pares.append((p["a"], p["b"], f"par real ({p['clase']})"))
    meta = metadatos()
    alias = {}
    for r in meta.itertuples(index=False):
        for x in str(r.alias or "").replace(";", ",").replace("|", ",").split(","):
            x = x.strip().upper()
            if x:
                alias[x] = r.codigo_qu
    for a, b in URTON_CHU:
        if a in alias and b in alias:
            pares.append((alias[a], alias[b], f"Urton y Chu ({a}–{b})"))
    return pares


def colapsar_td06(rank: pd.DataFrame, pares) -> pd.DataFrame:
    """Un candidato y su gemelo ocupan un solo puesto: queda el de menor p (el primero en el ranking)."""
    vecinos: dict[str, set] = {}
    motivo: dict[tuple, str] = {}
    for a, b, m in pares:
        vecinos.setdefault(a, set()).add(b)
        vecinos.setdefault(b, set()).add(a)
        motivo[(a, b)] = motivo[(b, a)] = m
    vistos: dict[str, str] = {}
    filas = []
    for r in rank.itertuples(index=False):
        cod = r.codigo_qu
        if cod in vistos:
            filas.append((r.unidad_id, False, f"misma unidad que {vistos[cod]} (otra ficha del mismo código)"))
            continue
        gem = [v for v in vecinos.get(cod, ()) if v in vistos]
        if gem:
            filas.append((r.unidad_id, False, f"gemelo de {vistos[gem[0]]}: {motivo[(cod, gem[0])]}"))
            vistos[cod] = vistos[gem[0]]
            continue
        vistos[cod] = r.unidad_id
        filas.append((r.unidad_id, True, ""))
    d = pd.DataFrame(filas, columns=["unidad_id", "ocupa_puesto", "td06"])
    return rank.merge(d, on="unidad_id", how="left")


def nulos_de(id_exp: str) -> pd.DataFrame:
    n = an.leer_nulos(id_exp)
    n = n[(n["direccion"] == "mejor") & (n["clase_unidad"] == "real")].copy()
    n.loc[n["b_hechas"] <= 0, ["p_valor", "z", "p_aleatorio"]] = np.nan
    return n


def ideas_solas(tamano: str, familia: set[str]) -> pd.DataFrame:
    filas = []
    for idea, corto in SOLAS.items():
        try:
            n = nulos_de(f"E4-{idea}-{corto}-corpus-fijas-{tamano}")
        except SystemExit:
            # En el repositorio público (solo CB-01) faltan las ideas solas y los controles de otras ideas: se saltan.
            print(f"AVISO: falta la corrida E4 de {idea} ({corto}; idea sola o control, no entra a la respuesta "
                  "principal): se salta y sus columnas quedan sin dato", flush=True)
            continue
        for pl, g in n.groupby("plantilla"):
            g = g[g["unidad_id"].isin(familia)].copy()
            g["puesto_z"] = g["z"].rank(ascending=False, method="min")
            g["puesto_p"] = (-np.log10(g["p_valor"]) + 1e-6 * g["z"].fillna(0)).rank(ascending=False, method="min")
            g["idea"] = idea
            # revisión Opus (punto 3): con desviación nula 0 el motor da z = inf y p_maxT = 1/(B + 1) sin ajuste: nulo degenerado
            g["nulo_degenerado"] = ~np.isfinite(g["z"]) & g["z"].notna()
            g.loc[g["nulo_degenerado"], "p_maxt"] = np.nan
            filas.append(g[["idea", "plantilla", "unidad_id", "z", "p_valor", "q_bh", "p_maxt", "nulo_degenerado", "puesto_z", "puesto_p"]])
    return pd.concat(filas, ignore_index=True) if filas else pd.DataFrame(
        columns=["idea", "plantilla", "unidad_id", "z", "p_valor", "q_bh", "p_maxt", "nulo_degenerado", "puesto_z", "puesto_p"])


def sensibilidad(tamano: str, fam: pd.DataFrame, top: list[str]) -> pd.DataFrame:
    """CB-01 recombinada con N3-01 y N0-02 bajo cada nulo de sensibilidad (N1-24 con el suyo). Dos corridas: `fijas`
    (B = 1000, solo para el puesto: su q mínimo es ≈ 0,45) y `bc` (Besag–Clifford, para el valor q)."""
    filas = []
    for corrida, suf, suf24 in (("fijas", "", "fijas"), ("bc", "-bc", "bc")):
        n24 = nulos_de(an.exp_id("N1-24", suf24, tamano))
        for s in SENS:
            tab = None
            try:
                for e in ("N3-01", "N0-02"):
                    n = nulos_de(f"E4-{e}-{an.ENTRADAS[e]}-corpus-sens-{s}{suf}-{tamano}")[["unidad_id", "plantilla", "p_valor", "z", "b_hechas"]]
                    n = n.rename(columns={c: f"{c}__{e}" for c in ("p_valor", "z", "b_hechas")})
                    tab = n if tab is None else tab.merge(n, on=["unidad_id", "plantilla"], how="outer")
            except SystemExit:
                continue
            m = n24[["unidad_id", "plantilla", "p_valor", "z"]].rename(columns={"p_valor": "p_valor__N1-24", "z": "z__N1-24"})
            tab = tab.merge(m, on=["unidad_id", "plantilla"], how="left")
            tab = tab[tab["unidad_id"].isin(set(fam["unidad_id"])) & (tab["b_hechas__N3-01"] > 0)]
            for pl, g in tab.groupby("plantilla"):
                g = g.copy()
                c = an.combinar(g, an.COMBINACIONES["CB-01"], an.P_MAX)
                g = g.join(c)
                g["q_bh"] = an.bh(g["p_comb"].to_numpy())
                g["puesto"] = g["puntaje_orden"].rank(ascending=False, method="first")
                g["nulo"], g["corrida"] = s, corrida
                filas.append(g[["corrida", "nulo", "plantilla", "unidad_id", "p_comb", "q_bh", "puesto"]])
    d = pd.concat(filas, ignore_index=True)
    d["en_top10_principal"] = d["unidad_id"].isin(top)
    return d


def grupos_por_unidad(corpus) -> dict[str, int]:
    return {q.unidad_id: int(np.sum(q.frontera_grupo[1:-1])) + 1 for q in corpus}


def bloques(evid_json) -> dict:
    """Cuántos bloques de la cadena encontró el detector (error dentro de su umbral) y, entre los encontrados, cuántos
    tienen un cambio de color en su borde (en el modelo cada categoría es un tramo de un solo color: Alejo, 28-nov)."""
    try:
        ev = json.loads(evid_json if isinstance(evid_json, str) else "[]")
    except json.JSONDecodeError:
        ev = []
    enc = [b for b in ev if b.get("encontrado")]
    bc = [bool(b.get("borde_color")) for b in enc]
    return {"n": len(ev), "encontrados": len(enc), "con_borde_color": sum(bc),
            "error_mediano": float(np.median([b.get("error", np.nan) for b in ev])) if ev else np.nan}


def tramos_color(evid_json) -> str:
    b = bloques(evid_json)
    if not b["n"]:
        return "sin dato"
    return f"{b['encontrados']} de {b['n']} bloques encontrados; {b['con_borde_color']} con borde de color"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tamano", default="completa")
    a = ap.parse_args(argv)
    dest = SAL / "etapa4" / "oficial" / a.tamano
    r = pd.read_parquet(dest / "ranking_combinaciones.parquet")
    corpus = datos.cargar_quipus("oficial")
    meta = metadatos()
    ngr = grupos_por_unidad(corpus)
    try:
        dist = pd.read_parquet(SAL / "externos" / "d4_distancia_huanuco_por_quipu.parquet")
    except Exception:  # noqa: BLE001
        dist = pd.DataFrame()

    prin = r[(r["combinacion"] == "CB-01") & (r["plantilla"] == "ficha_QU10001")].sort_values("puesto").copy()
    pap = r[(r["combinacion"] == "CB-01") & (r["plantilla"] == "papel_1549")].set_index("unidad_id")
    n112 = r[(r["combinacion"] == "N1-12") & (r["plantilla"] == "ficha_QU10001")].set_index("unidad_id")
    prin["q_papel"] = prin["unidad_id"].map(pap["q_bh"])
    prin["puesto_papel"] = prin["unidad_id"].map(pap["puesto"])
    prin["puesto_N1-12"] = prin["unidad_id"].map(n112["puesto"])
    prin["q_N1-12"] = prin["unidad_id"].map(n112["q_bh"])
    pares = pares_td06(corpus)
    prin = colapsar_td06(prin, pares)
    prin = prin.merge(meta, on="codigo_qu", how="left")
    if len(dist):
        dcol = [c for c in dist.columns if c in ("codigo_qu", "km_a_huanuco_ciudad", "precision")]
        if "codigo_qu" in dcol:
            prin = prin.merge(dist[dcol].drop_duplicates("codigo_qu"), on="codigo_qu", how="left")
    solas = ideas_solas(a.tamano, set(prin["unidad_id"]))
    n409 = solas[(solas["idea"] == "N4-09") & (solas["plantilla"] == "ficha_QU10001")].set_index("unidad_id")
    n021 = solas[(solas["idea"] == "N0-21") & (solas["plantilla"] == "ficha_QU10001")].set_index("unidad_id")
    prin["puesto_N4-09"] = prin["unidad_id"].map(n409["puesto_p"]) if len(n409) else np.nan
    prin["puesto_N0-21"] = prin["unidad_id"].map(n021["puesto_p"]) if len(n021) else np.nan
    prin["n_grupos"] = prin["unidad_id"].map(ngr)
    prin["sumas_fuertes_MK"] = prin["codigos_kh"].fillna("").apply(lambda s: any(k in s for k in SUMAS_FUERTES_MK))
    prin["tramos_color_N3-01"] = prin["evid__N3-01"].apply(tramos_color)
    prin["tramos_color_N0-02"] = prin["evid__N0-02"].apply(tramos_color)
    prin["encontrados_N3-01"] = prin["evid__N3-01"].apply(lambda s: bloques(s)["encontrados"])
    prin["encontrados_N0-02"] = prin["evid__N0-02"].apply(lambda s: bloques(s)["encontrados"])
    prin["error_mediano_N3-01"] = prin["evid__N3-01"].apply(lambda s: bloques(s)["error_mediano"])
    gana = prin["espec_comb_ic_bajo"] > 1
    fuerte = ((prin["q_bh"] < 0.05) | (prin["p_maxt"] < 0.05)) & gana & (prin["q_papel"] < 0.20)
    moder = (prin["q_bh"] < 0.20) & gana
    prin["clase_preliminar"] = np.where(fuerte, "fuerte_preliminar", np.where(moder, "moderada_preliminar", "a_revisar"))
    ocupan = prin[prin["ocupa_puesto"]].copy()
    ocupan["puesto_td06"] = np.arange(1, len(ocupan) + 1)
    top = ocupan.head(10)
    cols = ["puesto_td06", "puesto", "unidad_id", "codigo_qu", "codigos_kh", "alias", "museo", "procedencia", "n_cuerdas",
            "frac_con_valor", "n_grupos", "p_comb", "q_bh", "p_comb_fijas", "p_maxt", "bits", "zbar", "z__N3-01", "z__N0-02",
            "z__N1-24", "p_valor__N3-01", "p_valor__N0-02", "p_valor__N1-24", "espec_comb", "espec_comb_ic_bajo",
            "espec_comb_ic_alto", "lfdr_efron", "LR", "LR_ic_bajo", "LR_ic_alto", "LR_escala", "q_papel", "puesto_papel",
            "puesto_N1-12", "q_N1-12", "puesto_N4-09", "puesto_N0-21", "sumas_fuertes_MK", "tramos_color_N3-01", "tramos_color_N0-02",
            "encontrados_N3-01", "encontrados_N0-02", "error_mediano_N3-01",
            "clase_preliminar", "km_a_huanuco_ciudad", "precision"]
    cols = [c for c in cols if c in top.columns]
    top[cols].to_csv(dest / "top10.csv", index=False, encoding="utf-8")
    prin.to_parquet(dest / "ranking_principal_td06.parquet", index=False)
    solas.to_csv(dest / "ideas_solas.csv", index=False, encoding="utf-8")
    top20 = list(ocupan.head(20)["unidad_id"])

    # ---------------- auditorías ----------------
    aud = {"m": int(len(prin)), "pares_td06": len(pares)}
    aud["descartados_td06_en_top20"] = prin[(~prin["ocupa_puesto"]) & (prin["puesto"] <= 20)][["unidad_id", "td06"]].to_dict("records")
    x = -np.log10(prin["p_comb"].to_numpy(float))
    aud["spearman_n_cuerdas"] = float(stats.spearmanr(x, prin["n_cuerdas"]).correlation)
    aud["spearman_frac_con_valor"] = float(stats.spearmanr(x, prin["frac_con_valor"]).correlation)
    q75 = prin["n_cuerdas"].quantile(0.75)
    aud["top10_en_cuartil_grande"] = int((top["n_cuerdas"] >= q75).sum())
    aud["top10_mediana_cuerdas"] = float(top["n_cuerdas"].median())
    aud["familia_mediana_cuerdas"] = float(prin["n_cuerdas"].median())
    if abs(aud["spearman_n_cuerdas"]) > 0.3 or aud["top10_en_cuartil_grande"] >= 7:
        res = x - np.polyval(np.polyfit(np.log(prin["n_cuerdas"]), x, 1), np.log(prin["n_cuerdas"]))
        prin["residuo_tamano"] = res
        aud["control_tamano_top10_por_residuo"] = list(prin.sort_values("residuo_tamano", ascending=False).head(10)["unidad_id"])
    aud["top10_por_museo"] = top["museo"].fillna("¿?").value_counts().to_dict()
    aud["top10_por_fuente_catalogo"] = top["codigos_kh"].fillna("").str[:2].value_counts().to_dict()
    aud["top10_sumas_fuertes_MK"] = int(top["sumas_fuertes_MK"].sum())
    # calibración del montón: p aleatorizado de cada entrada fuera de los 20 primeros, uniforme en [p del 20.º, 1]
    fij = an.tabla_entradas("fijas", a.tamano)
    fij = fij[(fij["plantilla"] == "ficha_QU10001") & fij["unidad_id"].isin(set(prin["unidad_id"]))]
    ks = {}
    for e in an.ENTRADAS:
        pa_ = fij[f"p_aleatorio__{e}"].dropna().sort_values().to_numpy()
        if len(pa_) > 40:
            lo = pa_[19]
            resto = (pa_[20:] - lo) / (1 - lo)
            ks[e] = {"D": float(stats.kstest(resto, "uniform").statistic), "n": int(len(resto))}
    aud["ks_monton_p_aleatorio"] = ks
    # redondez del top 10 frente al resto (fracción de valores múltiplos de 10)
    por = {q.unidad_id: q for q in corpus}

    def redondez(u):
        v = por[u].valor
        v = v[~np.isnan(v) & (v > 0)]
        return float(np.mean(v % 10 == 0)) if len(v) else np.nan
    prin["redondez"] = prin["unidad_id"].map(redondez)
    aud["redondez_top10"] = float(prin[prin["unidad_id"].isin(top["unidad_id"])]["redondez"].mean())
    aud["redondez_resto"] = float(prin[~prin["unidad_id"].isin(top["unidad_id"])]["redondez"].mean())
    aud["n_q_lt_005"] = int((prin["q_bh"] < 0.05).sum())
    aud["n_q_lt_020"] = int((prin["q_bh"] < 0.20).sum())
    aud["n_pmaxt_lt_005"] = int((prin["p_maxt"] < 0.05).sum())
    aud["clases_top10"] = top["clase_preliminar"].value_counts().to_dict()
    aud["top10_bloques_encontrados_N3-01"] = top["encontrados_N3-01"].tolist()
    aud["top10_bloques_encontrados_N0-02"] = top["encontrados_N0-02"].tolist()
    aud["familia_mediana_encontrados_N3-01"] = float(prin["encontrados_N3-01"].median())
    aud["top10_gana_senuelos"] = int((top["espec_comb_ic_bajo"] > 1).sum())
    aud["familia_gana_senuelos"] = int((prin["espec_comb_ic_bajo"] > 1).sum())
    # plan B (TC-04): suma de −log10 p (fijas) de los 5 primeros frente a las réplicas
    try:
        rep = np.load(dest / "replicas_top5-CB-01-ficha_QU10001.npy")
        real5 = float(np.sort(prin["orden_fijas"].to_numpy(float))[::-1][:5].sum())   # mismo estadístico que las réplicas
        aud["plan_b_TC04"] = {"suma_real": real5, "p": float((1 + np.sum(rep >= real5 - 1e-12)) / (len(rep) + 1))}
    except FileNotFoundError:
        aud["plan_b_TC04"] = "sin réplicas guardadas"
    try:
        sens = sensibilidad(a.tamano, prin, list(top["unidad_id"]))
        sens.to_csv(dest / "sensibilidad.csv", index=False, encoding="utf-8")
        s_top = sens[sens["en_top10_principal"] & (sens["plantilla"] == "ficha_QU10001")]
        sb = s_top[s_top["corrida"] == "bc"]
        aud["sensibilidad_top10_q_lt_020_bc"] = sb.groupby("nulo")["q_bh"].apply(lambda v: int((v < 0.2).sum())).to_dict()
        aud["sensibilidad_top10_siguen_en_top10"] = {f"{c}|{n}": int((g["puesto"] <= 10).sum())
                                                     for (c, n), g in s_top.groupby(["corrida", "nulo"])}
        sall = sens[(sens["corrida"] == "bc") & (sens["plantilla"] == "ficha_QU10001")]
        aud["sensibilidad_n_q_lt_005_bc"] = sall.groupby("nulo")["q_bh"].apply(lambda v: int((v < 0.05).sum())).to_dict()
        aud["top10_con_2_grupos_o_menos"] = int((top["n_grupos"] <= 2).sum())
    except SystemExit as e:
        aud["sensibilidad"] = f"falta: {e}"
    (dest / "auditoria.json").write_text(json.dumps(aud, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    # ---------------- tabla metricas (contrato de la demo) ----------------
    ahora = datetime.now(timezone.utc)
    idx = f"E4-CB-01-oficial-{a.tamano}"
    filas = []
    for _, rr in prin.iterrows():
        sub = f"unidad={rr['unidad_id']}"
        d = rr.to_dict()
        filas.append({"id_experimento": idx, "idea_id": "CB-01", "metrica": "especificidad", "subconjunto": sub,
                      "valor": d.get("espec_comb"), "ic_bajo": d.get("espec_comb_ic_bajo"), "ic_alto": d.get("espec_comb_ic_alto"),
                      "n": int(np.nan_to_num(d.get("n_senuelos") or 0)), "umbral": 1.0,
                      "aprobado": bool(np.nan_to_num(d.get("espec_comb_ic_bajo") or 0) > 1),
                      "compuerta": "ninguna", "fecha_utc": ahora})
        filas.append({"id_experimento": idx, "idea_id": "CB-01", "metrica": "LR_fuera" if d["LR_fuera"] else "LR", "subconjunto": sub,
                      "valor": None if d["LR_fuera"] else d["LR"], "ic_bajo": d["LR_ic_bajo"], "ic_alto": d["LR_ic_alto"],
                      "n": 0, "umbral": None, "aprobado": None, "compuerta": "ninguna", "fecha_utc": ahora})
    pq.write_table(esquemas.a_tabla(filas, esquemas.METRICAS), SAL / "agregado" / f"metricas-{idx}.parquet")

    # ---------------- top10.md (privado) ----------------
    lin = [f"# Top 10 preliminar — CB-01 con la ficha QU10001 (corpus oficial, {a.tamano})", "",
           "PRIVADO: no se muestra ni se publica antes del evento.", "",
           f"m = {aud['m']} fichas; q < 0,05: {aud['n_q_lt_005']}; q < 0,20: {aud['n_q_lt_020']}; p_maxT < 0,05: {aud['n_pmaxt_lt_005']}.", ""]
    lin.append("| # | ficha | KH | museo | cuerdas | p comb (BC) | q | p maxT | bits | espec. [IC] | fdr Efron | LR | q papel | N1-12 | N4-09 | clase |")
    lin.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for _, t in top.iterrows():
        d = t.to_dict()
        lin.append(f"| {d['puesto_td06']} | {d['unidad_id']} | {d.get('codigos_kh','')} | {d.get('museo','')} | {d['n_cuerdas']} | "
                   f"{d['p_comb']:.2e} | {d['q_bh']:.3f} | {d['p_maxt']:.3f} | {d['bits']:.1f} | "
                   f"{d.get('espec_comb', np.nan):.2f} [{d.get('espec_comb_ic_bajo', np.nan):.2f}; {d.get('espec_comb_ic_alto', np.nan):.2f}] | "
                   f"{d['lfdr_efron']:.2f} | {d['LR_escala']} | {d['q_papel']:.3f} | {d['puesto_N1-12']:.0f} | {d['puesto_N4-09']:.0f} | "
                   f"{d['clase_preliminar']} |")
    lin += ["", "Auditoría: `auditoria.json` en esta carpeta."]
    (dest / "top10.md").write_text("\n".join(lin) + "\n", encoding="utf-8")
    print(json.dumps(aud, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
