"""Etapa 5: junta el multiverso, el bootstrap y «dejar uno fuera» en la tabla por candidato y el resumen.

Uso:  python herramientas/analizar_5.py

Lee `salidas/etapa5/` (multiverso_rankings, bootstrap_rankings, fuera_filas, referencia_B200) y escribe ahí mismo (fuera de git):
`tabla_candidatos.csv`, `curva_especificacion.csv`, `acuerdo_configuraciones.csv`, `quien_entra_al_top5.csv`, `bootstrap_fichas.csv`,
`uno_fuera_candidatos.csv`, `sin_un_rasgo.csv`, `resumen.json`. Los veredictos usan los umbrales del preregistro (`etapa_5.veredicto_de_robustez`).
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "herramientas"))

from quipu_lab import robustez as R  # noqa: E402
import robustez_5 as T  # noqa: E402

SAL = T.SAL
OUT = SAL if not T.SUF else SAL / ("complementario" + T.SUF)
OUT.mkdir(parents=True, exist_ok=True)
UMBRAL_SOLIDO = 0.80
UMBRAL_INTERMEDIO = 0.50


_PARES = None


def _pares():
    global _PARES
    if _PARES is None:
        import top10_4
        _PARES = top10_4.pares_td06(None)
    return _PARES


def top(rk: pd.DataFrame, k: int) -> list[str]:
    """Los k primeros que ocupan puesto (TD-06: un gemelo, un duplicado o un fragmento no ocupa un segundo puesto)."""
    import top10_4
    g = rk[rk["puesto"].notna()].sort_values("puesto")
    g = g.assign(codigo_qu=g["unidad_id"].str.split("/").str[0])
    g = top10_4.colapsar_td06(g[["unidad_id", "codigo_qu"]], _pares())
    return list(g[g["ocupa_puesto"]]["unidad_id"])[:k]


def pct(a) -> float:
    return float(np.mean(a)) if len(a) else float("nan")


def main() -> None:
    cand = T.candidatos()
    ids = list(cand["unidad_id"])
    mv = pd.read_parquet(SAL / f"multiverso_rankings{T.SUF}.parquet")
    cfgs = {c["nombre"]: c for c in json.loads((SAL / "multiverso_configs.json").read_text(encoding="utf-8"))}
    for n in R.NO_INFORMATIVAS:   # revisión independiente: dan exactamente el ranking de la principal (se comprueba abajo)
        cfgs[n]["duplicada_de"] = "P0-principal"
    unicas = [n for n, c in cfgs.items() if not c.get("duplicada_de")]
    curva = [n for n in unicas if cfgs[n]["familia"] != "lectura"]
    res: dict = {"configuraciones": len(cfgs), "sin_repetir": len(unicas), "en_la_curva": len(curva)}

    por_cfg = {n: g.set_index("unidad_id") for n, g in mv.groupby("configuracion")}
    for n in R.NO_INFORMATIVAS:
        a, b = por_cfg[n]["puntaje"], por_cfg["P0-principal"]["puntaje"].reindex(por_cfg[n].index)
        res.setdefault("no_informativas_iguales_a_la_principal", {})[n] = bool(np.allclose(a.fillna(-99), b.fillna(-99)))
    top5 = {n: top(g.reset_index(), 5) for n, g in por_cfg.items()}
    top10 = {n: top(g.reset_index(), 10) for n, g in por_cfg.items()}

    # --- la principal contra el top 5 de la etapa 4 --------------------------------------------------------------
    et4 = list(cand[cand["grupo"] == "top10"].sort_values("puesto_etapa4")["unidad_id"])   # puesto antes de juntar gemelos; ninguno ocupa dos (etapa 4)
    res["principal_B1000_top5"] = top5["P0-principal"]
    res["etapa4_top5"] = et4[:5]
    res["principal_vs_etapa4_jaccard_top5"] = R.jaccard(top5["P0-principal"], et4[:5])
    res["principal_vs_etapa4_jaccard_top10"] = R.jaccard(top10["P0-principal"], et4[:10])
    res["principal_vs_etapa4_rbo_top10"] = R.rbo(top10["P0-principal"], et4[:10])

    # --- curva de especificación ---------------------------------------------------------------------------------
    filas = []
    for u in sorted(set().union(*[set(top5[n]) for n in curva]) | set(ids)):
        rangos = [por_cfg[n]["puesto"].get(u, np.nan) for n in curva]
        hay = [r for r in rangos if not np.isnan(r)]
        n5 = sum(u in top5[n] for n in curva)
        n10 = sum(u in top10[n] for n in curva)
        filas.append({"unidad_id": u, "candidato": u in ids, "n_configs": len(curva), "n_con_puesto": len(hay), "n_top5": n5,
                      "pct_top5": n5 / len(curva), "pct_top10": n10 / len(curva),
                      "puesto_mediano": float(np.median(hay)) if hay else np.nan,
                      "puesto_min": float(min(hay)) if hay else np.nan, "puesto_max": float(max(hay)) if hay else np.nan})
    quien = pd.DataFrame(filas).sort_values(["pct_top5", "pct_top10"], ascending=False)
    quien.head(40).to_csv(OUT / "quien_entra_al_top5.csv", index=False)
    quien_idx = quien.set_index("unidad_id")

    # --- acuerdo entre configuraciones ---------------------------------------------------------------------------
    ac = []
    for n in unicas:
        ac.append({"configuracion": n, "familia": cfgs[n]["familia"], "jaccard_top5": R.jaccard(top5[n], top5["P0-principal"]),
                   "rbo_top5": R.rbo(top5[n], top5["P0-principal"]), "jaccard_top10": R.jaccard(top10[n], top10["P0-principal"]),
                   "top5": ";".join(top5[n])})
    ac = pd.DataFrame(ac)
    ac.to_csv(OUT / "acuerdo_configuraciones.csv", index=False)
    en_curva = [n for n in unicas if n in curva]
    par = [(R.jaccard(top5[a], top5[b]), R.rbo(top5[a], top5[b])) for a, b in combinations(en_curva, 2)]
    res["acuerdo_entre_pares"] = {"pares": len(par), "jaccard_medio": float(np.mean([p[0] for p in par])), "jaccard_min": float(np.min([p[0] for p in par])),
                                  "rbo_medio": float(np.mean([p[1] for p in par])), "rbo_min": float(np.min([p[1] for p in par]))}
    res["acuerdo_contra_la_principal"] = {"jaccard_medio": float(ac[ac["configuracion"].isin(en_curva) & (ac["configuracion"] != "P0-principal")]["jaccard_top5"].mean()),
                                          "rbo_medio": float(ac[ac["configuracion"].isin(en_curva) & (ac["configuracion"] != "P0-principal")]["rbo_top5"].mean())}
    fam = ac.groupby("familia")[["jaccard_top5", "rbo_top5"]].agg(["mean", "min"]).round(3)
    res["acuerdo_por_familia"] = {k: {"jaccard_medio": float(v[("jaccard_top5", "mean")]), "jaccard_min": float(v[("jaccard_top5", "min")]),
                                      "rbo_medio": float(v[("rbo_top5", "mean")])} for k, v in fam.iterrows()}
    # ruido de semilla (principal + 4) y NV-07 (vacío, cero, rango)
    sem = ["P0-principal"] + [n for n in unicas if cfgs[n]["familia"] == "semilla"]
    ps = [R.jaccard(top5[a], top5[b]) for a, b in combinations(sem, 2)]
    res["semillas"] = {"n": len(sem), "jaccard_medio": float(np.mean(ps)), "jaccard_min": float(np.min(ps)),
                       "en_todas_las_semillas": sorted(set.intersection(*[set(top5[n]) for n in sem]))}
    nv = ["P0-principal"] + [n for n in unicas if cfgs[n]["familia"] == "sin_nudos"]
    pn = {f"{a}|{b}": R.jaccard(top5[a], top5[b]) for a, b in combinations(nv, 2)}
    res["NV-07"] = {"jaccard_top5": pn, "top5": {n: top5[n] for n in nv}}
    # lecturas alternativas
    lec = {}
    for n in unicas:
        if cfgs[n]["familia"] == "lectura":
            g = por_cfg[n]
            perdidos = [u for u in ids if u not in g.index]
            lec[n] = {"fichas": int(len(g)), "jaccard_top5": R.jaccard(top5[n], top5["P0-principal"]), "rbo_top5": R.rbo(top5[n], top5["P0-principal"]),
                      "jaccard_top10": R.jaccard(top10[n], top10["P0-principal"]), "top5": top5[n], "candidatos_ausentes": perdidos,
                      "candidatos_en_top5": [u for u in ids if u in top5[n]]}
            comunes = [u for u in ids if u in g.index]
            cambio = [(abs(g["puesto"][u] - por_cfg["P0-principal"]["puesto"][u]), u) for u in comunes
                      if not np.isnan(g["puesto"][u]) and not np.isnan(por_cfg["P0-principal"]["puesto"].get(u, np.nan))]
            lec[n]["candidato_que_mas_cambia"] = max(cambio)[1] if cambio else None
            lec[n]["cambio_de_puesto"] = float(max(cambio)[0]) if cambio else None
    res["lecturas"] = lec

    # --- bootstrap ---------------------------------------------------------------------------------------------
    ref = pd.read_parquet(SAL / "referencia_B200.parquet")
    ref_top5, ref_top10 = top(ref, 5), top(ref, 10)
    res["referencia_B200_top5"] = ref_top5
    bs = pd.read_parquet(SAL / "bootstrap_rankings.parquet")
    nrep = int(bs["rep"].nunique())
    res["bootstrap_replicas"] = nrep
    b5 = {r: top(g, 5) for r, g in bs.groupby("rep")}
    res["bootstrap_jaccard_top5_contra_referencia"] = {"medio": float(np.mean([R.jaccard(v, ref_top5) for v in b5.values()])),
                                                       "rbo_medio": float(np.mean([R.rbo(v, ref_top5) for v in b5.values()]))}
    pv = bs.pivot(index="rep", columns="unidad_id", values="puesto")
    b10 = {r: top(g, 10) for r, g in bs.groupby("rep")}
    m5 = pd.Series({u: np.mean([u in v for v in b5.values()]) for u in pv.columns})
    m10 = pd.Series({u: np.mean([u in v for v in b10.values()]) for u in pv.columns})
    fb = pd.DataFrame({"pct_top5": m5, "pct_top10": m10, "puesto_p2_5": pv.quantile(0.025),
                       "puesto_mediano": pv.median(), "puesto_p97_5": pv.quantile(0.975)}).sort_values("pct_top5", ascending=False)
    fb.head(40).to_csv(OUT / "bootstrap_fichas.csv")
    # diferencia 5.º - 6.º (identidades fijas: las de la referencia sin ruido y las de la etapa 4)
    pu = bs.pivot(index="rep", columns="unidad_id", values="puntaje")
    dif = {}
    for etiqueta, lista in (("referencia_B200", ref_top5 + top(ref, 6)[5:]), ("etapa4", et4[:6])):
        a, b = lista[4], lista[5]
        d = (pu[a] - pu[b]).dropna()
        dif[etiqueta] = {"quinto": a, "sexto": b, "media": float(d.mean()), "ic95": [float(d.quantile(0.025)), float(d.quantile(0.975))],
                         "fraccion_quinto_mayor": float((d > 0).mean())}
    # y la diferencia entre el puntaje del puesto 5 y el del puesto 6 de cada réplica (siempre ≥ 0)
    ordenado = bs.sort_values(["rep", "puesto"])
    d56 = ordenado[ordenado["puesto"].isin([5, 6])].pivot(index="rep", columns="puesto", values="puntaje")
    dif["puestos_5_y_6_de_cada_replica"] = {"media": float((d56[5] - d56[6]).mean()), "ic95": [float((d56[5] - d56[6]).quantile(0.025)),
                                            float((d56[5] - d56[6]).quantile(0.975))]}
    res["diferencia_5_6"] = dif

    # --- dejar uno fuera -----------------------------------------------------------------------------------------
    fu = pd.read_parquet(SAL / "fuera_filas.parquet")
    refi = ref.set_index("unidad_id")
    sin = []
    for (ur, cuerda), g in fu.groupby(["unidad_real", "cuerda"]):
        w = g.pivot_table(index="unidad_id", columns="entrada", values=["p", "z"], aggfunc="first", dropna=False)
        w.columns = [f"{a}_{b}" for a, b in w.columns]
        rk = R.ranking(w)
        sc = float(rk["puntaje"].iloc[0]) if rk["puntaje"].notna().any() else np.nan
        otros = refi[refi.index != ur]["puntaje"].dropna()
        puesto = 1 + int((otros > sc).sum()) if not np.isnan(sc) else np.nan
        sin.append({"unidad_id": ur, "cuerda": int(cuerda), "puntaje": sc, "puesto": puesto})
    sin = pd.DataFrame(sin)
    sin.to_csv(OUT / "uno_fuera_detalle.csv", index=False)

    # --- sin un rasgo (una entrada de CB-01 a la vez, con la principal B = 1000) -----------------------------------
    w0 = por_cfg["P0-principal"]
    w0 = w0[[c for c in w0.columns if c.startswith(("p_", "z_"))]]
    rasgo = {}
    for quitar in R.ENTRADAS:
        ent = tuple(e for e in R.ENTRADAS if e != quitar)
        rk = R.ranking(w0, ent, (1.0, 1.0))
        rasgo[quitar] = rk["puesto"]
    rasgo = pd.DataFrame(rasgo)
    rasgo.loc[[u for u in ids if u in rasgo.index]].to_csv(OUT / "sin_un_rasgo.csv")

    # --- tabla por candidato -------------------------------------------------------------------------------------
    p0 = por_cfg["P0-principal"]["puesto"]
    papel = por_cfg["plantilla-papel_1549"]["puesto"]
    rows = []
    for _, c in cand.iterrows():
        u = c["unidad_id"]
        q = quien_idx.loc[u] if u in quien_idx.index else None
        s = sin[sin["unidad_id"] == u]
        b = fb.loc[u] if u in fb.index else None
        pvu = pv[u] if u in pv.columns else pd.Series(dtype=float)
        pb5 = float(m5.get(u, np.nan))
        pb10 = float(m10.get(u, np.nan))
        pc5 = float(q["pct_top5"]) if q is not None else 0.0
        refpos = float(refi["puesto"].get(u, np.nan))
        # solo cuenta como «salida» si el candidato estaba dentro sin quitar nada (misma referencia B = 200); sin puntaje cuenta como salida
        fuera10 = int(((s["puesto"] > 10) | s["puesto"].isna()).sum()) if refpos <= 10 else 0
        fuera5 = int(((s["puesto"] > 5) | s["puesto"].isna()).sum()) if refpos <= 5 else 0
        sin_puntaje = int(s["puesto"].isna().sum())
        sol = pc5 >= UMBRAL_SOLIDO and pb5 >= UMBRAL_SOLIDO and fuera10 == 0
        inter = pc5 >= UMBRAL_INTERMEDIO and pb5 >= UMBRAL_INTERMEDIO
        peor = s.loc[s["puesto"].idxmax()] if len(s) and s["puesto"].notna().any() else None
        rows.append({
            "unidad_id": u, "grupo": c["grupo"], "encontrados_N3-01": c["encontrados_N3-01"], "puesto_etapa4": c["puesto_etapa4"],
            "puesto_P0_B1000": p0.get(u, np.nan), "puesto_papel": papel.get(u, np.nan), "puesto_ref_B200": refpos,
            "pct_top5_multiverso": pc5, "pct_top10_multiverso": float(q["pct_top10"]) if q is not None else 0.0,
            "puesto_min_multiverso": q["puesto_min"] if q is not None else np.nan, "puesto_max_multiverso": q["puesto_max"] if q is not None else np.nan,
            "pct_top5_bootstrap": pb5, "pct_top10_bootstrap": pb10,
            "puesto_boot_p2_5": float(b["puesto_p2_5"]) if b is not None else np.nan, "puesto_boot_mediano": float(b["puesto_mediano"]) if b is not None else np.nan,
            "puesto_boot_p97_5": float(b["puesto_p97_5"]) if b is not None else np.nan,
            "cuerdas": int(len(s)), "quitar_cuerda_sin_puntaje": sin_puntaje, "quitar_cuerda_saca_del_top5": fuera5, "quitar_cuerda_saca_del_top10": fuera10,
            "peor_puesto_sin_una_cuerda": float(peor["puesto"]) if peor is not None else np.nan,
            "cuerda_mas_influyente": int(peor["cuerda"]) + 1 if peor is not None else np.nan,
            "puesto_sin_N3-01": rasgo["N3-01"].get(u, np.nan), "puesto_sin_N0-02": rasgo["N0-02"].get(u, np.nan), "puesto_sin_N1-24": rasgo["N1-24"].get(u, np.nan),
            "veredicto": "sólido" if sol else ("intermedio" if inter else "frágil")})
    tc = pd.DataFrame(rows)
    tc.to_csv(OUT / "tabla_candidatos.csv", index=False)
    curva_df = quien[quien["candidato"]]
    curva_df.to_csv(OUT / "curva_especificacion.csv", index=False)
    res["veredictos"] = tc.set_index("unidad_id")["veredicto"].to_dict()
    (OUT / "resumen.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(tc[["unidad_id", "grupo", "puesto_etapa4", "puesto_P0_B1000", "pct_top5_multiverso", "pct_top5_bootstrap", "quitar_cuerda_saca_del_top10", "veredicto"]].to_string())
    print(json.dumps({k: v for k, v in res.items() if k not in ("lecturas",)}, ensure_ascii=False, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
