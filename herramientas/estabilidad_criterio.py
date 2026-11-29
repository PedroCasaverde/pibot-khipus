"""Estabilidad del top 5 FINAL (el del criterio), no solo del orden por p, y dos comprobaciones posteriores (28-nov).

Uso:  python -I herramientas/estabilidad_criterio.py      (después de m1_seleccion.py y robustez_5.py; tarda segundos)

Las columnas «top 5 en el bootstrap» y «top 5 en el multiverso» de la entrega miden el orden por p de CB-01, no el criterio
que elige el top 5 final (jurado simulado, punto F). Aquí se recalcula el criterio (`m1_seleccion.criterio`, sin cambios) en
cada réplica del bootstrap (300, `salidas/etapa5/bootstrap_rankings.parquet`) y en cada configuración del multiverso que entra
en la curva (35, B = 5000, `salidas/etapa5/multiverso_rankings_B5000.parquet`). Lo que SÍ cambia en cada réplica o
configuración: el p combinado, y con él S (puesto por p) y el filtro (q < 0,20, BH sobre los p de esa réplica). Lo que NO
cambia, porque esas salidas no lo traen: E (listas falsas), K (bloques) y G (grupos o color), que quedan en su valor principal.
Por eso es una medida parcial: mide cuánto mueve el ruido o el análisis la parte de «señal» del criterio. Dos versiones:

* `filtro_de_la_replica`: el filtro q < 0,20 se recalcula en cada réplica (con B = 200 en el bootstrap el p no baja de
  1/201, así que el filtro casi nunca se pasa: ver `pasan_filtro`);
* `filtro_fijo`: entran las 10 fichas que pasan el filtro en el análisis principal; solo S cambia.

Además (comprobaciones posteriores, no cambian nada):

* **Prueba de los cinco mejores (TC-04):** qué fichas suman los 5 mayores estadísticos del corpus real (corridas fijas de
  2000 barajadas, `orden_fijas`, como `top10_4.py`) y cuántas de ellas están en el top 5 final;
* **Santa:** el puesto en el ranking de CB-01 de los seis quipus de Santa que Medrano y Urton (2018) emparejaron con el padrón
  de Corongo de 1670 (lista de `quipu_lab/controles.py`, tomada de FitzPatrick, 2024). No es un control positivo del método:
  ese emparejamiento se basa en grupos de seis cuerdas y colores, no en las sumas de Huánuco que busca CB-01.

Escribe (fuera de git, lleva códigos): `salidas/m1/estabilidad_criterio.csv`, `salidas/m1/control_santa.csv` y
`salidas/m1/estabilidad_criterio.json`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "herramientas"))

import analizar_4 as an  # noqa: E402  (el mismo BH que la etapa 4)
import m1_seleccion as m1  # noqa: E402  (la misma función del criterio; no se modifica)
from quipu_lab.controles import SANTA_QUIPUS  # noqa: E402

SAL = RAIZ / "salidas"
DEST = SAL / "m1"
NO_INFORMATIVAS = ("nucleo-N0-02", "cuerdas-no-colgantes-dentro")   # repetidas de la principal (preregistro, cambios de la etapa 5)


def top5_en(t: pd.DataFrame, p: pd.Series, filtro_fijo: bool) -> tuple[list[str], int]:
    """Top 5 del criterio con el p combinado `p` (indexado por unidad_id); E, K y G quedan como en `t`."""
    r = t.copy()
    r["p_comb"] = r["unidad_id"].map(p)
    if not filtro_fijo:
        r["q_bh"] = an.bh(r["p_comb"].to_numpy(float))
    top, pob = m1.criterio(r, "pct_CB-01", "g_grupos_o_color")
    return list(top["unidad_id"]), int(pob["pasa_compuerta"].sum())


def resumir(listas: list[list[str]], final: list[str], gate: list[str]) -> dict:
    n = len(listas)
    frec = {u: sum(u in L for L in listas) / n for u in gate}
    jac = [len(set(L) & set(final)) / len(set(L) | set(final)) for L in listas]
    return {"n": n, "frec": frec, "igual_al_final": sum(set(L) == set(final) for L in listas) / n,
            "jaccard_medio": float(np.mean(jac)), "comunes_medio": float(np.mean([len(set(L) & set(final)) for L in listas]))}


def main() -> int:
    t = pd.read_parquet(DEST / "familia_m1.parquet")
    pre = pd.read_csv(DEST / "top5_criterio.csv")
    final = list(pre["unidad_id"])
    top0, pob0 = m1.criterio(t, "pct_CB-01", "g_grupos_o_color")
    assert list(top0["unidad_id"]) == final, "no se reproduce el top 5 preregistrado"
    gate = list(pob0.loc[pob0["pasa_compuerta"], "unidad_id"])

    # --- bootstrap con ruido de lectura (300 réplicas, B = 200) ---
    bo = pd.read_parquet(SAL / "etapa5" / "bootstrap_rankings.parquet")
    res: dict = {}
    salida = {}
    for nombre, fijo in (("filtro_de_la_replica", False), ("filtro_fijo", True)):
        listas, pasan = [], []
        for _, g in bo.groupby("rep"):
            L, k = top5_en(t, g.set_index("unidad_id")["p_comb"], fijo)
            listas.append(L)
            pasan.append(k)
        res[f"bootstrap_{nombre}"] = resumir(listas, final, gate) | {
            "pasan_filtro_mediana": float(np.median(pasan)), "replicas_con_5_o_mas_en_el_filtro": int(np.sum(np.array(pasan) >= 5))}
        salida[f"bootstrap_{nombre}"] = res[f"bootstrap_{nombre}"]["frec"]

    # --- multiverso (las 35 configuraciones de la curva, B = 5000) ---
    cfgs = json.loads((SAL / "etapa5" / "multiverso_configs.json").read_text(encoding="utf-8"))
    curva = [c["nombre"] for c in cfgs
             if not c.get("duplicada_de") and c["nombre"] not in NO_INFORMATIVAS and c["familia"] != "lectura"]
    assert len(curva) == 35, len(curva)
    mv = pd.read_parquet(SAL / "etapa5" / "multiverso_rankings_B5000.parquet")
    for nombre, fijo in (("filtro_de_la_replica", False), ("filtro_fijo", True)):
        listas, pasan = [], []
        for c in curva:
            L, k = top5_en(t, mv[mv["configuracion"] == c].set_index("unidad_id")["p_comb"], fijo)
            listas.append(L)
            pasan.append(k)
        res[f"multiverso_{nombre}"] = resumir(listas, final, gate) | {"pasan_filtro_mediana": float(np.median(pasan))}
        salida[f"multiverso_{nombre}"] = res[f"multiverso_{nombre}"]["frec"]

    tab = pob0[pob0["pasa_compuerta"]][["puesto", "unidad_id", "P"]].rename(columns={"puesto": "puesto_cb01", "P": "P_principal"})
    tab.insert(0, "puesto_top5_preregistrado", tab["unidad_id"].map({u: i + 1 for i, u in enumerate(final)}))
    for k, frec in salida.items():
        tab[f"frec_top5_criterio_{k}"] = tab["unidad_id"].map(frec)
    tab.to_csv(DEST / "estabilidad_criterio.csv", index=False)
    for k in salida:
        res[k]["frec_por_candidato"] = {i + 1: round(res[k]["frec"][u], 3) for i, u in enumerate(final)}
        res[k]["frec_fuera_del_top5"] = {int(r.puesto_cb01): round(res[k]["frec"][r.unidad_id], 3)
                                         for r in tab[tab["puesto_top5_preregistrado"].isna()].itertuples()}
        del res[k]["frec"]

    # --- prueba de los cinco mejores (TC-04): quiénes suman ---
    cinco = t.sort_values("orden_fijas", ascending=False).head(5)
    suma = float(cinco["orden_fijas"].sum())
    tc = json.loads((SAL / "etapa6" / "resumen.json").read_text(encoding="utf-8"))["TC04"]
    assert abs(suma - tc["suma_real"]) < 1e-9, "la suma de los 5 mayores no es la de la etapa 4"
    res["TC04"] = {"suma_real": suma, "p": tc["p"], "puestos_cb01_de_los_cinco": sorted(int(x) for x in cinco["puesto"]),
                   "candidatos_finales_entre_los_cinco": [i + 1 for i, u in enumerate(final) if u in set(cinco["unidad_id"])]}

    # --- Santa (Medrano y Urton, 2018): puesto en el ranking de CB-01 ---
    s = t[t["codigo_kh"].isin(SANTA_QUIPUS)].copy()
    orden_P = {u: i + 1 for i, u in enumerate(pob0["unidad_id"])}
    s["puesto_criterio"] = s["unidad_id"].map(orden_P)
    s = s.sort_values("puesto")[["puesto", "unidad_id", "q_bh", "p_comb", "p_maxt", "n_cuerdas", "encontrados_N3-01", "puesto_criterio"]]
    s.to_csv(DEST / "control_santa.csv", index=False)
    res["santa"] = {"en_la_familia": int(len(s)), "de_6": len(SANTA_QUIPUS), "fichas_en_el_ranking": int(len(t)),
                    "puestos_cb01": [int(x) for x in s["puesto"]], "pasan_filtro": int((s["q_bh"] < 0.20).sum()),
                    "q_minimo": float(s["q_bh"].min()), "con_6_bloques": int((s["encontrados_N3-01"] == 6).sum())}

    (DEST / "estabilidad_criterio.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(tab.to_string(index=False))
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
