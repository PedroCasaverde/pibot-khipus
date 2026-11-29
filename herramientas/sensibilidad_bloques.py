"""Sensibilidad del criterio del top 5 a los bloques que dependen de cuerdas sin nudos (pedido del jurado simulado, 28-nov).

Uso:  python -I herramientas/sensibilidad_bloques.py      (después de m1_seleccion.py; no corre barajadas, tarda segundos)

En el criterio del top 5 (preregistro, m1_seleccion_top5.criterio_top5), K = bloques encontrados por la cadena larga (N3-01)
dividido entre 6. Ese conteo incluye bloques que solo cierran si una cuerda sin nudos tuviera cierto valor. Aquí se recalcula
el criterio con la MISMA función (`m1_seleccion.criterio`, que no se modifica) cambiando solo el conteo de bloques:

* `principal`: el del preregistro (todos los bloques encontrados). Debe reproducir `salidas/m1/top5_criterio.csv`;
* `sin_vacias`: solo los bloques sin cuerdas sin nudos («cuadran» y «se acercan» de `fichas_6.clasificar_bloques`);
* `solo_cuadran`: solo los bloques sin cuerdas sin nudos y con error de 2 % o menos («cuadran»).

S, E y G no cambian. **El top 5 preregistrado no cambia:** esto es una sensibilidad posterior que se reporta al lado.

Lee `salidas/m1/familia_m1.parquet` y `salidas/m1/top5_criterio.csv`. Escribe (fuera de git, lleva códigos):
`salidas/m1/sensibilidad_bloques.csv` (una fila por ficha que pasa la compuerta q < 0,20) y `sensibilidad_bloques.json`.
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

import fichas_6 as f6  # noqa: E402  (la misma separación cuadran / se acercan / con vacías que las fichas de evidencia)
import m1_seleccion as m1  # noqa: E402  (la misma función del criterio; no se modifica)

SAL = RAIZ / "salidas" / "m1"
VARIANTES = ("principal", "sin_vacias", "solo_cuadran")


def contar_bloques(evid_json) -> dict:
    """Cuántos bloques encontrados por N3-01 hay de cada tipo, a partir de la evidencia guardada por el motor."""
    b3 = [b for b in json.loads(evid_json or "[]") if b.get("encontrado")]
    cb = f6.clasificar_bloques(b3)
    return {"bloques_total": len(b3), "bloques_cuadran": len(cb["cuadran"]), "bloques_cerca": len(cb["cerca"]),
            "bloques_vacias": len(cb["vacias"])}


def conteo(t: pd.DataFrame, variante: str) -> pd.Series:
    if variante == "principal":
        return t["encontrados_N3-01"]
    if variante == "sin_vacias":
        return t["bloques_cuadran"] + t["bloques_cerca"]
    if variante == "solo_cuadran":
        return t["bloques_cuadran"]
    raise ValueError(variante)


def main() -> int:
    fam = pd.read_parquet(SAL / "familia_m1.parquet")
    cnt = pd.DataFrame([contar_bloques(e) for e in fam["evid__N3-01"]], index=fam.index)
    fam = pd.concat([fam, cnt], axis=1)
    # El conteo del motor y el de la evidencia tienen que ser el mismo (si no, la evidencia no es la del ranking).
    distintos = int((fam["encontrados_N3-01"].fillna(0).astype(int) != fam["bloques_total"]).sum())
    assert distintos == 0, f"{distintos} fichas con encontrados_N3-01 distinto de los bloques de la evidencia"

    pre = pd.read_csv(SAL / "top5_criterio.csv")
    res: dict = {"variantes": {}}
    tabla = None
    for v in VARIANTES:
        t = fam.copy()
        t["encontrados_N3-01"] = conteo(fam, v)
        top, pob = m1.criterio(t, "pct_CB-01", "g_grupos_o_color")
        if v == "principal":   # comprobación: la misma función con el mismo K reproduce el top 5 preregistrado
            assert list(top["unidad_id"]) == list(pre["unidad_id"]), "no se reproduce el top 5 preregistrado"
            assert np.allclose(top["P"].to_numpy(float), pre["P"].to_numpy(float), rtol=0, atol=1e-9), "no se reproduce P"
        comp = pob[pob["pasa_compuerta"]].copy()
        comp[f"orden_{v}"] = np.arange(1, len(comp) + 1)
        comp[f"en_top5_{v}"] = comp["unidad_id"].isin(top["unidad_id"])
        comp = comp.rename(columns={"K": f"K_{v}", "P": f"P_{v}"})
        cols = ["unidad_id", f"K_{v}", f"P_{v}", f"orden_{v}", f"en_top5_{v}"]
        if tabla is None:
            cols = ["puesto", "unidad_id", "codigo_qu", "q_bh", "S", "E", "G", "bloques_total", "bloques_cuadran",
                    "bloques_cerca", "bloques_vacias"] + cols[1:]
            tabla = comp[cols].rename(columns={"puesto": "puesto_cb01"})
        else:
            tabla = tabla.merge(comp[cols], on="unidad_id", how="left")
        res["variantes"][v] = {"top5_puestos_cb01": top["puesto"].astype(int).tolist(), "top5_P": top["P"].round(4).tolist()}

    pre_ids = list(pre["unidad_id"])
    tabla.insert(1, "puesto_top5_preregistrado", tabla["unidad_id"].map({u: i + 1 for i, u in enumerate(pre_ids)}))
    tabla = tabla.sort_values("orden_principal")
    tabla.to_csv(SAL / "sensibilidad_bloques.csv", index=False)

    for v in VARIANTES[1:]:
        nuevo = set(tabla.loc[tabla[f"en_top5_{v}"], "unidad_id"])
        res["variantes"][v].update({
            "candidatos_que_se_mantienen": [i + 1 for i, u in enumerate(pre_ids) if u in nuevo],
            "candidatos_que_salen": [i + 1 for i, u in enumerate(pre_ids) if u not in nuevo],
            "entran_puestos_cb01": sorted(int(x) for x in tabla.loc[tabla[f"en_top5_{v}"] & tabla["puesto_top5_preregistrado"].isna(),
                                                                   "puesto_cb01"]),
            "primero_del_criterio_puesto_cb01": int(tabla.sort_values(f"orden_{v}").iloc[0]["puesto_cb01"]),
        })
    res["bloques_por_candidato"] = {
        int(r.puesto_top5_preregistrado): {"cuadran": int(r.bloques_cuadran), "se_acercan": int(r.bloques_cerca),
                                           "con_vacias": int(r.bloques_vacias)}
        for r in tabla[tabla["puesto_top5_preregistrado"].notna()].itertuples()}
    res["familia"] = {"fichas": int(len(fam)), "con_6_bloques": int((fam["bloques_total"] == 6).sum()),
                      "con_6_bloques_sin_vacias": int(((fam["bloques_total"] == 6) & (fam["bloques_vacias"] == 0)).sum())}
    (SAL / "sensibilidad_bloques.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(tabla.drop(columns=["codigo_qu"]).to_string(index=False))
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
