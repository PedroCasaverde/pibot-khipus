"""Etapa 6, tareas 1 y 2: ranking final con su clase, lista histórica y tabla `candidatos` de la demo.

Uso (desde la raíz, con el entorno del proyecto):  .venv/Scripts/python.exe -I herramientas/consolidar_6.py [--solo-cb01]

Con `--solo-cb01` (repositorio público, que no lleva la demo): no usa `demo/paquete.py`, así que no escribe la tabla
`candidatos` de la demo (solo la usa la demo, que se entrega aparte), y si faltan los datos externos de museos y lugares
(`salidas/externos/`, etapa 2B, que tampoco van) deja esas columnas sin dato con un aviso. El ranking final, su top 5 y
sus clases son los mismos: no dependen de nada de eso.

Solo LEE resultados de las etapas 4 y 5 y de la tarea M1 (nada se recalcula salvo lo que se dice) y escribe en
`salidas/etapa6/` (privado, fuera de git), en `salidas/candidatos/E4-CB-01-oficial-completa/parte-0.parquet` (contrato de la
demo §3.4) y en `salidas/agregado/metricas-E6-CB-01-oficial-completa.parquet` (métricas de robustez para la demo).

Reglas: sección `etapa_6` de `especificaciones/preregistro.yaml` (escrita antes de correr este script):
- top 5 final = el del criterio preregistrado de la M1, sin cambios;
- clase con la regla del diseño §2: fuerte = (q < 0,05 o p_maxT < 0,05) y ≥ 80 % en el top 5 del bootstrap y gana a los
  señuelos y aguanta con el papel de 1549 y lista histórica ≥ 14 de 20; moderada = q < 0,20 y ≥ 50 % y gana a los señuelos;
  si no, «a revisar»;
- sensibilidad posterior a la M1: G con max(z, 0).
Además (partes rescatadas de la etapa 0B, para las fichas): N0-20 (cuerda de total dentro de un bloque), N3-37 (valores raros
compartidos entre finalistas), TE-15 (repetición periódica) y TE-18 (bordes de grupo en los cortes de los bloques), y los
posibles gemelos con `IndiceDuplicados` (O5).
"""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "demo"))

from quipu_lab import datos  # noqa: E402
from quipu_lab.duplicados import IndiceDuplicados  # noqa: E402

SAL = RAIZ / "salidas"
DEST = SAL / "etapa6"
ID_EXP = "E4-CB-01-oficial-completa"
PUNTOS = ["estilo", "procedencia", "fecha", "escala", "decimal", "bordes_color", "grupos", "completitud",
          "no_duplicado", "revisable"]   # = demo/paquete.PUNTOS_HISTORICOS (se comprueba abajo)
NOMBRE_PUNTO = {
    "estilo": "Estilo inca", "procedencia": "Procedencia", "fecha": "Fecha", "escala": "Escala (unos 4000 hogares)",
    "decimal": "Estructura decimal", "bordes_color": "Colores en los bordes", "grupos": "Grupos físicos",
    "completitud": "Completitud", "no_duplicado": "No es duplicado", "revisable": "Revisable en el museo"}
UMBRAL_GEMELO = (0.1, 8)   # puntaje ≥ 0,1 y ≥ 8 huellas compartidas: mirar a mano (registro O5, revisión de 3C)


# ---------------------------------------------------------------------------------------------------------------------
# Regla de clases (diseño §2, «La regla final»)
# ---------------------------------------------------------------------------------------------------------------------

def clase_de(q: float, p_maxt: float, frec_top5: float, gana_senuelos: bool, aguanta_papel: bool,
             lista_total: float | None) -> str:
    """Devuelve `fuerte`, `moderada` o `a_revisar`. Un dato faltante cuenta como condición no cumplida."""
    def menor(x, u):
        return x is not None and not (isinstance(x, float) and math.isnan(x)) and x < u

    def mayor_igual(x, u):
        return x is not None and not (isinstance(x, float) and math.isnan(x)) and x >= u

    senal_fuerte = menor(q, 0.05) or menor(p_maxt, 0.05)
    if (senal_fuerte and mayor_igual(frec_top5, 0.80) and gana_senuelos and aguanta_papel
            and mayor_igual(lista_total, 14)):
        return "fuerte"
    if menor(q, 0.20) and mayor_igual(frec_top5, 0.50) and gana_senuelos:
        return "moderada"
    return "a_revisar"


def criterio_m1(t: pd.DataFrame, col_G: str) -> pd.DataFrame:
    """Copia fiel de `herramientas/m1_seleccion.criterio` (componentes S, E, K, G), para la sensibilidad de G.
    Devuelve la población que ocupa puesto, ordenada por P, con la marca de la compuerta."""
    t = t.copy()
    m = len(t)
    rk = t["p_comb"].rank(method="min")
    t["S"] = 1 - (rk - 1) / (m - 1)
    t["E"] = t["pct_CB-01"].fillna(0.0)
    t["K"] = t["encontrados_N3-01"].fillna(0) / 6
    g = t[col_G].fillna(0.0).to_numpy(float)
    t["G"] = [(g <= x + 1e-12).mean() for x in g]
    t["P"] = (t[["S", "E", "K", "G"]].sum(axis=1) / 4).round(12)
    pob = t[t["ocupa_puesto"]].copy()
    pob["pasa_compuerta"] = pob["q_bh"] < 0.20
    return pob.sort_values(["P", "p_comb"], ascending=[False, True], kind="mergesort")


def wilson(k: float, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, c - h), min(1.0, c + h))


# ---------------------------------------------------------------------------------------------------------------------
# Partes rescatadas para las fichas (N0-20, N3-37, TE-15, TE-18)
# ---------------------------------------------------------------------------------------------------------------------

def cuerda_de_total(valores: np.ndarray) -> int | None:
    """N0-20: índice (dentro del tramo) de una cuerda cuyo valor es la suma de las demás del tramo, si existe."""
    v = np.asarray(valores, float)
    ok = ~np.isnan(v)
    if ok.sum() < 3:
        return None
    tot = np.nansum(v)
    for i in np.flatnonzero(ok):
        if v[i] > 0 and abs(2 * v[i] - tot) < 1e-9:
            return int(i)
    return None


def repeticion_periodica(valores: np.ndarray, max_lag: int = 12) -> tuple[int, float]:
    """TE-15: el desfase (1..max_lag) con más cuerdas iguales a la de k lugares antes, y esa fracción (pares con valor)."""
    v = np.asarray(valores, float)
    mejor = (0, 0.0)
    for k in range(1, min(max_lag, len(v) - 1) + 1):
        a, b = v[k:], v[:-k]
        ok = ~np.isnan(a) & ~np.isnan(b) & (a > 0)
        if ok.sum() < 6:
            continue
        f = float((a[ok] == b[ok]).mean())
        if f > mejor[1]:
            mejor = (k, f)
    return mejor


def valores_raros_compartidos(corpus: list, ids: list[str], max_quipus: int = 3, min_valor: int = 10) -> pd.DataFrame:
    """N3-37: valores (≥ min_valor) que aparecen en a lo más `max_quipus` quipus del corpus y que comparten dos finalistas."""
    presentes: dict[int, set] = {}
    por_qu: dict[str, set] = {}
    for q in corpus:
        s = {int(x) for x in q.valor[~np.isnan(q.valor)] if x >= min_valor}
        por_qu.setdefault(q.unidad_id, set()).update(s)
        for x in s:
            presentes.setdefault(x, set()).add(q.codigo_qu)
    filas = []
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            comunes = sorted(x for x in por_qu.get(a, set()) & por_qu.get(b, set()) if len(presentes[x]) <= max_quipus)
            filas.append({"a": a, "b": b, "n_raros_comunes": len(comunes), "valores": comunes[:12]})
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------------------------------------------------
# Principal
# ---------------------------------------------------------------------------------------------------------------------

def _externo(nombre: str, columnas: list[str], solo_cb01: bool) -> pd.DataFrame:
    """Tabla de `salidas/externos/` (etapa 2B). En el modo solo CB-01, si falta, una tabla vacía con un aviso."""
    ruta = SAL / "externos" / nombre
    if ruta.exists() or not solo_cb01:
        return pd.read_parquet(ruta)
    print(f"AVISO (modo solo CB-01): falta {ruta.relative_to(SAL.parent)} (datos externos de la etapa 2B, que no van en el "
          "repositorio público): esas columnas quedan sin dato; el top 5 y las clases no dependen de ellas", flush=True)
    return pd.DataFrame({c: pd.Series(dtype=object) for c in columnas})


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Etapa 6: ranking final")
    ap.add_argument("--solo-cb01", action="store_true",
                    help="sin demo/ ni datos externos (repositorio público): no escribe la tabla de la demo")
    solo_cb01 = ap.parse_args(argv).solo_cb01
    paquete = None
    if solo_cb01:
        print("AVISO (modo solo CB-01): sin demo/paquete.py; no se escribe la tabla `candidatos` de la demo "
              "(la demo se entrega aparte)", flush=True)
    else:
        import paquete  # demo/paquete.py: lista de puntos y pedidos de re-inspección automáticos
        assert list(paquete.PUNTOS_HISTORICOS) == PUNTOS, "los puntos de la lista histórica no coinciden con la demo"
    DEST.mkdir(parents=True, exist_ok=True)

    fam = pd.read_parquet(SAL / "m1" / "familia_m1.parquet")
    fam = fam[fam["plantilla"] == "ficha_QU10001"] if "plantilla" in fam else fam
    top5_m1 = pd.read_csv(SAL / "m1" / "top5_criterio.csv")
    comp = pd.read_csv(SAL / "m1" / "compuerta.csv")           # las 10 que pasan la compuerta, ordenadas por P
    rob = pd.read_csv(SAL / "etapa5" / "complementario_B5000" / "tabla_candidatos.csv")
    rob1000 = pd.read_csv(SAL / "etapa5" / "tabla_candidatos.csv")
    boot = pd.read_csv(SAL / "etapa5" / "complementario_B5000" / "bootstrap_fichas.csv", index_col=0)
    curva = pd.read_csv(SAL / "etapa5" / "complementario_B5000" / "curva_especificacion.csv")
    res5 = json.loads((SAL / "etapa5" / "complementario_B5000" / "resumen.json").read_text(encoding="utf-8"))
    aud4 = json.loads((SAL / "etapa4" / "oficial" / "completa" / "auditoria.json").read_text(encoding="utf-8"))
    meta = _externo("d3_metadatos_quipu.parquet", ["codigo_qu", "procedencia_mejor"], solo_cb01).set_index("codigo_qu")
    museos_obj = _externo("d3_museos_objetos.parquet", ["es_khipu", "codigo_qu_corpus", "fuente", "fecha"], solo_cb01)
    museos_obj = museos_obj[museos_obj["es_khipu"].fillna(False).astype(bool) & museos_obj["codigo_qu_corpus"].notna()]
    museos_obj = _externo("d3_museos_objetos.parquet", ["es_khipu", "codigo_qu_corpus", "fuente", "fecha"], solo_cb01)
    museos_obj = museos_obj[museos_obj["es_khipu"] & museos_obj["codigo_qu_corpus"].notna()]
    for col in ("km_a_huanuco_ciudad", "precision"):       # salen de salidas/externos (top10_4.py los lee si están)
        if col not in fam.columns and solo_cb01:
            print(f"AVISO (modo solo CB-01): la familia no trae `{col}` (datos externos): queda sin dato", flush=True)
            fam[col] = np.nan
    n_rep_boot = int(res5.get("bootstrap_replicas", 300)) if isinstance(res5.get("bootstrap_replicas"), (int, float)) else 300

    # 1. orden final: las 10 de la compuerta, en el orden del criterio de la M1 (comprobado contra su top 5)
    comp = comp.sort_values(["P", "q_bh"], ascending=[False, True], kind="mergesort").reset_index(drop=True)
    assert comp["unidad_id"].head(5).tolist() == top5_m1["unidad_id"].tolist(), "la compuerta no reproduce el top 5 de la M1"
    comp["puesto_final"] = np.arange(1, len(comp) + 1)
    comp["en_top5"] = comp["puesto_final"] <= 5
    f = fam.set_index("unidad_id")
    rb = rob.set_index("unidad_id")
    rb1 = rob1000.set_index("unidad_id")

    # sensibilidad de G con max(z, 0) (posterior a la M1; no cambia la lista)
    t = fam.copy()
    t["g_pos"] = t["g_grupos_o_color"].clip(lower=0)
    orig = criterio_m1(t, "g_grupos_o_color")
    assert orig[orig["pasa_compuerta"]]["unidad_id"].head(5).tolist() == top5_m1["unidad_id"].tolist(), "criterio_m1 no es fiel"
    sens = criterio_m1(t, "g_pos")
    top5_gpos = sens[sens["pasa_compuerta"]]["unidad_id"].head(5).tolist()

    filas = []
    for _, c in comp.iterrows():
        u = c["unidad_id"]
        x, r = f.loc[u], rb.loc[u]
        qu = x["codigo_qu"]
        frec = float(r["pct_top5_bootstrap"])
        gana = bool(x["supera_senuelos"])
        gana_e4 = bool(x["espec_comb_ic_bajo"] > 1)
        gana_2000 = bool(x["pct2000_CB-01"] == 1)
        gana_0 = bool(x["pct0_CB-01"] == 1)
        aguanta = bool(x["puesto_papel"] <= 5)
        clase = clase_de(float(x["q_bh"]), float(x["p_maxt"]), frec, gana, aguanta, None)
        filas.append({
            "puesto_final": int(c["puesto_final"]), "en_top5": bool(c["en_top5"]), "unidad_id": u, "codigo_qu": qu,
            "puesto_cb01": int(x["puesto"]), "q_bh": float(x["q_bh"]), "p_maxt": float(x["p_maxt"]),
            "p_comb": float(x["p_comb"]), "bits": float(x["bits"]),
            "S": float(c["S"]), "E": float(c["E"]), "K": float(c["K"]), "G": float(c["G"]), "P": float(c["P"]),
            "percentil_senuelos": float(x["pct_CB-01"]), "margen_senuelos": float(x["margen_CB-01"]),
            "p_senuelos": float(x["psen_CB-01"]), "espec_etapa4": float(x["espec_comb"]),
            "gana_senuelos": gana, "gana_senuelos_etapa4": gana_e4, "gana_senuelos_z2000": gana_2000,
            "gana_senuelos_max0": gana_0,
            "encontrados_N3-01": int(x["encontrados_N3-01"]), "encontrados_N0-02": int(x["encontrados_N0-02"]),
            "error_mediano_N3-01": float(x["error_mediano_N3-01"]),
            "z_N3-01": float(x["z__N3-01"]), "z_N0-02": float(x["z__N0-02"]), "z_N1-24": float(x["z__N1-24"]),
            "zB_N1-24": float(x["zB_N1-24"]), "zB_N1-23": float(x["zB_N1-23"]), "zB_N3-04": float(x["zB_N3-04"]),
            "frec_top5_bootstrap": frec, "frec_top10_bootstrap": float(r["pct_top10_bootstrap"]),
            "rango_boot_bajo": float(r["puesto_boot_p2_5"]), "rango_boot_alto": float(r["puesto_boot_p97_5"]),
            "puesto_boot_mediano": float(r["puesto_boot_mediano"]),
            "pct_top5_multiverso_B5000": float(r["pct_top5_multiverso"]),
            "pct_top5_multiverso_B1000": float(rb1.loc[u, "pct_top5_multiverso"]),
            "pct_top10_multiverso_B5000": float(r["pct_top10_multiverso"]),
            "puesto_min_multiverso": float(r["puesto_min_multiverso"]), "puesto_max_multiverso": float(r["puesto_max_multiverso"]),
            "puesto_papel": int(x["puesto_papel"]), "q_papel": float(x["q_papel"]), "aguanta_papel_1549": aguanta,
            "quitar_cuerda_saca_top10": int(r["quitar_cuerda_saca_del_top10"]), "cuerdas": int(r["cuerdas"]),
            "puesto_sin_N3-01": float(r["puesto_sin_N3-01"]), "puesto_sin_N0-02": float(r["puesto_sin_N0-02"]),
            "puesto_sin_N1-24": float(r["puesto_sin_N1-24"]),
            "veredicto_etapa5": r["veredicto"], "lfdr_efron": float(x["lfdr_efron"]), "LR_escala": x["LR_escala"],
            "museo": x["museo"], "procedencia": meta.loc[qu, "procedencia_mejor"] if qu in meta.index else x["procedencia"],
            "km_a_huanuco": float(x["km_a_huanuco_ciudad"]) if pd.notna(x["km_a_huanuco_ciudad"]) else float("nan"),
            "precision_lugar": x["precision"], "n_cuerdas": int(x["n_cuerdas"]), "frac_con_valor": float(x["frac_con_valor"]),
            "n_grupos": int(x["n_grupos"]) if pd.notna(x["n_grupos"]) else None, "alias": x["alias"],
            "sumas_fuertes_MK": bool(x["sumas_fuertes_MK"]), "td06": x["td06"] if pd.notna(x["td06"]) else "",
            "clase": clase, "en_top5_G_max0": u in top5_gpos,
        })
    rk = pd.DataFrame(filas)

    # 2. frase de la clase (una por candidato, solo con números)
    def fmt(v, d=2):
        return f"{v:.{d}f}".replace(".", ",").replace("-", "−").replace("-", "−")

    def frase(r):
        ev = [b for b in json.loads(f.loc[r.unidad_id, "evid__N3-01"] or "[]") if b.get("encontrado")]
        cuadran = sum(1 for b in ev if b.get("n_vacios", 0) == 0 and b["error"] <= 0.02)
        senal = f"pasa el filtro de señal del corpus (q = {fmt(r.q_bh, 3)}; p global = {fmt(r.p_maxt, 3)})"
        bloques = (f"repite {len(ev)} de los 6 bloques de la ficha ({cuadran} cuadran con los valores registrados)"
                   if ev else "no repite ningún bloque de la ficha")
        gana = round(r.percentil_senuelos * 51 - 1)
        return (f"A revisar: {senal} y {bloques}, pero le gana solo a {gana} de las 50 listas falsas (haría falta ganarle a "
                f"las 50) y entra al top 5 en el {round(100 * r.frec_top5_bootstrap)} % del bootstrap "
                f"(hace falta 50 % para «moderada» y 80 % para «fuerte»).")
    rk["razon_clase"] = rk.apply(frase, axis=1)
    rk.loc[~rk["en_top5"], "razon_clase"] = rk.loc[~rk["en_top5"], "razon_clase"].str.replace(
        "A revisar:", "Fuera del top 5 final (pasa la compuerta de señal); a revisar:", regex=False)

    # 3. partes rescatadas y gemelos
    corpus = datos.cargar_quipus("oficial")
    por_u = {q.unidad_id: q for q in corpus}
    ind = IndiceDuplicados.construir(corpus)
    gem, extra = [], []
    for _, r in rk.iterrows():
        q = por_u[r.unidad_id]
        cand = ind.buscar(q.valor, excluir_qu=q.codigo_qu, tope=5)
        for c in cand[:3]:
            gem.append({"unidad_id": r.unidad_id, "gemelo": c.unidad_id, "puntaje": round(c.puntaje, 4),
                        "compartidas": c.compartidas, "sentido": c.sentido,
                        "mirar_a_mano": c.puntaje >= UMBRAL_GEMELO[0] and c.compartidas >= UMBRAL_GEMELO[1]})
        lag, frac = repeticion_periodica(q.valor)
        ev = json.loads(f.loc[r.unidad_id, "evid__N3-01"]) if isinstance(f.loc[r.unidad_id, "evid__N3-01"], str) else []
        ev24 = json.loads(f.loc[r.unidad_id, "evid__N1-24"]) if isinstance(f.loc[r.unidad_id, "evid__N1-24"], str) else []
        b24 = {b["bloque"]: b for b in ev24}
        totales, bordes = [], []
        for b in ev:
            if not b.get("encontrado"):
                continue
            i = cuerda_de_total(q.valor[b["desde"]:b["hasta"] + 1])
            if i is not None:
                totales.append({"bloque": b["bloque"], "posicion": int(q.posicion[b["desde"] + i])})
            g = b24.get(b["bloque"], {})
            bordes.append({"bloque": b["bloque"], "inicio_grupo": bool(g.get("borde_inicio_grupo", False)),
                           "fin_grupo": bool(g.get("borde_fin_grupo", False)),
                           "inicio_color": bool(g.get("borde_inicio_color", False)),
                           "fin_color": bool(g.get("borde_fin_color", False))})
        extra.append({"unidad_id": r.unidad_id, "rep_lag": lag, "rep_frac": round(frac, 3),
                      "cuerdas_de_total": json.dumps(totales, ensure_ascii=False),
                      "bordes_bloques": json.dumps(bordes, ensure_ascii=False)})
    gem = pd.DataFrame(gem)
    rk = rk.merge(pd.DataFrame(extra), on="unidad_id")
    raros = valores_raros_compartidos(corpus, rk[rk["en_top5"]]["unidad_id"].tolist())

    # 4. lista histórica (formato largo): datos automáticos + casilla para la persona de humanidades
    lh = []
    for _, r in rk[rk["en_top5"]].iterrows():
        m = meta.loc[r.codigo_qu] if r.codigo_qu in meta.index else pd.Series(dtype=object)
        g = gem[gem["unidad_id"] == r.unidad_id]
        edad = (f"{m.get('okr_edad_min')}–{m.get('okr_edad_max')} (OKR)"
                if pd.notna(m.get("okr_edad_min", np.nan)) else "sin fecha en el OKR ni radiocarbono medido")
        mo = museos_obj[museos_obj["codigo_qu_corpus"] == r.codigo_qu]
        if len(mo):
            edad += f"; ficha del museo en línea ({mo.iloc[0]['fuente']}): «{str(mo.iloc[0]['fecha'])[:120]}»"
        mo = museos_obj[museos_obj["codigo_qu_corpus"] == r.codigo_qu]
        if len(mo):
            edad += f"; ficha del museo en línea ({mo.iloc[0]['fuente']}): «{str(mo.iloc[0]['fecha'])[:120]}»"
        km = f"{fmt(r.km_a_huanuco, 0)} km de la ciudad de Huánuco" if not math.isnan(r.km_a_huanuco) else "distancia sin dato"
        dato = {
            "estilo": f"sin dato automático; región OKR: {m.get('okr_region') if pd.notna(m.get('okr_region', np.nan)) else 'sin dato'}",
            "procedencia": f"{r.procedencia if pd.notna(r.procedencia) else 'sin dato'} ({r.precision_lugar}; {km})",
            "fecha": edad,
            "escala": "a juzgar: comparar los totales de los bloques encontrados con un grupo de unos 4000 hogares",
            "decimal": "a juzgar con los valores de los bloques del dibujo (¿totales redondos en centenas o múltiplos de 500?)",
            "bordes_color": (f"z de N1-23 = {fmt(r['zB_N1-23'])} y de N3-04 = {fmt(r['zB_N3-04'])} (sin dato = idea no evaluable)"
                             .replace("nan", "sin dato")),
            "grupos": f"z de N1-24 = {fmt(r['zB_N1-24'])}; {r.n_grupos} grupos en {r.n_cuerdas} cuerdas".replace("nan", "sin dato"),
            "completitud": f"{round(100 * r.frac_con_valor)} % de las cuerdas con valor",
            "no_duplicado": ("TD-06: " + (r.td06 or "sin marca") + "; gemelo más parecido (O5): "
                             + (f"{g.iloc[0]['gemelo']} (puntaje {fmt(g.iloc[0]['puntaje'], 3)}, {g.iloc[0]['compartidas']} huellas)"
                                if len(g) else "ninguno con huellas comunes")),
            "revisable": f"{r.museo}; número de museo {m.get('okr_numero_museo', 'sin dato')}",
        }
        for k in PUNTOS:
            lh.append({"puesto_final": r.puesto_final, "unidad_id": r.unidad_id, "punto": k, "nombre": NOMBRE_PUNTO[k],
                       "dato_automatico": dato[k],
                       "lleno_automaticamente": k in ("procedencia", "revisable", "completitud"),
                       "puntaje_0a2": None, "razon": "", "quien_califica": "persona de humanidades del equipo"})
    lh = pd.DataFrame(lh)
    # si la persona de humanidades ya calificó (puntaje_0a2 o razon llenos), se conservan sus casillas: nunca se pisan
    ruta_lh = DEST / "lista_historica.csv"
    if ruta_lh.exists():
        viejo = pd.read_csv(ruta_lh, dtype={"razon": str})
        lleno = viejo["puntaje_0a2"].notna() | viejo["razon"].fillna("").str.strip().ne("")
        if lleno.any():
            v = viejo.set_index(["unidad_id", "punto"])[["puntaje_0a2", "razon"]]
            lh = lh.drop(columns=["puntaje_0a2", "razon"]).join(v, on=["unidad_id", "punto"])
    puntos_de = {u: {k: (int(x) if pd.notna(x) else None) for k, x in zip(g["punto"], g["puntaje_0a2"])}
                 for u, g in lh.groupby("unidad_id")}
    # con la lista histórica completa (los 10 puntos), la clase se vuelve a calcular con su total
    for i, r in rk.iterrows():
        pts = puntos_de.get(r.unidad_id, {})
        total = sum(pts.values()) if len(pts) == len(PUNTOS) and all(v is not None for v in pts.values()) else None
        rk.at[i, "lista_historica_total"] = total
        rk.at[i, "clase"] = clase_de(r.q_bh, r.p_maxt, r.frec_top5_bootstrap, r.gana_senuelos, r.aguanta_papel_1549, total)

    # 5. tabla `candidatos` del contrato de la demo (§3.4); en el modo solo CB-01 no se escribe (no hay demo/)
    cand = []
    for _, r in (rk.iterrows() if paquete is not None else iter(())):
        q = por_u[r.unidad_id]
        cu = pd.DataFrame({"orden": np.arange(len(q.valor)), "posicion": q.posicion,
                           "valor": pd.array([None if np.isnan(v) else int(v) for v in q.valor], dtype="Int64")})
        ev = json.loads(f.loc[r.unidad_id, "evid__N3-01"]) if isinstance(f.loc[r.unidad_id, "evid__N3-01"], str) else []
        rev = paquete._revisar_automatico(ev, cu)
        for t_ in json.loads(r.cuerdas_de_total):
            rev.append({"tipo": "cuerda_de_total", "posicion": t_["posicion"], "bloque": t_["bloque"],
                        "por_que": "su valor es la suma de las demás del bloque: puede ser un total y no un bloque (N0-20)"})
        nota = (f"{'Top 5 final' if r.en_top5 else 'Fuera del top 5 final'} (puesto {r.puesto_final} por el criterio de la M1; "
                f"puesto {r.puesto_cb01} en CB-01). Contexto: {r.procedencia if pd.notna(r.procedencia) else 'procedencia sin dato'}; "
                f"{r.museo}. {r.razon_clase}")
        cand.append({"id_experimento": ID_EXP, "unidad_id": r.unidad_id, "puesto": np.int32(r.puesto_final),
                     "clase": r.clase, "lista_historica_json": json.dumps(puntos_de.get(r.unidad_id, {k: None for k in PUNTOS})),
                     "revisar_json": json.dumps(rev, ensure_ascii=False), "nota": nota})
    if paquete is not None:
        cand = pd.DataFrame(cand)
        cand["clase"] = cand["clase"].astype("category")
        dcand = SAL / "candidatos" / ID_EXP
        dcand.mkdir(parents=True, exist_ok=True)
        cand.to_parquet(dcand / "parte-0.parquet", index=False)

    # 6. métricas de robustez para la demo (contrato §3.4 y §3.6), en una tabla aparte
    ahora = datetime.now(timezone.utc)
    met = []

    def fila(metrica, sub, valor, bajo=np.nan, alto=np.nan, n=0, umbral=np.nan):
        met.append({"id_experimento": ID_EXP, "idea_id": "CB-01", "metrica": metrica, "subconjunto": sub, "valor": float(valor),
                    "ic_bajo": float(bajo), "ic_alto": float(alto), "n": np.int32(n), "umbral": float(umbral),
                    "aprobado": None if math.isnan(umbral) else bool(valor >= umbral), "compuerta": "ninguna", "fecha_utc": ahora})
    # bootstrap_fichas.csv solo trae las fichas que entraron alguna vez al top 5: los candidatos de la etapa 5 que no
    # entraron nunca (0 %) salen de tabla_candidatos.csv
    faltan = rob[~rob["unidad_id"].isin(boot.index)].set_index("unidad_id")
    boot = pd.concat([boot, pd.DataFrame({"pct_top5": faltan["pct_top5_bootstrap"], "pct_top10": faltan["pct_top10_bootstrap"],
                                          "puesto_p2_5": faltan["puesto_boot_p2_5"], "puesto_mediano": faltan["puesto_boot_mediano"],
                                          "puesto_p97_5": faltan["puesto_boot_p97_5"]})])
    for u, b in boot.iterrows():
        lo, hi = wilson(b["pct_top5"] * n_rep_boot, n_rep_boot)
        fila("frec_top5", f"unidad={u}", b["pct_top5"], lo, hi, n_rep_boot, 0.80)
        fila("rango", f"unidad={u}", b["puesto_mediano"], b["puesto_p2_5"], b["puesto_p97_5"], n_rep_boot)
    for _, c in curva.iterrows():
        fila("curva_especificacion", f"unidad={c['unidad_id']}", c["pct_top5"], n=int(c["n_configs"]), umbral=0.70)
    for u, x in f.iterrows():
        fila("aguanta_papel_1549", f"unidad={u}", 1.0 if x["puesto_papel"] <= 5 else 0.0, n=1)
    # dif_5_6: la de las identidades del 5.º y el 6.º de la etapa 4 (las que muestra la demo). La versión «puestos 5 y 6 de
    # cada réplica» es ≥ 0 por construcción (el 5.º de una réplica nunca puntúa menos que su 6.º): no sirve para «toca cero»
    d56 = res5["diferencia_5_6"]["etapa4"]
    fila("dif_5_6", "puestos=5,6", d56["media"], d56["ic95"][0], d56["ic95"][1], n_rep_boot)
    tc = aud4["plan_b_TC04"]
    fila("TC-04", "top5", tc["suma_real"], n=2000)
    met = pd.DataFrame(met)
    met["metrica"] = met["metrica"].astype("category")
    met["compuerta"] = met["compuerta"].astype("category")
    met.to_parquet(SAL / "agregado" / "metricas-E6-CB-01-oficial-completa.parquet", index=False)

    # 7. salidas
    rk.to_csv(DEST / "ranking_final.csv", index=False, encoding="utf-8")
    lh.to_csv(DEST / "lista_historica.csv", index=False, encoding="utf-8")
    gem.to_csv(DEST / "gemelos_candidatos.csv", index=False, encoding="utf-8")
    raros.to_csv(DEST / "valores_raros_compartidos.csv", index=False, encoding="utf-8")
    resumen = {
        "top5_final": rk[rk["en_top5"]]["unidad_id"].tolist(),
        "top5_cb01_etapa4": f[f["ocupa_puesto"]].nsmallest(5, "puesto").index.tolist(),
        "grupo_robusto_multiverso_B5000_ge50": rob[(rob["grupo"] == "top10") & (rob["pct_top5_multiverso"] >= 0.5)]["unidad_id"].tolist(),
        "clases": rk.groupby("en_top5")["clase"].value_counts().to_dict().__repr__(),
        "n_fuerte": int((rk["clase"] == "fuerte").sum()), "n_moderada": int((rk["clase"] == "moderada").sum()),
        "ganan_senuelos_alguna_medida": int(rk[["gana_senuelos", "gana_senuelos_etapa4", "gana_senuelos_z2000",
                                                "gana_senuelos_max0"]].any(axis=1).sum()),
        "sens_G_max0_top5": top5_gpos,
        "sens_G_max0_se_repiten": len(set(top5_gpos) & set(rk[rk["en_top5"]]["unidad_id"])),
        "TC04": tc, "dif_5_6_bootstrap": d56, "dif_5_6_por_puesto_de_replica": res5["diferencia_5_6"]["puestos_5_y_6_de_cada_replica"],
        "gemelos_a_mirar": gem[gem["mirar_a_mano"]].to_dict("records"),
        "pares_con_valores_raros": raros[raros["n_raros_comunes"] > 0][["a", "b", "n_raros_comunes"]].to_dict("records"),
    }
    (DEST / "resumen.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(resumen, ensure_ascii=False, indent=1, default=str))
    print(rk[["puesto_final", "unidad_id", "puesto_cb01", "q_bh", "p_maxt", "percentil_senuelos", "frec_top5_bootstrap",
              "pct_top5_multiverso_B5000", "aguanta_papel_1549", "encontrados_N3-01", "clase", "rep_lag", "rep_frac",
              "cuerdas_de_total"]].to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
