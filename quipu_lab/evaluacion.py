"""Evaluación de nivel A: de las tablas `puntajes` y `nulos` de una corrida de calibración a las métricas y la compuerta.

Una **corrida de calibración** (`tipo: plantados`) puntúa cuatro clases de unidad (`quipu_lab/ejecutar.py`):

* `plantado`: un Huánuco plantado en un anfitrión barajado (el control positivo);
* `senuelo`: un plantado hecho con una plantilla señuelo (números falsos de igual redondez), que el detector, con la
  plantilla real, no debería encontrar;
* `fondo`: los quipus elegibles barajados una vez, contra los que se ordena cada plantado;
* `barajado`: quipus de control (`B-0-k`) para medir las falsas alarmas y la calibración del valor p.

**Cómo se ordena (diseño §2bis.2).** Cada unidad tiene su puntaje z: (T − media nula) / desviación nula, con su propio
nulo. El **puesto** de un plantado es 1 + el número de quipus del fondo (sin su propio anfitrión) con z mayor. Si la
desviación nula es 0, el quipu «no es evaluable»: sale del ranking y un plantado no evaluable cuenta como no hallado.
Esta función es pura sobre las tablas, así que se prueba con tablas hechas a mano (`tests/test_evaluacion.py`).

**Por qué el fondo es de quipus barajados y no los reales:** la calibración no mira el ranking del corpus real
(REGLAS §6, «sin trampas»). El precio es que los quipus reales tienen más sumas redondas que sus barajados, así que el
R@5 medido aquí es un techo; la etapa 4 lo vuelve a medir en el corpus real.

**Con 5 plantados (P@5 y AP)** no se puntúa nada más: cada plantado se puntúa solo contra el fondo, y el ensayo de 5 se
arma después juntando de 5 en 5 los plantados de una misma combinación (el fondo, sin los 5 anfitriones, más esos 5).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from . import metricas

ALFAS = (0.01, 0.05, 0.10)
NO_HALLADO = 10 ** 6
NIVEL_PRINCIPAL = 0.2          # ruido moderado (§2bis.1)
TIPO_PRINCIPAL = "homologo"
UMBRAL_R5 = 0.80
UMBRAL_KS = 0.06
UMBRAL_AUC = 0.65
MIN_CONTROLES_COMPUERTA = 500   # con menos barajados de control, la FPR y el KS se reportan sin veredicto
BOOTSTRAP = 2000


def principal(nulos: pd.DataFrame) -> str:
    return "mejor" if (nulos["direccion"] == "mejor").any() else "directa"


def intervalo_fpr(alfa: float, n: int, confianza: float = 0.99) -> tuple[float, float]:
    """Intervalo binomial exacto (por cuantiles) en que debe caer la FPR de n quipus sin nada plantado si el valor p está
    bien calibrado (diseño §2bis, «Tasa de falsas alarmas»)."""
    a = (1 - confianza) / 2
    return float(stats.binom.ppf(a, n, alfa) / n), float(stats.binom.ppf(1 - a, n, alfa) / n)


def _fila(idea, metrica, sub, valor, ic=(None, None), n=0, umbral=None, aprobado=None, compuerta="ninguna") -> dict:
    return {"idea_id": idea, "metrica": metrica, "subconjunto": sub, "valor": None if valor is None else float(valor),
            "ic_bajo": ic[0], "ic_alto": ic[1], "n": int(n), "umbral": umbral, "aprobado": aprobado, "compuerta": compuerta}


# ---------------------------------------------------------------------------------------------------------
# Puestos
# ---------------------------------------------------------------------------------------------------------

def z_de(nulos: pd.DataFrame, clase: str, plantilla: str | None = None) -> pd.Series:
    """z de la dirección principal de cada unidad de la clase (índice = unidad_id). NaN si no es evaluable."""
    d = nulos[(nulos["clase_unidad"] == clase) & (nulos["direccion"] == principal(nulos))]
    if plantilla is not None:
        d = d[d["plantilla"] == plantilla]
    return d.set_index("unidad_id")["z"].astype(float)


def puestos_plantados(nulos: pd.DataFrame, ensayos: pd.DataFrame, clase: str = "plantado") -> pd.DataFrame:
    """Un renglón por plantado (de la clase pedida) con su `puesto`, su z y su p, puntuado con su plantilla de origen
    (o con cada plantilla real si es de la clase `senuelo`). `ensayos` trae `unidad_id`, `anfitrion` y `plantilla`
    (la de origen). El fondo se toma de `nulos` (clase `fondo`, unidades `F-<anfitrión>`)."""
    prin = principal(nulos)
    base = nulos[(nulos["clase_unidad"] == clase) & (nulos["direccion"] == prin)]
    filas = []
    fondos: dict[str, pd.Series] = {}
    for plantilla, g in base.groupby("plantilla"):
        fondo = z_de(nulos, "fondo", plantilla)
        fondos[plantilla] = fondo
        zf = np.sort(fondo.dropna().to_numpy())
        info = ensayos.set_index("unidad_id")
        for r in g.itertuples(index=False):
            if r.unidad_id not in info.index:
                continue
            e = info.loc[r.unidad_id]
            origen = e["plantilla"]
            if clase == "plantado" and plantilla != origen:
                continue   # el plantado puntuado con un señuelo no entra al ranking
            z = r.z
            if z is None or np.isnan(z):
                puesto = NO_HALLADO
            else:
                mayores = len(zf) - np.searchsorted(zf, z, side="right")
                host = fondo.get(f"F-{e['anfitrion']}", np.nan)
                if not np.isnan(host) and host > z:
                    mayores -= 1       # el anfitrión ya no está: lo reemplaza el plantado
                puesto = 1 + int(mayores)
            filas.append({"id_ensayo": int(e["id_ensayo"]), "unidad_id": r.unidad_id, "plantilla_puntaje": plantilla,
                          "plantilla": origen, "tipo": e["tipo"], "nivel_ruido": float(e["nivel_ruido"]),
                          "escala": float(e["escala"]), "variante": e.get("variante", ""), "anfitrion": e["anfitrion"],
                          "z": None if z is None else float(z), "p_valor": float(r.p_valor), "puesto": int(puesto),
                          "numero": int(e.get("numero", 0))})
    return pd.DataFrame(filas)


def _nombre_sub(tipo, nivel, plantilla, escala=1.0) -> str:
    t = f"{tipo}@{escala:g}" if tipo in ("escalado", "copia_escalada") else tipo
    return f"{t}|{nivel:g}|{plantilla}"


def grupos_de_cinco(df: pd.DataFrame, nulos: pd.DataFrame) -> tuple[float, float, int]:
    """P@5 y AP de los ensayos de 5 plantados armados con los plantados de `df` (ya de una sola combinación), de 5 en 5
    en el orden de `numero`. Devuelve (P@5, AP, número de ensayos de 5)."""
    prin = principal(nulos)
    plantilla = df["plantilla_puntaje"].iloc[0]
    fondo = z_de(nulos, "fondo", plantilla).dropna()
    d = df.sort_values("numero").reset_index(drop=True)
    p5, ap = [], []
    for i in range(0, len(d) - 4, 5):
        g = d.iloc[i:i + 5]
        zs = g["z"].astype(float).to_numpy()
        hosts = {f"F-{a}" for a in g["anfitrion"]}
        zf = np.sort(fondo[~fondo.index.isin(hosts)].to_numpy())
        rangos = []
        for k, z in enumerate(zs):
            if np.isnan(z):
                rangos.append(NO_HALLADO)
                continue
            r = 1 + (len(zf) - np.searchsorted(zf, z, side="right")) + int(np.sum(np.delete(zs, k)[~np.isnan(np.delete(zs, k))] > z))
            rangos.append(r)
        r = np.sort(rangos)
        p5.append(float(np.mean(np.array(rangos) <= 5)))
        ap.append(float(np.mean([(j + 1) / r[j] for j in range(5)])))
    return (float(np.mean(p5)) if p5 else float("nan"), float(np.mean(ap)) if ap else float("nan"), len(p5))


def bloques_acertados(evidencia_json: str, verdad_json: str) -> tuple[int, int]:
    """(bloques de la verdad que el detector cubrió, bloques de la verdad). Un bloque está cubierto si algún bloque de la
    evidencia (encontrado) se superpone con al menos la mitad de sus cuerdas."""
    ev = [e for e in json.loads(evidencia_json or "[]") if e.get("encontrado", True)]
    ver = json.loads(verdad_json or "[]")
    ok = 0
    for t in ver:
        largo = t["hasta"] - t["desde"] + 1
        for e in ev:
            sup = min(e["hasta"], t["hasta"]) - max(e["desde"], t["desde"]) + 1
            if sup >= 0.5 * largo:
                ok += 1
                break
    return ok, len(ver)


# ---------------------------------------------------------------------------------------------------------
# Todas las métricas de una corrida
# ---------------------------------------------------------------------------------------------------------

def calcular(idea: str, puntajes: pd.DataFrame, nulos: pd.DataFrame, ensayos: pd.DataFrame, compuerta: str = "ninguna",
             base: pd.DataFrame | None = None, longitudes_controles: dict | None = None,
             alfa_fpr: tuple = ALFAS) -> tuple[list[dict], pd.DataFrame]:
    """Calcula las métricas del nivel A. Devuelve (filas de la tabla `metricas`, tabla `plantados` con los resultados).

    `base` es la tabla de puestos de la línea base N0-21 (de `puestos_plantados`) sobre los mismos ensayos.
    Las filas con `aprobado` no nulo son las que cuentan para la compuerta del tipo de idea (§2bis.4)."""
    filas: list[dict] = []
    pl = puestos_plantados(nulos, ensayos, "plantado")
    prin = principal(nulos)
    plantillas = sorted(nulos["plantilla"].unique())
    reales = sorted(set(pl["plantilla"])) if len(pl) else []
    gate = compuerta in ("principal", "auxiliar", "nulo")

    # --- recuperación por combinación ------------------------------------------------------------------------
    if len(pl):
        for (tipo, nivel, plantilla, escala), g in pl.groupby(["tipo", "nivel_ruido", "plantilla", "escala"]):
            sub = _nombre_sub(tipo, nivel, plantilla, escala)
            puestos = g["puesto"].to_numpy()
            r5 = metricas.recall_en_top(puestos, 5)
            filas.append(_fila(idea, "R@5", sub, r5.valor, (r5.ic_bajo, r5.ic_alto), r5.n))
            filas.append(_fila(idea, "MRR", sub, metricas.mrr(puestos), n=len(puestos)))
            if len(g) >= 5:
                p5, ap, n5 = grupos_de_cinco(g, nulos)
                filas.append(_fila(idea, "P@5", sub, p5, n=n5))
                filas.append(_fila(idea, "AP", sub, ap, n=n5))
        # curva de recuperación: caída de R@5 entre ℓ = 0 y ℓ = 20 % (meta: no más de 0,25)
        for (tipo, plantilla), g in pl[pl["escala"] == 1.0].groupby(["tipo", "plantilla"]):
            r0 = (g[g["nivel_ruido"] == 0.0]["puesto"] <= 5).mean() if (g["nivel_ruido"] == 0.0).any() else np.nan
            r2 = (g[g["nivel_ruido"] == NIVEL_PRINCIPAL]["puesto"] <= 5).mean() if (g["nivel_ruido"] == NIVEL_PRINCIPAL).any() else np.nan
            if not np.isnan(r0) and not np.isnan(r2):
                filas.append(_fila(idea, "curva_recuperacion", f"{tipo}|{plantilla}", r0 - r2, n=len(g), umbral=0.25))
        # bloques que el detector cubrió
        ev = puntajes[(puntajes["clase_unidad"] == "plantado") & (puntajes["direccion"] == prin)]
        ev = ev.merge(ensayos[["unidad_id", "plantilla", "bloques_verdad_json", "tipo", "nivel_ruido"]].rename(
            columns={"plantilla": "origen"}), on="unidad_id")
        ev = ev[ev["plantilla"] == ev["origen"]]
        for (tipo, nivel, plantilla), g in ev.groupby(["tipo", "nivel_ruido", "origen"]):
            cuenta = [bloques_acertados(a, b) for a, b in zip(g["evidencia_json"], g["bloques_verdad_json"])]
            tot = sum(c[1] for c in cuenta)
            if tot:
                filas.append(_fila(idea, "bloques_acertados", _nombre_sub(tipo, nivel, plantilla),
                                   sum(c[0] for c in cuenta) / tot, n=len(g)))

    # --- falsas alarmas y calibración, con los barajados de control ---------------------------------------------------
    todos_ctrl = nulos[(nulos["clase_unidad"] == "barajado") & (nulos["direccion"] == prin)]
    ctrl = todos_ctrl[(todos_ctrl["b_hechas"] > 0) & todos_ctrl["z"].notna()]   # solo los evaluables (§2bis.2)
    for plantilla, g in ctrl.groupby("plantilla"):
        # El p aleatorizado (empates repartidos al azar) es el que debe salir uniforme; el p conservador del ranking (b + 1)/(B + 1)
        # con empates sale más grande que uniforme, y se reporta aparte: FPR por debajo del intervalo, nunca por encima.
        usa_alea = "p_aleatorio" in g.columns and g["p_aleatorio"].notna().all()
        p = g["p_aleatorio" if usa_alea else "p_valor"].to_numpy(dtype=float)
        n = len(p)
        # Con menos de 500 controles el límite D ≤ 0,06 del KS y el intervalo de la FPR no se pueden exigir (con un p perfecto, D
        # > 0,06 pasa el 45 % de las veces con 200 controles): en la mínima y la mediana se reportan sin veredicto.
        gate_p = gate and n >= MIN_CONTROLES_COMPUERTA
        for alfa in alfa_fpr:
            m = metricas.fpr_en_alfa(p, alfa)
            lo, hi = intervalo_fpr(alfa, n)
            dentro = bool(lo <= m.valor <= hi)
            filas.append(_fila(idea, f"FPR@{alfa:.2f}", plantilla, m.valor, (lo, hi), n, umbral=alfa,
                               aprobado=dentro if gate_p else None, compuerta=compuerta))
            if usa_alea:
                mc = metricas.fpr_en_alfa(g["p_valor"].to_numpy(dtype=float), alfa)
                filas.append(_fila(idea, f"FPR_conservador@{alfa:.2f}", plantilla, mc.valor, (lo, hi), n, umbral=alfa,
                                   aprobado=bool(mc.valor <= hi) if gate_p else None, compuerta=compuerta))
        d = metricas.ks_uniforme(p)
        filas.append(_fila(idea, "KS_D", plantilla, d, n=n, umbral=UMBRAL_KS,
                           aprobado=bool(d <= UMBRAL_KS) if gate_p else None, compuerta=compuerta))
        z = g["z"].astype(float)
        tp = todos_ctrl[todos_ctrl["plantilla"] == plantilla]
        filas.append(_fila(idea, "frac_evaluables", plantilla, float(tp["z"].notna().mean()), n=len(tp)))
        if longitudes_controles:
            largo = g["unidad_id"].map(longitudes_controles).astype(float)
            ok = z.notna() & largo.notna()
            if ok.sum() > 10:
                rho = float(stats.spearmanr(z[ok], largo[ok]).statistic)
                filas.append(_fila(idea, "spearman_z_largo", plantilla, rho, n=int(ok.sum()), umbral=0.15))

    # --- AUC: plantados contra barajados de control ---------------------------------------------------------------
    if len(pl) and len(ctrl):
        for (tipo, nivel, plantilla, escala), g in pl.groupby(["tipo", "nivel_ruido", "plantilla", "escala"]):
            zc = ctrl[ctrl["plantilla"] == plantilla]["z"].dropna().to_numpy(dtype=float)
            zp = g["z"].dropna().to_numpy(dtype=float)
            if len(zc) and len(zp):
                sub = _nombre_sub(tipo, nivel, plantilla, escala)
                es_p = tipo == TIPO_PRINCIPAL and abs(nivel - NIVEL_PRINCIPAL) < 1e-9
                a = metricas.auc(zp, zc)
                filas.append(_fila(idea, "AUC", sub, a, n=len(zp), umbral=UMBRAL_AUC if es_p else None,
                                   aprobado=None))

    # --- compuerta del principal / auxiliar: el mejor plantilla en homólogo con ruido del 20 % -------------------------
    sub_p = {}
    for plantilla in reales:
        g = pl[(pl["tipo"] == TIPO_PRINCIPAL) & (pl["plantilla"] == plantilla) & (np.abs(pl["nivel_ruido"] - NIVEL_PRINCIPAL) < 1e-9)]
        if len(g):
            sub_p[plantilla] = g
    if sub_p:
        mejor = max(sub_p, key=lambda k: (sub_p[k]["puesto"] <= 5).mean())
        g = sub_p[mejor]
        r5 = metricas.recall_en_top(g["puesto"].to_numpy(), 5)
        if compuerta == "principal":
            filas.append(_fila(idea, "R@5", f"compuerta|{TIPO_PRINCIPAL}|{NIVEL_PRINCIPAL:g}|mejor plantilla ({mejor})", r5.valor,
                               (r5.ic_bajo, r5.ic_alto), r5.n, UMBRAL_R5, bool(r5.valor >= UMBRAL_R5), compuerta))
        if compuerta in ("auxiliar", "principal"):
            zc = ctrl[ctrl["plantilla"] == mejor]["z"].dropna().to_numpy(dtype=float)
            a = metricas.auc(g["z"].dropna().to_numpy(dtype=float), zc) if len(zc) else float("nan")
            filas.append(_fila(idea, "AUC", f"compuerta|{TIPO_PRINCIPAL}|{NIVEL_PRINCIPAL:g}|mejor plantilla ({mejor})", a,
                               n=len(g), umbral=UMBRAL_AUC, aprobado=bool(a >= UMBRAL_AUC) if compuerta == "auxiliar" else None,
                               compuerta=compuerta))
        # ΔR@5 frente a la línea base, pareado por ensayo
        if base is not None and len(base):
            b = base[(base["tipo"] == TIPO_PRINCIPAL) & (base["plantilla"] == mejor)
                     & (np.abs(base["nivel_ruido"] - NIVEL_PRINCIPAL) < 1e-9)]
            m = g.merge(b[["id_ensayo", "puesto"]], on="id_ensayo", suffixes=("", "_base"))
            if len(m):
                dif = (m["puesto"] <= 5).astype(float).to_numpy() - (m["puesto_base"] <= 5).astype(float).to_numpy()
                lo, hi = metricas.bootstrap_ic(dif, np.mean, BOOTSTRAP, 1)
                filas.append(_fila(idea, "delta_R@5_base", f"compuerta|{TIPO_PRINCIPAL}|{NIVEL_PRINCIPAL:g}|mejor plantilla ({mejor})",
                                   float(dif.mean()), (lo, hi), len(m), 0.0, bool(lo > 0) if compuerta == "principal" else None,
                                   compuerta))
                filas.append(_fila(idea, "R@5_base", f"{TIPO_PRINCIPAL}|{NIVEL_PRINCIPAL:g}|{mejor}",
                                   float((m["puesto_base"] <= 5).mean()), n=len(m)))

    # --- especificidad con señuelos ---------------------------------------------------------------------------------
    sen_rows = nulos[(nulos["direccion"] == prin) & nulos["plantilla"].str.startswith("senuelo_") & (nulos["clase_unidad"] == "plantado")]
    if len(sen_rows):
        zmax = sen_rows.groupby("unidad_id")["z"].max()
        reales_z = nulos[(nulos["direccion"] == prin) & (nulos["clase_unidad"] == "plantado") & ~nulos["plantilla"].str.startswith("senuelo_")]
        reales_z = reales_z.set_index("unidad_id")["z"]
        comun = zmax.index.intersection(reales_z.index)
        zr, zs = reales_z.loc[comun].astype(float), zmax.loc[comun].astype(float)
        # Solo cuentan los plantados donde el real y algún señuelo tienen z (un señuelo sin variación en su nulo no informa;
        # darle -∞ le regalaba la victoria al real). Se reporta cuántos quedaron fuera.
        ok = zr.notna() & zs.notna()
        filas.append(_fila(idea, "especificidad_excluidos", "plantados sin z real o sin z de señuelo", int((~ok).sum()), n=len(ok)))
        if ok.sum():
            gana = (zr[ok] > zs[ok])
            k, n = int(gana.sum()), int(ok.sum())
            lo, hi = metricas.intervalo_binomial(k, n)
            filas.append(_fila(idea, "especificidad", f"{TIPO_PRINCIPAL}|{NIVEL_PRINCIPAL:g}|mejor z real > máx z de los señuelos",
                               k / n, (lo, hi), n, 0.5, None, compuerta))
            pos = (zs[ok] > 0) & np.isfinite(zs[ok]) & np.isfinite(zr[ok])
            if pos.sum():
                razon = (zr[ok][pos] / zs[ok][pos]).to_numpy()
                l2, h2 = metricas.bootstrap_ic(razon, np.median, BOOTSTRAP, 1)
                filas.append(_fila(idea, "especificidad_razon", "mediana de z real / máx z de los señuelos",
                                   float(np.median(razon)), (l2, h2), int(pos.sum()), 1.0, None, compuerta))
    sen = puestos_plantados(nulos, ensayos, "senuelo")
    if len(sen):
        for plantilla, g in sen.groupby("plantilla_puntaje"):
            r5 = metricas.recall_en_top(g["puesto"].to_numpy(), 5)
            filas.append(_fila(idea, "R@5_senuelo", f"plantados de señuelo, puntuados con {plantilla}", r5.valor,
                               (r5.ic_bajo, r5.ic_alto), r5.n, 0.10, None, compuerta))

    return filas, pl


def veredicto(filas: list[dict]) -> tuple[str, str]:
    """('aprobada' o 'no aprobada', razón en una frase) a partir de las filas con compuerta."""
    con = [f for f in filas if f.get("aprobado") is not None]
    if not con:
        return "calibrada", "sin compuerta"
    malas = [f for f in con if not f["aprobado"]]
    if not malas:
        return "aprobada", f"cumple las {len(con)} condiciones de su compuerta"
    f = malas[0]
    ic = ""
    if f.get("ic_bajo") is not None and f.get("ic_alto") is not None:
        ic = f" (IC {f['ic_bajo']:.3f}–{f['ic_alto']:.3f})"
    return "no aprobada", f"falla {f['metrica']} [{f['subconjunto']}] = {f['valor']:.3f}{ic}, umbral {f['umbral']}"


def veredicto_senuelos(filas: list[dict]) -> tuple[str, str]:
    """Veredicto de N1-38 (señuelos numéricos) con las filas de la corrida del detector de referencia:
    aprobada si el z real supera al máximo de los señuelos en más de la mitad de los plantados (límite inferior del
    intervalo > 0,5) **y** los plantados hechos con señuelos casi nunca entran al top 5 (R@5 ≤ 0,10)."""
    esp = [f for f in filas if f["metrica"] == "especificidad"]
    sen = [f for f in filas if f["metrica"] == "R@5_senuelo"]
    if not esp or not sen:
        return "calibrada", "faltan las filas de especificidad"
    ok_esp = all(f["ic_bajo"] > 0.5 for f in esp)
    ok_sen = all(f["valor"] <= 0.10 for f in sen)
    if ok_esp and ok_sen:
        return "aprobada", (f"el z real supera al mejor señuelo en {esp[0]['valor']:.2f} de los plantados (IC desde {esp[0]['ic_bajo']:.2f}) "
                            f"y los plantados de señuelo dan R@5 ≤ {max(f['valor'] for f in sen):.2f}")
    return "no aprobada", (f"especificidad {esp[0]['valor']:.2f} (IC desde {esp[0]['ic_bajo']:.2f}); "
                           f"R@5 de plantados señuelo hasta {max(f['valor'] for f in sen):.2f}")
