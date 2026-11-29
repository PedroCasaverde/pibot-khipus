"""Etapa 3C: búsqueda, selección y validación de combinaciones de ideas, con los puntajes ya guardados.

No vuelve a correr ningún detector: lee los z y los p de `salidas/nulos/<exp>/` de las calibraciones de la etapa 3
(todas sobre los **mismos** ensayos fijos de la O1, `salidas/ensayos/ensayos-592f8c7e7a`), los junta por
`unidad_id` y `plantilla`, y prueba combinaciones con `quipu_lab/combinar.py`.

**Sin fugas (auditoría de la 3C):**

1. **Partición fija antes de probar nada** (`particion`): los plantados se separan por **anfitrión** (el quipu real
   barajado donde se esconde el Huánuco), 70 % entrenamiento y 30 % validación, con una semilla propia de la 3C
   (`SEMILLA_PARTICION`, distinta de la de los ensayos). Ningún anfitrión está en los dos grupos. Los controles
   barajados (`B-0-k`) se parten igual, 50/50: la mitad A es el **fondo de entrenamiento**; la mitad B se usa solo en
   validación (FPR y KS).
2. **Entrenamiento** (`buscar`): plantados de entrenamiento contra la mitad A de los controles. El fondo oficial de la
   calibración (los 448 elegibles barajados, unidades `F-*`) **no se mira** al buscar.
3. **Validación** (`validar`): solo las combinaciones elegidas en el entrenamiento (lista cerrada, escrita en
   `salidas/3c/candidatas.json` antes de validar), con los plantados de validación contra el fondo oficial, igual que
   las compuertas de la etapa 3. Las combinaciones con una entrada sin fondo calculado (N3-08, N0-16) se ordenan
   contra la mitad B de los controles.
4. **Nunca se lee el corpus real** (`clase_unidad` = `real`): solo plantados, fondo barajado y controles barajados.

Uso:
    python herramientas/combinar_3c.py particion
    python herramientas/combinar_3c.py buscar
    python herramientas/combinar_3c.py validar
    python herramientas/combinar_3c.py sinsenal      (variante sin señal de bordes de la O3: ¿cuánto es construcción?)

Modo «solo CB-01» (para el repositorio público, que solo lleva el método final): agregar `--solo-cb01` a cualquiera de
los comandos. Usa solo las calibraciones de las 3 entradas de CB-01 (N3-01, N0-02 y N1-24), salta las otras 6 entradas
de la búsqueda y las 2 de comparación (N0-21 y N4-09) con un aviso, y escribe en `salidas/3c/solo-cb01/` (así nunca
pisa las salidas de la búsqueda completa). La partición es la misma (mismo código y misma semilla; queda en
`salidas/3c/particion.json`); la búsqueda se hace
solo entre las combinaciones de esas 3 entradas, y la validación da para CB-01 (`cauchy[N3-01+N0-02+N1-24](w=1,1)`) el
mismo R@5 que la búsqueda completa: cada combinación se mide solo con sus propias entradas.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from quipu_lab import agregar, metricas  # noqa: E402
from quipu_lab import combinar as cb  # noqa: E402

SALIDAS = RAIZ / "salidas"
OUT = SALIDAS / "3c"
ENSAYOS = SALIDAS / "ensayos" / "ensayos-592f8c7e7a" / "ensayos.parquet"
SEMILLA_PARTICION = "hq26-3C-particion-20261128"
FRAC_ENTRENAMIENTO = 0.70
PLANTILLAS = ("ficha_QU10001", "papel_1549")
N_FONDO = 448                    # tamaño del fondo oficial: el puesto contra otro fondo se escala a este tamaño
TIPOS = ("homologo", "copia")    # los únicos que tienen todas las entradas (los de bordes no corrieron escalado ni parcial)
NIVEL = 0.2
B_BOOT = 2000
P_COLUMNA = "p_valor"

# Entradas de la búsqueda (tarea 0; ver el registro de la 3C): la cadena (núcleo de las fichas CB-01 a CB-03) y los
# detectores auxiliares aprobados en la etapa 3. Calibraciones completas, nulo de referencia de cada una.
ENTRADAS = {
    "N3-01": "E2-N3-01-cadena-con-huecos-v1-calibracion-completa",
    "N0-02": "E2-N0-02-cadena-ordenada-v1-calibracion-completa",
    "N1-23": "E3-N1-23-bordes-color-v2-calibracion-completa",
    "N1-24": "E3-N1-24-bordes-grupo-v2-calibracion-completa",
    "N3-04": "E3-N3-04-bordes-bloque-color-v2-calibracion-completa",
    "NV-11": "E3-NV-11-estructura-grupos-v1-calibracion-completa",
    "N3-12": "E8-N3-12-huella-shazam-v1-calibracion-completa",
    "N3-08": "E7-N3-08-baker-v1-calibracion-completa",
    "N0-16": "E7-N0-16-identidad-v1-calibracion-completa",
}
NUCLEOS = ("N3-01", "N0-02")
# Solo para comparar (no entran a la búsqueda): la línea base de la compuerta y el control de redondez de la O5.
COMPARACION = {
    "N0-21": "E2-N0-21-tramo-2000-v1-calibracion-completa",
    "N4-09": "E5-N4-09-vecinos-rasgos-v1-calibracion-completa",
}
SINSENAL = {
    "N3-01": "E3C-N3-01-cadena-con-huecos-v1-calibracion-sinsenal-completa",
    "N0-02": "E3C-N0-02-cadena-ordenada-v1-calibracion-sinsenal-completa",
    "N1-23": "E3-N1-23-bordes-color-v2-calibracion-sinsenal-completa",
    "N1-24": "E3-N1-24-bordes-grupo-v2-calibracion-sinsenal-completa",
    "N3-04": "E3-N3-04-bordes-bloque-color-v2-calibracion-sinsenal-completa",
    "NV-11": "E3-NV-11-estructura-grupos-v1-calibracion-sinsenal-completa",
}
CONFIG_SINSENAL = RAIZ / "configs" / "E3-N1-24-bordes-grupo-v2-calibracion-sinsenal.yaml"
GRILLA_PESOS = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0)
UMBRALES_Y = (0.0, 1.0, 1.645, 2.0)
CB01 = ("N3-01", "N0-02", "N1-24")   # las 3 entradas del método final
SOLO_CB01 = False


def _ruta_particion() -> Path:
    """La partición: en `OUT`; en el modo solo CB-01, la común de `salidas/3c/` (es la misma: mismo código y semilla;
    así la encuentran también `revision_estadistica.py` y `variantes_3c.py`)."""
    return (SALIDAS / "3c" if SOLO_CB01 else OUT) / "particion.json"


def activar_solo_cb01() -> None:
    """Modo «solo CB-01»: deja solo las entradas de CB-01 y escribe en `salidas/3c/solo-cb01/` (ver el docstring)."""
    global ENTRADAS, COMPARACION, SINSENAL, OUT, SOLO_CB01
    SOLO_CB01 = True
    fuera = [k for k in ENTRADAS if k not in CB01] + list(COMPARACION)
    ENTRADAS = {k: ENTRADAS[k] for k in CB01}
    COMPARACION = {}
    SINSENAL = {k: SINSENAL[k] for k in CB01}
    OUT = SALIDAS / "3c" / "solo-cb01"
    print(f"AVISO (modo solo CB-01): se usan solo las calibraciones de {', '.join(CB01)}; se saltan {', '.join(fuera)} "
          f"(otras ideas: sus calibraciones no van en el repositorio público). Salidas en {OUT.relative_to(RAIZ)}.",
          flush=True)


def _con_entradas(c: cb.Combinacion) -> bool:
    """La combinación solo usa entradas que hay (siempre es así en la búsqueda completa)."""
    return all(e in ENTRADAS or e in COMPARACION for e in c.entradas)


# ---------------------------------------------------------------------------------------------------------
# Carga
# ---------------------------------------------------------------------------------------------------------

def _leer(exp: str) -> pd.DataFrame:
    n = agregar.leer_partes("nulos", exp, SALIDAS)
    if (n["clase_unidad"] == "real").any():           # salvaguarda (antes de filtrar): la 3C nunca usa el corpus real
        raise RuntimeError(f"{exp} trae unidades reales: la 3C no las usa")
    prin = "mejor" if (n["direccion"] == "mejor").any() else "directa"
    n = n[(n["direccion"] == prin) & n["clase_unidad"].isin(["plantado", "fondo", "barajado"])
          & n["plantilla"].isin(PLANTILLAS)]
    # p conservador (b_mayor_igual + 1)/(B + 1), no el aleatorizado: el número U del desempate es el mismo en todos los
    # detectores (revisión de la 3C), así que combinar p aleatorizados compartiría el azar. Los empates los rompe el z.
    p = n[P_COLUMNA].astype(float)
    p = p.where(n["z"].notna())                        # sin z (no evaluable) tampoco hay p
    return pd.DataFrame({"unidad_id": n["unidad_id"].to_numpy(), "clase": n["clase_unidad"].to_numpy(),
                         "plantilla": n["plantilla"].to_numpy(), "z": n["z"].astype(float).to_numpy(),
                         "p": p.to_numpy()}).drop_duplicates(["unidad_id", "clase", "plantilla"])


def tabla_ancha(mapa: dict[str, str], fondo_de: dict[str, str] | None = None) -> pd.DataFrame:
    """Una fila por (unidad_id, clase, plantilla) y dos columnas por idea: z_<id> y p_<id>. `fondo_de`: de dónde se
    toman el fondo y los controles cuando la corrida no los tiene (variante sin señal)."""
    ancha = None
    for idea, exp in mapa.items():
        d = _leer(exp)
        if fondo_de and idea in fondo_de:
            extra = _leer(fondo_de[idea])
            extra = extra[extra["clase"].isin(["fondo", "barajado"])]
            d = pd.concat([d[d["clase"] == "plantado"], extra])
        d = d.rename(columns={"z": f"z_{idea}", "p": f"p_{idea}"})
        ancha = d if ancha is None else ancha.merge(d, on=["unidad_id", "clase", "plantilla"], how="outer")
    return ancha


def ensayos_fijos() -> pd.DataFrame:
    e = pd.read_parquet(ENSAYOS)
    return e[["unidad_id", "id_ensayo", "tipo", "plantilla", "nivel_ruido", "escala", "anfitrion"]]


# ---------------------------------------------------------------------------------------------------------
# Partición (tarea 1)
# ---------------------------------------------------------------------------------------------------------

def _u(texto: str) -> float:
    return int(hashlib.sha256(texto.encode()).hexdigest()[:15], 16) / 16 ** 15


def particion(ens: pd.DataFrame) -> dict:
    anfitriones = sorted(ens["anfitrion"].unique())
    entrenamiento = sorted(a for a in anfitriones if _u(f"{SEMILLA_PARTICION}|anfitrion|{a}") < FRAC_ENTRENAMIENTO)
    validacion = sorted(set(anfitriones) - set(entrenamiento))
    controles_a = sorted(f"B-0-{k}" for k in range(1000) if _u(f"{SEMILLA_PARTICION}|control|B-0-{k}") < 0.5)
    controles_b = sorted(set(f"B-0-{k}" for k in range(1000)) - set(controles_a))
    cuerpo = {"semilla": SEMILLA_PARTICION, "frac_entrenamiento": FRAC_ENTRENAMIENTO,
              "anfitriones_entrenamiento": entrenamiento, "anfitriones_validacion": validacion,
              "controles_entrenamiento": controles_a, "controles_validacion": controles_b}
    cuerpo["huella"] = hashlib.sha256(json.dumps(cuerpo, sort_keys=True).encode()).hexdigest()
    return cuerpo


def cargar_particion() -> dict:
    return json.loads(_ruta_particion().read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------------------------------
# Evaluación de una combinación
# ---------------------------------------------------------------------------------------------------------

def _matrices(df: pd.DataFrame, entradas: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    Z = np.column_stack([df[f"z_{e}"].to_numpy(float) for e in entradas])
    P = np.column_stack([df[f"p_{e}"].to_numpy(float) for e in entradas])
    return Z, P


def puestos(c: cb.Combinacion, plant: pd.DataFrame, fondo: pd.DataFrame, factor: float,
            quitar_anfitrion: bool) -> pd.DataFrame:
    """Puesto de cada plantado contra el fondo (por plantilla). Con el fondo oficial se quita el anfitrión del propio
    plantado (`quitar_anfitrion`), como `evaluacion.puestos_plantados`; contra controles el puesto se escala por
    `factor` = 448 / número de controles."""
    filas = []
    for t in PLANTILLAS:
        pt = plant[plant["plantilla"] == t]
        ft = fondo[fondo["plantilla"] == t]
        if pt.empty or ft.empty:
            continue
        Zf, Pf = _matrices(ft, c.entradas)
        Zp, Pp = _matrices(pt, c.entradas)
        sf = cb.puntuar(c, Zf, Pf, Zref=Zf)
        sp = cb.puntuar(c, Zp, Pp, Zref=Zf)
        orden = np.sort(sf[~np.isnan(sf)])
        mayores = (len(orden) - np.searchsorted(orden, sp, side="right")).astype(float)
        if quitar_anfitrion:
            s_host = dict(zip(ft["unidad_id"], sf))
            h = np.array([s_host.get(f"F-{a}", np.nan) for a in pt["anfitrion"]])
            mayores -= (~np.isnan(h)) & (h > sp)
        puesto = 1 + factor * mayores
        puesto[np.isnan(sp)] = evaluacion_no_hallado()
        filas.append(pd.DataFrame({"id_ensayo": pt["id_ensayo"].to_numpy(), "plantilla": t, "tipo": pt["tipo"].to_numpy(),
                                   "nivel_ruido": pt["nivel_ruido"].to_numpy(), "anfitrion": pt["anfitrion"].to_numpy(),
                                   "s": sp, "puesto": puesto}))
    return pd.concat(filas, ignore_index=True) if filas else pd.DataFrame()


def evaluacion_no_hallado() -> int:
    return 10 ** 6


def ap_grupos_de_cinco(c: cb.Combinacion, pu: pd.DataFrame, fondo: pd.DataFrame, factor: float,
                       quitar_anfitrion: bool = False) -> float:
    """AP media de los ensayos de 5 plantados armados de 5 en 5 (orden de id_ensayo) dentro de cada celda
    (tipo, ruido, plantilla), contra el fondo: el puesto de cada uno cuenta el fondo (escalado) y los otros 4."""
    aps = []
    for (tipo, nivel, t), g in pu.groupby(["tipo", "nivel_ruido", "plantilla"]):
        ft = fondo[fondo["plantilla"] == t]
        Zf, Pf = _matrices(ft, c.entradas)
        sf = cb.puntuar(c, Zf, Pf, Zref=Zf)
        orden = np.sort(sf[~np.isnan(sf)])
        g = g.sort_values("id_ensayo")
        s, anf = g["s"].to_numpy(), g["anfitrion"].to_numpy()
        ids_f = ft["unidad_id"].to_numpy()
        for i in range(0, len(s) - 4, 5):
            zs = s[i:i + 5]
            if quitar_anfitrion:
                fuera = np.isin(ids_f, [f"F-{a}" for a in anf[i:i + 5]])
                orden = np.sort(sf[(~np.isnan(sf)) & (~fuera)])
            r = []
            for k, z in enumerate(zs):
                if np.isnan(z):
                    r.append(evaluacion_no_hallado())
                    continue
                otros = np.delete(zs, k)
                r.append(1 + factor * (len(orden) - np.searchsorted(orden, z, side="right")) + np.sum(otros[~np.isnan(otros)] > z))
            r = np.sort(r)
            aps.append(np.mean([(j + 1) / r[j] for j in range(5)]))
    return float(np.mean(aps)) if aps else float("nan")


def r5(pu: pd.DataFrame, tipo: str = "homologo", nivel: float = NIVEL, plantilla: str | None = None) -> float:
    g = pu[(pu["tipo"] == tipo) & np.isclose(pu["nivel_ruido"], nivel)]
    if plantilla:
        g = g[g["plantilla"] == plantilla]
    return float((g["puesto"] <= 5).mean()) if len(g) else float("nan")


# ---------------------------------------------------------------------------------------------------------
# Espacio de búsqueda (tarea 2)
# ---------------------------------------------------------------------------------------------------------

def ordenar_entradas(sub: tuple[str, ...]) -> tuple[str, ...]:
    """El núcleo va primero: N3-01, si no N0-02, si no el primero del orden de ENTRADAS."""
    orden = list(ENTRADAS)
    nuc = [n for n in NUCLEOS if n in sub]
    primero = nuc[0] if nuc else sorted(sub, key=orden.index)[0]
    resto = sorted((x for x in sub if x != primero), key=orden.index)
    return (primero, *resto)


def espacio(entradas: list[str]) -> list[cb.Combinacion]:
    combs = [cb.Combinacion(m, (e,)) for e in entradas for m in ("sola", "sola_p")]
    for r in (2, 3):
        for sub in itertools.combinations(entradas, r):
            e = ordenar_entradas(sub)
            for w in itertools.product(GRILLA_PESOS, repeat=r - 1):
                combs += [cb.Combinacion("suma_z", e, w), cb.Combinacion("rangos", e, w), cb.Combinacion("cauchy", e, w)]
            combs += [cb.Combinacion("rrf", e), cb.Combinacion("fisher", e), cb.Combinacion("regla_o", e)]
            combs += [cb.Combinacion("regla_y", e, umbral=u) for u in UMBRALES_Y]
            combs.append(cb.Combinacion("apilamiento", e))
    return combs


def familia(c: cb.Combinacion) -> str:
    return c.metodo


# ---------------------------------------------------------------------------------------------------------
# Comandos
# ---------------------------------------------------------------------------------------------------------

def cmd_particion() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    ruta = _ruta_particion()
    nueva = particion(ensayos_fijos())
    if ruta.exists() and json.loads(ruta.read_text(encoding="utf-8"))["huella"] != nueva["huella"]:
        raise SystemExit("La partición guardada no coincide con la que sale del código: no se cambia una vez fijada.")
    ruta.write_text(json.dumps(nueva, indent=1, ensure_ascii=False), encoding="utf-8")
    ens = ensayos_fijos()
    tr = ens["anfitrion"].isin(nueva["anfitriones_entrenamiento"])
    print(f"anfitriones: {len(nueva['anfitriones_entrenamiento'])} entrenamiento / {len(nueva['anfitriones_validacion'])} "
          f"validación; plantados: {tr.sum()} / {(~tr).sum()}; controles: {len(nueva['controles_entrenamiento'])} / "
          f"{len(nueva['controles_validacion'])}; huella {nueva['huella'][:16]}")
    return 0


def _datos(part: dict, mapa=None, fondo_de=None, ens=None) -> dict[str, pd.DataFrame]:
    ancha = tabla_ancha(mapa or {**ENTRADAS, **COMPARACION}, fondo_de)
    ens = ensayos_fijos() if ens is None else ens
    pl = ancha[ancha["clase"] == "plantado"].drop(columns="plantilla").merge(ens, on="unidad_id")
    pl = pl[pl["tipo"].isin(TIPOS)]
    tr = pl["anfitrion"].isin(part["anfitriones_entrenamiento"])
    ctl = ancha[ancha["clase"] == "barajado"]
    return {"plant_tr": pl[tr], "plant_va": pl[~tr], "fondo": ancha[ancha["clase"] == "fondo"],
            "ctl_a": ctl[ctl["unidad_id"].isin(part["controles_entrenamiento"])],
            "ctl_b": ctl[ctl["unidad_id"].isin(part["controles_validacion"])]}


def _factor(ctl: pd.DataFrame) -> float:
    return N_FONDO / max(1, ctl["unidad_id"].nunique())


def cmd_buscar() -> int:
    part = cargar_particion()
    d = _datos(part, ENTRADAS)
    pl, ctl = d["plant_tr"], d["ctl_a"]
    # sin plantados de validación ni fondo oficial en esta función: se borran para que no se usen por descuido
    del d
    factor = _factor(ctl)
    filas = []
    combs = espacio(list(ENTRADAS))
    pos = pl[pl["tipo"].isin(TIPOS)]
    for i, c in enumerate(combs):
        if c.metodo == "apilamiento":
            Zp, _ = _matrices(pos, c.entradas)
            Zn, _ = _matrices(ctl, c.entradas)
            c = cb.entrenar_apilamiento(c.entradas, Zp, Zn)
            combs[i] = c
        pu = puestos(c, pl, ctl, factor, quitar_anfitrion=False)
        fila = {"clave": c.clave(), "metodo": c.metodo, "n_entradas": len(c.entradas), "entradas": "+".join(c.entradas),
                "R5_hom20_ficha": r5(pu, plantilla=PLANTILLAS[0]), "R5_hom20_papel": r5(pu, plantilla=PLANTILLAS[1]),
                "R5_copia20": r5(pu, "copia"), "R5_hom0": r5(pu, nivel=0.0)}
        fila["objetivo"] = np.nanmean([fila["R5_hom20_ficha"], fila["R5_hom20_papel"]])
        fila["def"] = json.dumps(c.a_dict())
        filas.append(fila)
        if i % 2000 == 0:
            print(f"{i}/{len(combs)}", flush=True)
    df = pd.DataFrame(filas).sort_values(["objetivo", "R5_copia20"], ascending=False)
    # AP solo para las mejores (es lo que más tarda)
    top = df.head(60).index
    for ix in top:
        c = _de_dict(json.loads(df.at[ix, "def"]))
        pu = puestos(c, pl, ctl, factor, False)
        df.at[ix, "AP_hom20"] = ap_grupos_de_cinco(c, pu[(pu.tipo == "homologo") & np.isclose(pu.nivel_ruido, NIVEL)], ctl, factor)
    df.to_csv(OUT / "busqueda.csv", index=False)
    print(df.drop(columns="def").head(25).round(3).to_string(index=False))
    elegir_candidatas(df)
    return 0


def _de_dict(d: dict) -> cb.Combinacion:
    return cb.Combinacion(d["metodo"], tuple(d["entradas"]), tuple(d["pesos"]), d["umbral"], tuple(d["coef"]))


def elegir_candidatas(df: pd.DataFrame) -> None:
    """Lista cerrada para validar, elegida **solo** con el entrenamiento: la mejor idea sola (por z o por p, y la mejor
    de cada una); la mejor de cada familia
    (con ≥ 2 entradas); las 3 mejores en total; y las versiones simples de la ficha CB-01 sin ajustar (suma de z, RRF y
    Cauchy con pesos iguales sobre N3-01 + N1-23 + N1-24), que son la referencia «simple» de la auditoría."""
    sola = df[df["metodo"].isin(["sola", "sola_p"])].iloc[0]     # la mejor idea sola, por z o por p
    claves = [sola["clave"]] + [df[df["metodo"] == m].iloc[0]["clave"] for m in ("sola", "sola_p")]
    multi = df[df["n_entradas"] >= 2]
    for _, g in multi.groupby("metodo"):
        claves.append(g.sort_values(["objetivo", "R5_copia20", "n_entradas"], ascending=[False, False, True]).iloc[0]["clave"])
    claves += list(multi.head(3)["clave"])
    simples = [cb.Combinacion("suma_z", ("N3-01", "N1-23", "N1-24"), (1.0, 1.0)),
               cb.Combinacion("rrf", ("N3-01", "N1-23", "N1-24")),
               cb.Combinacion("cauchy", ("N3-01", "N1-23", "N1-24"), (1.0, 1.0)),
               # versiones con pesos iguales de lo que ganó en el entrenamiento (para ver si los pesos ajustados aportan)
               cb.Combinacion("cauchy", ("N3-01", "N0-02"), (1.0,)),
               cb.Combinacion("cauchy", ("N3-01", "N0-02", "N1-24"), (1.0, 1.0)),
               # sensibilidad: la misma con N0-02 de núcleo (N3-01 saca del ranking al 20 % del fondo; N0-02, al 4 %)
               cb.Combinacion("cauchy", ("N0-02", "N3-01", "N1-24"), (1.0, 1.0))]
    defs = {r["clave"]: json.loads(r["def"]) for _, r in df.iterrows() if r["clave"] in set(claves)}
    for s in simples:
        if _con_entradas(s):      # en el modo solo CB-01 se saltan las que usan N1-23
            defs.setdefault(s.clave(), s.a_dict())
    lista = {"mejor_sola": sola["clave"], "candidatas": list(dict.fromkeys(list(defs))), "definiciones": defs,
             "particion": cargar_particion()["huella"]}
    (OUT / "candidatas.json").write_text(json.dumps(lista, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"candidatas para validar ({len(lista['candidatas'])}): mejor sola = {sola['clave']}")
    for k in lista["candidatas"]:
        print("  ", k)


def boot_por_grupo(dif: np.ndarray, grupos: np.ndarray, B: int = B_BOOT, semilla: int = 1) -> tuple[float, float]:
    """IC 95 % de la media de `dif` remuestreando **grupos enteros** (anfitriones) con reposición (revisión de la 3C: hay
    hasta 6 ensayos por anfitrión y no son independientes)."""
    u, inv = np.unique(grupos, return_inverse=True)
    sumas = np.bincount(inv, weights=dif, minlength=len(u))
    cuentas = np.bincount(inv, minlength=len(u)).astype(float)
    rng = np.random.default_rng(semilla)
    idx = rng.integers(0, len(u), size=(B, len(u)))
    medias = sumas[idx].sum(axis=1) / cuentas[idx].sum(axis=1)
    return float(np.quantile(medias, 0.025)), float(np.quantile(medias, 0.975))


def _delta(pu_a: pd.DataFrame, pu_b: pd.DataFrame, semilla: int = 1) -> tuple[float, float, float, int]:
    """ΔR@5 pareado por ensayo (a − b), en homólogo con ruido del 20 % y las dos plantillas juntas, con IC bootstrap
    por anfitrión."""
    cols = ["id_ensayo", "plantilla", "anfitrion", "puesto"]
    f = lambda p: p[(p.tipo == "homologo") & np.isclose(p.nivel_ruido, NIVEL)][cols]
    m = f(pu_a).merge(f(pu_b).drop(columns="anfitrion"), on=["id_ensayo", "plantilla"], suffixes=("_a", "_b"))
    dif = (m["puesto_a"] <= 5).astype(float).to_numpy() - (m["puesto_b"] <= 5).astype(float).to_numpy()
    lo, hi = boot_por_grupo(dif, m["anfitrion"].to_numpy(), B_BOOT, semilla)
    return float(dif.mean()), lo, hi, len(dif)


def _delta_ap(c_a, pu_a, fondo_a, fa, qa, c_b, pu_b, fondo_b, fb, qb, semilla: int = 1) -> tuple[float, float, float]:
    """ΔAP pareado por ensayo de 5 (mismos 5 plantados), homólogo 20 %, con IC bootstrap por ensayo de 5. Contra el fondo
    oficial (`qa`, `qb`) se quitan del fondo los 5 anfitriones del grupo, como `evaluacion.grupos_de_cinco`."""
    def aps(c, pu, fondo, factor, quitar):
        out = {}
        for t in PLANTILLAS:
            g = pu[(pu.tipo == "homologo") & np.isclose(pu.nivel_ruido, NIVEL) & (pu.plantilla == t)].sort_values("id_ensayo")
            ft = fondo[fondo["plantilla"] == t]
            Zf, Pf = _matrices(ft, c.entradas)
            sf = cb.puntuar(c, Zf, Pf, Zref=Zf)
            ids_f = ft["unidad_id"].to_numpy()
            s, ids, anf = g["s"].to_numpy(), g["id_ensayo"].to_numpy(), g["anfitrion"].to_numpy()
            for i in range(0, len(s) - 4, 5):
                fuera = np.isin(ids_f, [f"F-{x}" for x in anf[i:i + 5]]) if quitar else np.zeros(len(ids_f), bool)
                orden = np.sort(sf[(~np.isnan(sf)) & (~fuera)])
                zs, r = s[i:i + 5], []
                for k, z in enumerate(zs):
                    if np.isnan(z):
                        r.append(10 ** 6)
                        continue
                    o = np.delete(zs, k)
                    r.append(1 + factor * (len(orden) - np.searchsorted(orden, z, side="right")) + np.sum(o[~np.isnan(o)] > z))
                r = np.sort(r)
                out[(t, int(ids[i]))] = np.mean([(j + 1) / r[j] for j in range(5)])
        return out
    a, b = aps(c_a, pu_a, fondo_a, fa, qa), aps(c_b, pu_b, fondo_b, fb, qb)
    k = sorted(set(a) & set(b))
    dif = np.array([a[x] - b[x] for x in k])
    lo, hi = metricas.bootstrap_ic(dif, np.mean, B_BOOT, semilla)
    return float(np.mean([a[x] for x in k])), float(dif.mean()), lo, hi


def _fondo_para(c: cb.Combinacion, d: dict) -> tuple[pd.DataFrame, float, bool, str]:
    """Fondo de validación: el oficial si todas las entradas lo tienen; si no, la mitad B de los controles."""
    f = d["fondo"]
    if all(f[f"z_{e}"].notna().any() for e in c.entradas):
        return f, 1.0, True, "fondo oficial"
    return d["ctl_b"], _factor(d["ctl_b"]), False, "controles B"


def _fpr_ks(c: cb.Combinacion, d: dict) -> dict:
    """FPR(α) y D de KS del p de la combinación en los controles de validación (mitad B). Para `suma_z` la covarianza
    nula se estima con los controles de entrenamiento (mitad A). Los métodos sin p propio se miden con el p empírico
    contra el fondo oficial (o la mitad A si no hay fondo)."""
    out = {}
    for t in PLANTILLAS:
        cb_t = d["ctl_b"][d["ctl_b"]["plantilla"] == t]
        Z, P = _matrices(cb_t, c.entradas)
        if c.metodo in ("cauchy", "fisher", "sola", "sola_p", "suma_z"):
            ca = d["ctl_a"][d["ctl_a"]["plantilla"] == t]
            cov = cb.cov_nula_z(_matrices(ca, c.entradas)[0]) if c.metodo == "suma_z" else None
            p = cb.p_combinado(c, Z, P, cov)
            fuente = "fórmula"
        else:
            f, _, oficial, _ = _fondo_para(c, d)
            f = f[f["plantilla"] == t] if oficial else d["ctl_a"][d["ctl_a"]["plantilla"] == t]
            Zf, Pf = _matrices(f, c.entradas)
            sf = cb.puntuar(c, Zf, Pf, Zref=Zf)
            sf = np.sort(sf[~np.isnan(sf)])
            s = cb.puntuar(c, Z, P, Zref=Zf)
            p = (1 + len(sf) - np.searchsorted(sf, s, side="left")) / (1 + len(sf))
            p[np.isnan(s)] = np.nan
            fuente = "empírico"
        p = p[~np.isnan(p)]
        out[t] = {"n": len(p), "FPR01": float(np.mean(p <= 0.01)), "FPR05": float(np.mean(p <= 0.05)),
                  "FPR10": float(np.mean(p <= 0.10)), "KS": metricas.ks_uniforme(p) if len(p) else float("nan"),
                  "fuente_p": fuente}
    return out


def validar_lista(claves: list[str], defs: dict, d: dict, mejor_sola: str, etiqueta: str) -> pd.DataFrame:
    base_c = _de_dict(defs[mejor_sola]) if mejor_sola in defs else cb.Combinacion("sola", (mejor_sola.split("[")[1].rstrip("]"),))
    # la línea base se mide contra el mismo fondo que cada combinación (revisión de la 3C)
    fondos = {"fondo oficial": (d["fondo"], 1.0, True), "controles B": (d["ctl_b"], _factor(d["ctl_b"]), False)}
    bases = {k: puestos(base_c, d["plant_va"], *v) for k, v in fondos.items()}
    refs = {}
    for r in ("N0-21", "N4-09"):
        if f"z_{r}" in d["plant_va"]:
            cr = cb.Combinacion("sola", (r,))
            refs[r] = (cr, puestos(cr, d["plant_va"], d["fondo"], 1.0, True))
    filas = []
    for k in claves:
        c = _de_dict(defs[k])
        f, fac, quitar, nombre_fondo = _fondo_para(c, d)
        pu = puestos(c, d["plant_va"], f, fac, quitar)
        pu_base = bases[nombre_fondo]
        dl, lo, hi, n = _delta(pu, pu_base)
        ap, dap, aplo, aphi = _delta_ap(c, pu, f, fac, quitar, base_c, pu_base, f, fac, quitar)
        fila = {"conjunto": etiqueta, "clave": k, "metodo": c.metodo, "fondo": nombre_fondo,
                "R5_hom20_ficha": r5(pu, plantilla=PLANTILLAS[0]), "R5_hom20_papel": r5(pu, plantilla=PLANTILLAS[1]),
                "R5_hom0": r5(pu, nivel=0.0), "R5_hom10": r5(pu, nivel=0.1), "R5_hom30": r5(pu, nivel=0.3),
                "R5_copia20": r5(pu, "copia"), "R5_copia0": r5(pu, "copia", 0.0),
                "AP_hom20": ap, "dR5_vs_sola": dl, "dR5_lo": lo, "dR5_hi": hi, "n_pares": n,
                "dAP_vs_sola": dap, "dAP_lo": aplo, "dAP_hi": aphi}
        for r, (cr, pur) in refs.items():
            x = _delta(pu, pur)
            fila[f"dR5_vs_{r}"], fila[f"dR5_vs_{r}_lo"] = x[0], x[1]
        for t, v in _fpr_ks(c, d).items():
            corto = "ficha" if t.startswith("ficha") else "papel"
            for m, val in v.items():
                fila[f"{m}_{corto}"] = val
        filas.append(fila)
        print(f"  {k}: R5 {fila['R5_hom20_ficha']:.3f}/{fila['R5_hom20_papel']:.3f}  ΔR5 {dl:+.3f} [{lo:+.3f}, {hi:+.3f}]  "
              f"ΔAP {dap:+.3f} [{aplo:+.3f}, {aphi:+.3f}]", flush=True)
    return pd.DataFrame(filas)


def cmd_validar() -> int:
    part = cargar_particion()
    cand = json.loads((OUT / "candidatas.json").read_text(encoding="utf-8"))
    if cand["particion"] != part["huella"]:
        raise SystemExit("Las candidatas se eligieron con otra partición.")
    d = _datos(part)
    claves = [k for k in [cand["mejor_sola"]] + cand["candidatas"]
              if k not in cand["definiciones"] or _con_entradas(_de_dict(cand["definiciones"][k]))]
    df = validar_lista(claves, cand["definiciones"], d, cand["mejor_sola"], "validacion")
    df = df.drop_duplicates("clave")
    df.to_csv(OUT / "validacion.csv", index=False)
    return 0


def cmd_sinsenal() -> int:
    """Las candidatas sobre los plantados sin señal de bordes (todos: nunca se usaron para elegir). Contra el fondo
    oficial (las corridas sin señal no tienen fondo propio; se toma el de la calibración principal, mismo nulo y
    semilla). Si una combinación con bordes sigue ganando aquí, su ganancia no viene de los bordes."""
    import yaml
    from quipu_lab import plantados

    cand = json.loads((OUT / "candidatas.json").read_text(encoding="utf-8"))
    spec = yaml.safe_load(CONFIG_SINSENAL.read_text(encoding="utf-8"))["plantados"]
    ens = plantados.tabla_ensayos(spec)[["unidad_id", "id_ensayo", "tipo", "plantilla", "nivel_ruido", "escala", "anfitrion"]]
    mapa = dict(SINSENAL)
    fondo_de = {k: ENTRADAS[k] for k in mapa}
    ancha = tabla_ancha(mapa, fondo_de)
    pl = ancha[ancha["clase"] == "plantado"].drop(columns="plantilla").merge(ens, on="unidad_id")
    part = cargar_particion()
    ctl = ancha[ancha["clase"] == "barajado"]
    d = {"plant_va": pl, "fondo": ancha[ancha["clase"] == "fondo"],
         "ctl_a": ctl[ctl["unidad_id"].isin(part["controles_entrenamiento"])],
         "ctl_b": ctl[ctl["unidad_id"].isin(part["controles_validacion"])]}
    claves = [k for k in [cand["mejor_sola"]] + cand["candidatas"]
              if all(e in mapa for e in cand["definiciones"].get(k, {"entradas": ["?"]})["entradas"])]
    df = validar_lista(claves, cand["definiciones"], d, cand["mejor_sola"], "sin_senal")
    df.to_csv(OUT / "sinsenal.csv", index=False)
    return 0


def main() -> int:
    args = sys.argv[1:]
    if "--solo-cb01" in args:
        args.remove("--solo-cb01")
        activar_solo_cb01()
    cmd = args[0] if args else ""
    if cmd == "candidatas":      # rehace la lista cerrada desde busqueda.csv (sin volver a buscar)
        elegir_candidatas(pd.read_csv(OUT / "busqueda.csv"))
        return 0
    return {"particion": cmd_particion, "buscar": cmd_buscar, "validar": cmd_validar, "sinsenal": cmd_sinsenal}.get(
        cmd, lambda: print(__doc__) or 1)()


if __name__ == "__main__":
    sys.exit(main())
