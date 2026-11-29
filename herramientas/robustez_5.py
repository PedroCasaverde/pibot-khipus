"""Etapa 5: robustez de CB-01. Corre el multiverso, el bootstrap con ruido y el «dejar uno fuera», y escribe los resultados.

Uso:
  python herramientas/robustez_5.py multiverso            # 44 configuraciones (B = 1000), componentes con caché
  python herramientas/robustez_5.py bootstrap [N]         # N réplicas (300 por defecto), B = 200, se puede ampliar
  python herramientas/robustez_5.py ref                   # principal sin ruido con B = 200 (referencia)
  python herramientas/robustez_5.py fuera                 # quitar una cuerda a la vez de cada candidato
  python herramientas/robustez_5.py verificar             # la principal con B = 2000 contra las tablas de la etapa 4

Todo sale en `salidas/etapa5/` (fuera de git: los resultados son privados). El protocolo está en `especificaciones/preregistro.yaml`,
sección `etapa_5`. Usa `PROCESOS` (4 por defecto en modo paralelo) y reanuda lo que ya esté escrito.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from quipu_lab import robustez as R  # noqa: E402
from quipu_lab import rutas  # noqa: E402

SAL = rutas.SALIDAS / "etapa5"
B_MULTI = int(os.environ.get("B_MULTI", "1000"))   # 1000 = el del preregistro; otro valor = corrida complementaria (se declara aparte)
SUF = "" if B_MULTI == 1000 else f"_B{B_MULTI}"
COMP = SAL / f"componentes{SUF}"
B_BOOT = 200
B_FUERA = 200
PRINCIPAL = "P0-principal"
PROCESOS = int(os.environ.get("PROCESOS", "4"))
ETAPA4 = rutas.SALIDAS / "etapa4" / "oficial" / "completa"


def log(m: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)


def trozos(lista, n):
    return [lista[i:i + n] for i in range(0, len(lista), n)]


def candidatos() -> pd.DataFrame:
    """Los 10 del top 10 de la etapa 4 y los controles con la cadena completa (6 de 6 bloques de N3-01)."""
    t = pd.read_csv(ETAPA4 / "top10.csv")
    r = pd.read_parquet(ETAPA4 / "ranking_principal_td06.parquet")
    top = [(u, int(p), "top10") for u, p in zip(t["unidad_id"], t["puesto"])]
    ctrl = r[(r["encontrados_N3-01"] == 6) & (~r["unidad_id"].isin(t["unidad_id"])) & (r["puesto"] <= 29)]   # 11 entre los puestos 15 y 29 (prompt)
    ctrl = [(u, int(p), "control_6de6") for u, p in zip(ctrl["unidad_id"], ctrl["puesto"])]
    # los dos del top 10 con 6 de 6 se anotan como top10 (ya están arriba)
    d = pd.DataFrame(top + ctrl, columns=["unidad_id", "puesto_etapa4", "grupo"])
    d["encontrados_N3-01"] = d["unidad_id"].map(r.set_index("unidad_id")["encontrados_N3-01"])
    return d


# ---------------------------------------------------------------------------------------------------------
# Multiverso
# ---------------------------------------------------------------------------------------------------------

def correr_comp(c: R.Comp, pool) -> pd.DataFrame:
    ruta = COMP / f"{c.clave()}.parquet"
    if ruta.exists():
        return pd.read_parquet(ruta)
    t0 = time.time()
    idx = R.indices_elegibles(c.corpus)
    tareas = [(c.corpus, ch, c, B_MULTI) for ch in trozos(idx, 12)]
    filas = [f for fs in pool.map(R.tarea_comp, tareas) for f in fs]
    d = pd.DataFrame(filas)
    COMP.mkdir(parents=True, exist_ok=True)
    tmp = ruta.with_suffix(".tmp")
    d.to_parquet(tmp, index=False)
    tmp.replace(ruta)
    log(f"componente {c.nombre_corto()} ({len(idx)} fichas): {time.time() - t0:.0f} s")
    return d


def rankear_config(cfg: dict, tablas: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Ranking de la configuración: filas = fichas del corpus de la configuración."""
    filas = []
    for c in R.comps_de(cfg):
        d = tablas[c.clave()]
        filas.append(d[d["plantilla"] == cfg["plantilla"]])
    w = R.tabla_ancha(pd.concat(filas).to_dict("records"), R.ENTRADAS)[cfg["plantilla"]]
    ent = R.entradas_de(cfg)
    rk = R.ranking(w, ent, cfg["pesos"], cfg["orden"], cfg["nucleo"])
    rk["unidad_id"] = rk.index
    rk["configuracion"] = cfg["nombre"]
    rk["familia"] = cfg["familia"]
    rk["m"] = int(rk["puntaje"].notna().sum())
    for e in R.ENTRADAS:
        rk[f"z_{e}"] = w[f"z_{e}"].reindex(rk.index).to_numpy()
        rk[f"p_{e}"] = w[f"p_{e}"].reindex(rk.index).to_numpy()
    return rk.reset_index(drop=True)


def multiverso() -> None:
    cfgs = R.multiverso()
    comps = {}
    for g in cfgs:
        for c in R.comps_de(g):
            comps[c.clave()] = c
    log(f"{len(cfgs)} configuraciones, {len(comps)} componentes distintos, B = {B_MULTI}, {PROCESOS} procesos")
    tablas = {}
    t0 = time.time()
    with ProcessPoolExecutor(PROCESOS) as pool:
        for k, c in comps.items():
            tablas[k] = correr_comp(c, pool)
    log(f"componentes listos en {time.time() - t0:.0f} s")
    rks = [rankear_config(g, tablas) for g in cfgs]
    d = pd.concat(rks, ignore_index=True)
    d["duplicada_de"] = d["configuracion"].map({g["nombre"]: g.get("duplicada_de") for g in cfgs})
    SAL.mkdir(parents=True, exist_ok=True)
    d.to_parquet(SAL / f"multiverso_rankings{SUF}.parquet", index=False)
    (SAL / "multiverso_configs.json").write_text(json.dumps(cfgs, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    log(f"escrito {SAL / f'multiverso_rankings{SUF}.parquet'} ({len(d)} filas)")


# ---------------------------------------------------------------------------------------------------------
# Bootstrap con ruido
# ---------------------------------------------------------------------------------------------------------

def bootstrap(n: int) -> None:
    ruta = SAL / "bootstrap_rankings.parquet"
    SAL.mkdir(parents=True, exist_ok=True)
    partes = SAL / "bootstrap_partes"
    partes.mkdir(exist_ok=True)
    idx = R.indices_elegibles("oficial")
    t0 = time.time()
    with ProcessPoolExecutor(PROCESOS) as pool:
        for r in range(n):
            f = partes / f"rep-{r:04d}.parquet"
            if f.exists():
                continue
            filas = [x for fs in pool.map(R.tarea_boot, [(r, ch, B_BOOT) for ch in trozos(idx, 16)]) for x in fs]
            w = R.tabla_ancha(filas)["ficha_QU10001"]
            rk = R.ranking(w)
            rk["unidad_id"] = rk.index
            rk["rep"] = r
            for e in R.ENTRADAS:
                rk[f"z_{e}"] = w[f"z_{e}"].reindex(rk.index).to_numpy()
            tmp = f.with_suffix(".tmp")
            rk.reset_index(drop=True).to_parquet(tmp, index=False)
            tmp.replace(f)
            if r % 10 == 0:
                log(f"réplica {r + 1}/{n}  ({(time.time() - t0) / (r + 1):.1f} s por réplica)")
    d = pd.concat([pd.read_parquet(a) for a in sorted(partes.glob("rep-*.parquet"))], ignore_index=True)
    d.to_parquet(ruta, index=False)
    log(f"escrito {ruta} ({d['rep'].nunique()} réplicas)")


# ---------------------------------------------------------------------------------------------------------
# Referencia sin ruido con el mismo B del bootstrap y de «dejar uno fuera»
# ---------------------------------------------------------------------------------------------------------

def ref200() -> pd.DataFrame:
    ruta = SAL / "referencia_B200.parquet"
    if ruta.exists():
        return pd.read_parquet(ruta)
    idx = R.indices_elegibles("oficial")
    SAL.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(PROCESOS) as pool:
        filas = [x for e in R.ENTRADAS for fs in pool.map(R.tarea_comp, [("oficial", ch, R.Comp(e), B_FUERA) for ch in trozos(idx, 12)]) for x in fs]
    w = R.tabla_ancha(filas)["ficha_QU10001"]
    rk = R.ranking(w)
    rk["unidad_id"] = rk.index
    for e in R.ENTRADAS:
        rk[f"z_{e}"] = w[f"z_{e}"].reindex(rk.index).to_numpy()
        rk[f"p_{e}"] = w[f"p_{e}"].reindex(rk.index).to_numpy()
    rk = rk.reset_index(drop=True)
    rk.to_parquet(ruta, index=False)
    log(f"referencia con B = {B_FUERA}: {len(rk)} fichas")
    return rk


# ---------------------------------------------------------------------------------------------------------
# Dejar uno fuera (una cuerda a la vez)
# ---------------------------------------------------------------------------------------------------------

def fuera() -> None:
    ref200()
    cand = candidatos()
    cor = R.corpus_ordenado("oficial")
    pos = {q.unidad_id: i for i, q in enumerate(cor)}
    SAL.mkdir(parents=True, exist_ok=True)
    partes = SAL / "fuera_partes"
    partes.mkdir(exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(PROCESOS) as pool:
        for u in cand["unidad_id"]:
            f = partes / f"{u.replace('/', '_')}.parquet"
            if f.exists():
                continue
            i = pos[u]
            n = cor[i].n
            cuerdas = list(range(n))
            filas = [x for fs in pool.map(R.tarea_fuera, [(i, ch, B_FUERA) for ch in trozos(cuerdas, 8)]) for x in fs]
            d = pd.DataFrame(filas)
            d["unidad_real"] = u
            tmp = f.with_suffix(".tmp")
            d.to_parquet(tmp, index=False)
            tmp.replace(f)
            log(f"{u}: {n} cuerdas, {time.time() - t0:.0f} s")
    d = pd.concat([pd.read_parquet(a) for a in sorted(partes.glob("*.parquet"))], ignore_index=True)
    d.to_parquet(SAL / "fuera_filas.parquet", index=False)


# ---------------------------------------------------------------------------------------------------------
# Verificación contra la etapa 4
# ---------------------------------------------------------------------------------------------------------

def verificar() -> None:
    """Con B = 2000 y las mismas semillas, z y p de N3-01 de unas fichas deben salir iguales a las tablas de la etapa 4."""
    r = pd.read_parquet(ETAPA4 / "ranking_principal_td06.parquet")
    r = r[r["plantilla"] == "ficha_QU10001"] if "plantilla" in r else r
    cor = R.corpus_ordenado("oficial")
    pos = {q.unidad_id: i for i, q in enumerate(cor)}
    # ranking_principal_td06 trae zf__ (z de las corridas fijas, B = 2000) y p_valor (Besag–Clifford): se compara z
    # Cuatro fichas de la cabeza del ranking de la etapa 4 (antes una lista fija; se leen del archivo para no escribir
    # códigos de quipu en el código que va al repositorio público: etapa 7A).
    orden = "puesto" if "puesto" in r else "p_valor"
    lista = list(r.sort_values(orden)["unidad_id"].drop_duplicates().head(4))
    peor = 0.0
    for u in lista:
        q = cor[pos[u]]
        for e in R.ENTRADAS:
            f = R.evaluar(q, R.clave_de(q, "oficial"), R.Comp(e), 2000, ("ficha_QU10001",))[0]
            ref = float(r.set_index("unidad_id").loc[u, f"zf__{e}"])
            d = abs(f["z"] - ref) if np.isfinite(ref) and np.isfinite(f["z"]) else (0.0 if (np.isnan(ref) and np.isnan(f["z"])) or ref == f["z"] else np.inf)
            peor = max(peor, d)
            log(f"{u} {e}: z mío {f['z']:.6f}  etapa 4 {ref:.6f}  dif {d:.2e}")
    log(f"mayor diferencia: {peor:.2e}")
    (SAL / "verificacion.json").write_text(json.dumps({"mayor_diferencia_z": peor, "fichas": lista}), encoding="utf-8")


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    cmd = argv[0]
    if cmd == "multiverso":
        multiverso()
    elif cmd == "bootstrap":
        bootstrap(int(argv[1]) if len(argv) > 1 else 300)
    elif cmd == "ref":
        ref200()
    elif cmd == "fuera":
        fuera()
    elif cmd == "verificar":
        verificar()
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
