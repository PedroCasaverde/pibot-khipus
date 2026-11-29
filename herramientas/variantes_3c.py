"""Etapa 3C: las combinaciones congeladas sobre variantes de los plantados que nunca se usaron para elegir.

* `web7`: los 7 grupos físicos de la web oficial (27-nov) en vez de los 2 de la lámina (copias con los grupos de la web,
  homólogos con cada bloque como grupo propio, `p_grupo` = 1). Pedido de la sesión principal (28-nov).
* `gen2`: el segundo generador de la O4 (valores no redondos, `p_corte_redondo` = 0,2, perfil de daños medido). Es la
  prueba de que la combinación no gana solo por redondez (control N4-09 de la O5).
* `fijos`: los ensayos fijos de la O1 completos (entrenamiento + validación), solo como cifra descriptiva de «2 grupos»
  para comparar con `web7` con el mismo tamaño de muestra (las cifras de selección son las de validación).

Ninguna variante cambia nada de lo congelado: se leen las definiciones de `salidas/3c/candidatas.json` (más las de
referencia de abajo) y se miden. Uso:  python herramientas/variantes_3c.py web7|gen2|fijos
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

RAIZ = Path(__file__).resolve().parents[1] if (Path(__file__).resolve().parents[1] / "quipu_lab").exists() else Path.cwd()
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "herramientas"))

import combinar_3c as c3  # noqa: E402
from quipu_lab import combinar as cb  # noqa: E402
from quipu_lab import config, plantados  # noqa: E402

# Referencias que se piden aparte: N3-01 + N1-24 con suma de z (la cifra 0,73 de la O3) y CB-01 de la ficha.
EXTRA = [cb.Combinacion("suma_z", ("N3-01", "N1-24"), (1.0,)), cb.Combinacion("sola_p", ("N3-01",)),
         cb.Combinacion("sola_p", ("N1-24",)), cb.Combinacion("sola", ("N1-24",)), cb.Combinacion("sola", ("N4-09",)),
         cb.Combinacion("sola", ("N0-21",))]

VARIANTES = {
    "web7": {
        "mapa": {"N3-01": "E3C-N3-01-cadena-con-huecos-v1-calibracion-web7grupos-completa",
                 "N0-02": "E3C-N0-02-cadena-ordenada-v1-calibracion-web7grupos-completa",
                 "N1-23": "E3C-N1-23-bordes-color-v2-calibracion-web7grupos-completa",
                 "N1-24": "E3C-N1-24-bordes-grupo-v2-calibracion-web7grupos-completa",
                 "N3-04": "E3C-N3-04-bordes-bloque-color-v2-calibracion-web7grupos-completa",
                 "NV-11": "E3C-NV-11-estructura-grupos-v1-calibracion-web7grupos-completa"},
        "config": "E3C-N1-24-bordes-grupo-v2-calibracion-web7grupos.yaml",
        "fondo_principal": True,
    },
    "gen2": {
        "mapa": {"N3-01": "E2-N3-01-cadena-con-huecos-v1-calibracion-gen2-completa",
                 "N0-02": "E3C-N0-02-cadena-ordenada-v1-calibracion-gen2-completa",
                 "N1-24": "E3C-N1-24-bordes-grupo-v2-calibracion-gen2-completa",
                 "N4-09": "E3C-N4-09-vecinos-rasgos-v1-calibracion-gen2-completa"},
        "config": "E3C-N1-24-bordes-grupo-v2-calibracion-gen2.yaml",
        "fondo_principal": False,       # la gen2 tiene su propia semilla de ensayos, y con ella su propio fondo
    },
    "fijos": {
        "mapa": {**c3.ENTRADAS, **c3.COMPARACION},
        "config": None,
        "fondo_principal": False,
    },
}


def main() -> int:
    nombre = sys.argv[1] if len(sys.argv) > 1 else ""
    if nombre not in VARIANTES:
        print(__doc__)
        return 1
    v = VARIANTES[nombre]
    cand = json.loads((c3.OUT / "candidatas.json").read_text(encoding="utf-8"))
    defs = dict(cand["definiciones"])
    for c in EXTRA:
        defs.setdefault(c.clave(), c.a_dict())
    mapa = {k: e for k, e in v["mapa"].items() if (c3.SALIDAS / "nulos" / e).exists()}
    for k in set(v["mapa"]) - set(mapa):
        print(f"aviso: falta la corrida {v['mapa'][k]} ({k}); se mide sin esa entrada")
    if v["config"]:
        spec = config.cargar(RAIZ / "configs" / v["config"])["plantados"]
        ens = plantados.tabla_ensayos(spec)[["unidad_id", "id_ensayo", "tipo", "plantilla", "nivel_ruido", "escala", "anfitrion"]]
    else:
        ens = c3.ensayos_fijos()
    fondo_de = {k: (c3.ENTRADAS | c3.COMPARACION)[k] for k in mapa} if v["fondo_principal"] else None
    ancha = c3.tabla_ancha(mapa, fondo_de)
    pl = ancha[ancha["clase"] == "plantado"].drop(columns="plantilla").merge(ens, on="unidad_id")
    pl = pl[pl["tipo"].isin(c3.TIPOS)]
    ctl = ancha[ancha["clase"] == "barajado"]
    d = {"plant_va": pl, "fondo": ancha[ancha["clase"] == "fondo"], "ctl_a": ctl, "ctl_b": ctl}
    claves = [k for k in [cand["mejor_sola"]] + cand["candidatas"] + [c.clave() for c in EXTRA]
              if all(e in mapa for e in defs[k]["entradas"])]
    claves = list(dict.fromkeys(claves))
    base = cand["mejor_sola"] if all(e in mapa for e in defs[cand["mejor_sola"]]["entradas"]) else claves[0]
    df = c3.validar_lista(claves, defs, d, base, nombre)
    df.to_csv(c3.OUT / f"variante-{nombre}.csv", index=False)
    print(f"escrito {c3.OUT / f'variante-{nombre}.csv'} ({len(pl)} plantados; base del Δ: {base})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
