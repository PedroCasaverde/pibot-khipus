"""Escribe las configuraciones de la etapa 4 (corpus real, nivel B) en `configs/E4-*.yaml`.

Uso:  python herramientas/configs_4.py [--solo-cb01]

Con `--solo-cb01` (repositorio público, que solo lleva el método final) escribe las configuraciones de las 3 entradas de
CB-01 (N3-01, N0-02, N1-24: fijas, Besag–Clifford, señuelos, ampliado y sensibilidad del nulo) y las de N1-23 y N3-04,
que usa la parte G del criterio del top 5; salta, con un aviso, las ideas solas y los controles de otras ideas, cuyas
calibraciones no van en esa copia. Sin la opción escribe las 32, como siempre.

Todas usan la MISMA semilla (20261128): así la barajada b de un quipu es la misma permutación en N3-01, N0-02 y N1-24
(los tres barajan con `nucleo.barajar_nb` sobre los mismos valores y con la misma semilla por quipu), y el p global de
la combinación se puede calcular réplica por réplica (preregistro, sección `etapa_4`). Los parámetros de cada detector
son los de su configuración de calibración (`configs/E2-…`, `E3-…`, `E7-…`, `E8-…`), sin cambios.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

RAIZ = Path(__file__).resolve().parents[1]
SEMILLA = 20261128
PRE = "especificaciones/preregistro.yaml"

# idea -> (nombre corto, configuración de calibración de donde salen el detector y el nulo)
ENTRADAS = {
    "N3-01": ("cadena-con-huecos", "E2-N3-01-cadena-con-huecos-v1-calibracion"),
    "N0-02": ("cadena-ordenada", "E2-N0-02-cadena-ordenada-v1-calibracion"),
    "N1-24": ("bordes-grupo", "E3-N1-24-bordes-grupo-v2-calibracion"),
}
SOLAS = {   # ideas aprobadas que se reportan solas (no entran a la respuesta principal)
    "N0-16": ("identidad", "E7-N0-16-identidad-v1-calibracion"),
    "N1-23": ("bordes-color", "E3-N1-23-bordes-color-v2-calibracion"),
    "N3-04": ("bordes-bloque-color", "E3-N3-04-bordes-bloque-color-v2-calibracion"),
    "N3-08": ("baker", "E7-N3-08-baker-v1-calibracion"),
    "N3-12": ("huella-shazam", "E8-N3-12-huella-shazam-v1-calibracion"),
    "NV-11": ("estructura-grupos", "E3-NV-11-estructura-grupos-v1-calibracion"),
}
CONTROLES = {   # líneas base y control de redondez (preregistro, controles_obligatorios)
    "N0-21": ("tramo-2000", "E2-N0-21-tramo-2000-v1-calibracion"),
    "N4-09": ("vecinos-rasgos", "E5-N4-09-vecinos-rasgos-v1-calibracion"),
}
PARTE_G = ("N1-23", "N3-04")   # ideas solas que usa la parte G del criterio del top 5 (van en el modo solo CB-01)
SENSIBILIDAD = {   # nulos de sensibilidad (O2, TV-05): N3-01 y N0-02 con otro nulo; N1-24 queda con el suyo
    "dentro-de-grupo": "barajar_dentro_de_grupo",
    "orden-de-grupos": "barajar_orden_de_grupos",
    "generador-contable": "generador_contable",
}


def _base(cal: str) -> dict:
    return yaml.safe_load((RAIZ / "configs" / f"{cal}.yaml").read_text(encoding="utf-8"))


def config(idea: str, cal: str, experimento: str, *, seleccion: str, plantillas: list[str], modo: str, B: int,
           corpus: str = "oficial", nulo: str | None = None, notas: str, por_parte: int = 50) -> dict:
    b = _base(cal)
    nu = {"nombre": nulo or b["nulo"]["nombre"], "modo": modo, "B": B}
    if modo == "besag_clifford":
        nu["h"] = 10
    d = {
        "experimento": experimento,
        "tipo": "corpus",
        "ideas": [idea],
        "detector": b["detector"],
        "plantillas": plantillas,
        "direccion": "ambas",
        "tolerancia": b["tolerancia"],
        "nulo": nu,
        "semilla": SEMILLA,
        "corpus": corpus,
        "quipus": {"seleccion": seleccion},
        "tamano": "minima",
        "particion": {"unidades_por_parte": por_parte},
        "ejecucion": {"donde": "local", "procesos": "auto", "timeout_s": 3600},
        "metricas": ["p_valor", "q_bh", "z", "frac_evaluables", "segundos_por_unidad"],
        "compuerta": "ninguna",
        "preregistro": PRE,
        "notas": notas,
    }
    if "tolerancia_pct" in b:
        d["tolerancia_pct"] = b["tolerancia_pct"]
    return d


def todas(solo_cb01: bool = False) -> dict[str, dict]:
    res: dict[str, dict] = {}
    solas = {**SOLAS, **CONTROLES}
    if solo_cb01:
        fuera = [i for i in solas if i not in PARTE_G]
        solas = {i: solas[i] for i in PARTE_G}
        print(f"AVISO (modo solo CB-01): se saltan las ideas solas y los controles {', '.join(fuera)} (otras ideas: sus "
              "calibraciones no van en el repositorio público; no entran a la respuesta principal)")
    pl = ["ficha_QU10001", "papel_1549"]
    for idea, (corto, cal) in ENTRADAS.items():
        e = f"E4-{idea}-{corto}-corpus"
        res[f"{e}-fijas"] = config(idea, cal, f"{e}-fijas", seleccion="todos", plantillas=pl, modo="fijas", B=2000,
                                   notas="Etapa 4: entrada de CB-01. Puntaje para los 582; maxT con 2000 barajadas comunes.")
        res[f"{e}-bc"] = config(idea, cal, f"{e}-bc", seleccion="elegibles", plantillas=pl, modo="besag_clifford", B=20000,
                                notas="Etapa 4: entrada de CB-01. p de Besag–Clifford (hasta 20.000, h = 10) para el valor q.")
        res[f"{e}-senuelos"] = config(idea, cal, f"{e}-senuelos", seleccion="elegibles", plantillas=["senuelos"],
                                      modo="fijas", B=200,
                                      notas="Etapa 4: z contra las 50 plantillas señuelo, para la especificidad.")
        res[f"{e}-ampliado"] = config(idea, cal, f"{e}-ampliado", seleccion="todos", plantillas=pl, modo="fijas", B=2000,
                                      corpus="ampliado",
                                      notas="Etapa 4: corpus ampliado (se reporta aparte; la respuesta sale del oficial).")
    for idea, (corto, cal) in solas.items():
        e = f"E4-{idea}-{corto}-corpus-fijas"
        tipo = "control" if idea in CONTROLES else "idea aprobada sola"
        res[e] = config(idea, cal, e, seleccion="todos", plantillas=pl, modo="fijas", B=2000,
                        notas=f"Etapa 4: {tipo}; no entra a la respuesta principal.")
    for idea in ("N3-01", "N0-02"):
        corto, cal = ENTRADAS[idea]
        for nombre_s, nulo in SENSIBILIDAD.items():
            e = f"E4-{idea}-{corto}-corpus-sens-{nombre_s}"
            res[e] = config(idea, cal, e, seleccion="elegibles", plantillas=pl, modo="fijas", B=1000, nulo=nulo,
                            notas=f"Etapa 4: sensibilidad del nulo ({nulo}); se reporta, no elige.")
            # Agregado después de la primera lectura: con B = 1000 el q mínimo es 447/1001 ≈ 0,45 y la regla «q < 0,20» del
            # preregistro no se podía cumplir nunca; con Besag–Clifford (hasta 20.000) sí (cambio anotado en el preregistro).
            res[f"{e}-bc"] = config(idea, cal, f"{e}-bc", seleccion="elegibles", plantillas=pl, modo="besag_clifford",
                                    B=20000, nulo=nulo, notas=f"Etapa 4: sensibilidad del nulo ({nulo}) con Besag–Clifford, para el valor q.")
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Configuraciones de la etapa 4")
    ap.add_argument("--solo-cb01", action="store_true", help="solo CB-01 y la parte G (repositorio público)")
    a = ap.parse_args(argv)
    if not a.solo_cb01:
        faltan = [cal for corto, cal in {**ENTRADAS, **SOLAS, **CONTROLES}.values()
                  if not (RAIZ / "configs" / f"{cal}.yaml").exists()]
        if faltan:
            raise SystemExit(f"faltan calibraciones de otras ideas ({', '.join(faltan)}): en el repositorio público, "
                             "corre con --solo-cb01")
    for nombre, d in todas(a.solo_cb01).items():
        ruta = RAIZ / "configs" / f"{nombre}.yaml"
        texto = "# Generada por herramientas/configs_4.py (etapa 4, corpus real). No editar a mano.\n"
        texto += yaml.safe_dump(d, sort_keys=False, allow_unicode=True, width=120)
        ruta.write_text(texto, encoding="utf-8", newline="\n")
        print(ruta.relative_to(RAIZ))


if __name__ == "__main__":
    main()
