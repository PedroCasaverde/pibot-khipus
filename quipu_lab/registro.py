"""Registro de ideas como plugins y generador de configuraciones.

Cada idea del catálogo que se implementa es un *plugin*: una clase de detector (`quipu_lab/detectores/`) o de nulo
(`quipu_lab/nulos.py`) con su ID del catálogo (por ejemplo `N0-02`). Este módulo las junta y **genera sola** la
configuración YAML de cada una, así cada oleada de la etapa 3 solo escribe el plugin y su prueba.

    python -m quipu_lab.registro                 # lista las ideas registradas
    python -m quipu_lab.registro N0-02 minima    # escribe configs/E1-N0-02-cadena-ordenada-v1.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from . import config as cfgmod
from . import detectores, nulos, rutas

SEMILLA_BASE = 20261127
PLANTILLAS_DEFECTO = ["ficha_QU10001", "papel_1549", "senuelos"]
# Ensayos de calibración: **iguales para todas las ideas y todas las oleadas** (los guarda `plantados.cargar_o_crear`
# con su huella). Si se cambia algo de aquí (salvo `fondo`, `controles` y `senuelos_hacia`, que son opciones de la
# corrida) se generan otros ensayos y las puntuaciones de oleadas anteriores dejan de ser comparables.
PLANTADOS_CALIBRACION = {
    "tipos": ["copia", "homologo", "escalado", "parcial"], "niveles_ruido": [0.0, 0.1, 0.2, 0.3], "ensayos": 200,
    "por_ensayo": 1, "escalas": [0.5, 2.0], "semilla_ensayos": 20261127, "p_borde": 0.8, "p_grupo": 0.5,
    "plantillas_origen": ["ficha_QU10001", "papel_1549"],
    "senuelos_origen": {"n": 50, "por_senuelo": 4, "ruido": 0.2},
    "fondo": True, "controles": 1000, "senuelos_hacia": {"n": 50, "ruido": 0.2, "ensayos": 100},
}
METRICAS_CALIBRACION = ["R@5", "P@5", "AP", "MRR", "AUC", "FPR@0.01", "FPR@0.05", "FPR@0.10", "KS_D", "delta_R@5_base",
                        "especificidad", "especificidad_razon", "R@5_senuelo", "curva_recuperacion", "spearman_z_largo",
                        "bloques_acertados", "frac_evaluables", "segundos_por_unidad"]


def registradas() -> dict[str, dict]:
    """ID de la idea → descripción del plugin. Incluye las ideas que cubre cada plugin."""
    res: dict[str, dict] = {}
    for nombre, clase in detectores.REGISTRO_DETECTORES.items():
        res[clase.idea_id] = {"tipo": "detector", "nombre": nombre, "ideas": list(clase.ideas or (clase.idea_id,)),
                              "parametros": dict(clase.PARAMETROS), "compuerta": getattr(clase, "compuerta", "principal")}
    for nombre, nulo in nulos.REGISTRO_NULOS.items():
        res[nulo.idea_id] = {"tipo": "nulo", "nombre": nombre, "ideas": [nulo.idea_id], "parametros": {},
                             "compuerta": "nulo"}
    return res


def ideas_cubiertas() -> set[str]:
    return {i for p in registradas().values() for i in p["ideas"]}


def _nombre_experimento(idea_id: str, etapa: str, version: int) -> str:
    p = registradas()[idea_id]
    return f"{etapa}-{idea_id}-{p['nombre'].replace('_', '-')}-v{version}"


def config_para(idea_id: str, tipo_corrida: str = "minima", version: int = 1, **cambios) -> dict:
    """Diccionario de configuración de una idea registrada, ya validado.

    * `minima`: la prueba técnica de la etapa 2 (10 quipus, 100 barajadas, sin preregistro, sin ranking).
    * `calibracion`: la compuerta del nivel A (plantados con ruido); necesita el generador de plantados de la O1.
    """
    reg = registradas()
    if idea_id not in reg:
        raise KeyError(f"La idea {idea_id} no está registrada. Hay: {sorted(reg)}")
    p = reg[idea_id]
    if p["tipo"] != "detector":
        raise ValueError(f"{idea_id} es un {p['tipo']}: su configuración la genera el detector que lo usa")
    base = {
        "tipo": "detector", "ideas": p["ideas"],
        "detector": {"nombre": p["nombre"], "parametros": {}},
        "plantillas": ["ficha_QU10001"], "direccion": "ambas", "tolerancia": "intervalo",
        "nulo": {"nombre": "barajar_valores_vacios_fijos", "modo": "fijas", "B": 100},
        "semilla": SEMILLA_BASE, "corpus": "oficial",
        "particion": {"unidades_por_parte": 10}, "ejecucion": {"donde": "local", "procesos": 1},
    }
    if tipo_corrida == "minima":
        base.update({"experimento": _nombre_experimento(idea_id, "E1", version),
                     "quipus": {"seleccion": "primeros_n", "n": 10}, "tamano": "minima",
                     "metricas": ["segundos_por_unidad", "frac_evaluables"], "compuerta": "ninguna",
                     "prueba_tecnica": True,
                     "notas": f"Prueba técnica de {idea_id}: tiempo por unidad y reproducibilidad. No se lee su ranking."})
    elif tipo_corrida == "calibracion":
        base.update({"experimento": _nombre_experimento(idea_id, "E2", version) + "-calibracion", "tipo": "plantados",
                     "plantillas": ["ficha_QU10001", "papel_1549"],
                     "nulo": {"nombre": "barajar_valores_vacios_fijos", "modo": "fijas", "B": 1000},
                     "quipus": {"seleccion": "ninguno"}, "plantados": dict(PLANTADOS_CALIBRACION),
                     "tamano": "minima", "particion": {"unidades_por_parte": 400},
                     "ejecucion": {"donde": "local", "procesos": "auto", "timeout_s": 3000},
                     "metricas": METRICAS_CALIBRACION, "compuerta": p["compuerta"],
                     "notas": "Calibración de nivel A con los ensayos fijos de la O1. Se escala en tres tamaños: "
                              "minima, mediana y completa (REGLAS.md §3)."})
        base.pop("prueba_tecnica", None)
    else:
        raise ValueError(f"tipo de corrida desconocido: {tipo_corrida}")
    for k, v in cambios.items():
        base[k] = v
    return cfgmod.validar(base)


def escribir_config(idea_id: str, tipo_corrida: str = "minima", directorio: Path | None = None, **cambios) -> Path:
    d = config_para(idea_id, tipo_corrida, **cambios)
    directorio = Path(directorio or rutas.CONFIGS)
    directorio.mkdir(parents=True, exist_ok=True)
    ruta = directorio / f"{d['experimento']}.yaml"
    d = {k: v for k, v in d.items() if not (k == "tolerancia_pct" and v == 0.0)}
    ruta.write_text(f"# Generada por quipu_lab.registro para {idea_id} ({tipo_corrida}).\n"
                    + yaml.safe_dump(d, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return ruta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Ideas registradas y sus configuraciones")
    ap.add_argument("idea", nargs="?")
    ap.add_argument("tipo_corrida", nargs="?", default="minima", choices=["minima", "calibracion"])
    a = ap.parse_args(argv)
    if not a.idea:
        for i, p in sorted(registradas().items()):
            print(f"{i}\t{p['tipo']}\t{p['nombre']}\tcubre {', '.join(p['ideas'])}")
        return 0
    print(escribir_config(a.idea, a.tipo_corrida))
    return 0


if __name__ == "__main__":
    sys.exit(main())
