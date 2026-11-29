"""Controles de la etapa 2B: el positivo (Santa y Corongo 1670) y el negativo (padrones que no calzan con ningún quipu).

* **Control positivo.** El padrón de 1670 de San Pedro de Corongo y los seis quipus del valle de Santa (KH0323–KH0328).
  Medrano y Urton (2018) es de pago; FitzPatrick (2024, CC BY 4.0, OSF) trae las tablas 1 a 6 con los mismos números
  y las ordena con combinatoria. Aquí se estructuran como una plantilla con respuesta conocida: cuántas cuerdas
  colgantes y cuántos grupos de seis cuerdas tiene cada quipu, cuántos tributarios tiene cada pachaca y cómo se
  reparten en dos mitades (recto y verso). El método debe recuperar esos seis quipus y esas cuentas.
* **Control negativo.** Bonilla (2026) probó padrones coloniales de otras provincias y no encontró en ellos ninguna de las
  relaciones de los quipus de Santa y Paracas («0 de 18 pruebas»). Sus tablas no vienen en el paquete de Zenodo
  (solo su reporte y sus notas). Las plantillas negativas salen de las mismas familias del TextosBook (Chucuito 1567,
  Jauja 1570, Huaraz 1558, Huánuco 1562, Canta): ver `d1_controles.json` y `plantillas.rival`.

Todo número lleva su fuente. Lo que dice el artículo se comprueba contra el corpus y contra la combinatoria.
"""
from __future__ import annotations

from itertools import combinations

import pandas as pd

# --- Tabla 1 de FitzPatrick (2024): nombres de los seis quipus de Santa ------------------------------------------
SANTA_QUIPUS = {   # código KH: (alias UR, N.° de Radicati)
    "KH0323": ("UR087", 6), "KH0324": ("UR088", 1), "KH0325": ("UR089", 5),
    "KH0326": ("UR090", 5), "KH0327": ("UR091", 2), "KH0328": ("UR092", 4),
}
# FitzPatrick (2024, sección 2.1): cuántos grupos de seis cuerdas tiene cada quipu y el total de cuerdas colgantes.
SANTA_GRUPOS_DE_SEIS = {"KH0323": 48, "KH0324": 9, "KH0325": 34, "KH0326": 17, "KH0327": 15, "KH0328": 10}
SANTA_CUERDAS_COLGANTES_TOTAL = 804
SANTA_GRUPOS_TOTAL = 133

# --- Padrón de 1670 de San Pedro de Corongo (FitzPatrick 2024, Tablas 2 y 4) -------------------------------------
PACHACAS_1670 = {"Namus": 18, "Corongo": 23, "Cuyuchin": 9, "Cusca": 7, "Guauyan": 41, "Ucore": 32}
SANTA_VERSO_OBSERVADO = 70   # grupos de seis con el nudo de unión «verso»
SANTA_RECTO_OBSERVADO = 63
# Medrano y Urton (2018), según FitzPatrick (Tabla 2): verso = Corongo, Guauyan, Cusca (71); recto = Namus, Cuyuchin, Ucore (59)
ALINEACION_MEDRANO_URTON = {"verso": ("Corongo", "Guauyan", "Cusca"), "recto": ("Namus", "Cuyuchin", "Ucore")}
# Propuesta de FitzPatrick (Tabla 4): verso = Namus, Cuyuchin, Guauyan (68 → 70 con los dos ausentes); recto = Corongo, Cusca, Ucore (62)
ALINEACION_FITZPATRICK = {"verso": ("Namus", "Cuyuchin", "Guauyan"), "recto": ("Corongo", "Cusca", "Ucore")}


def total_pachacas(nombres) -> int:
    return sum(PACHACAS_1670[n] for n in nombres)


def todas_las_alineaciones() -> pd.DataFrame:
    """Las 20 formas de elegir tres pachacas para el verso (Tabla 3 de FitzPatrick), con sus sumas y su error."""
    filas = []
    for verso in combinations(PACHACAS_1670, 3):
        recto = tuple(p for p in PACHACAS_1670 if p not in verso)
        sv, sr = total_pachacas(verso), total_pachacas(recto)
        filas.append({"verso": "+".join(verso), "recto": "+".join(recto), "suma_verso": sv, "suma_recto": sr,
                      "error_absoluto": abs(sv - SANTA_VERSO_OBSERVADO) + abs(sr - SANTA_RECTO_OBSERVADO)})
    return pd.DataFrame(filas).sort_values(["error_absoluto", "verso"]).reset_index(drop=True)


def comprobar_santa_contra_corpus(cuerdas_medium: pd.DataFrame) -> dict:
    """Comprueba las cuentas del artículo con `quipus_limpios_medium`.

    Las cuerdas con clasificación del OKR (T = superior, M = marcador) no son colgantes del cuerpo del quipu: quitadas,
    el corpus da exactamente las **804** colgantes del artículo y múltiplos de seis por quipu (excepto KH0326, que da
    108 = 18 × 6, mientras que el artículo cuenta 17 grupos en ese quipu y 133 en total, no 134: la diferencia de uno
    queda anotada, no explicada).
    """
    s = cuerdas_medium[cuerdas_medium["codigo_kh"].isin(SANTA_QUIPUS)]
    sin = s[s["clasificacion_okr"].isna()]
    por_kh = sin.groupby("codigo_kh").size().to_dict()
    res = {"colgantes_con_clasificadas": int(len(s)), "colgantes_sin_clasificadas": int(len(sin)),
           "por_quipu": por_kh,
           "coincide_804": int(len(sin)) == SANTA_CUERDAS_COLGANTES_TOTAL,
           "grupos_de_seis_por_quipu": {k: v // 6 for k, v in por_kh.items()},
           "multiplos_de_seis": {k: v % 6 == 0 for k, v in por_kh.items()},
           "qu": dict(zip(s["codigo_kh"], s["codigo_qu"]))}
    res["grupos_de_seis_total"] = int(sum(v // 6 for v in por_kh.values()))
    return res
