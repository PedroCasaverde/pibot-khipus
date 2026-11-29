"""Parecido con el modelo, en porcentaje, y cuerdas que valen la suma de otras (N0-20). Descriptivo y posterior.

Lo pidió el mentor de la hackatón el 28-nov (`etapas/registros/mentoria-20261128.md`): pensar en una herramienta para el
arqueólogo, «plausibilidad, no exactitud», y mostrar «qué sumatorias de cuerdas se encuentran que tengan un resultado en
otra cuerda». **Nada de esto cambia el top 5 ni ningún resultado:** no puntúa, no entra al ranking y no tiene nulo.
El parecido dice cuánto se parece un quipu al modelo; el valor p (que ya calcula el motor) dice si ese parecido es más que
suerte.

**Parecido** (la misma definición usa la pantalla «Compara tu quipu», `parecido()` de `demo/fixtures_comparar.py`; si se
cambia aquí, se cambia allá). Sobre la mejor cadena de N3-01 (`cadena_con_huecos`, tolerancia «intervalo», plantilla
`ficha_QU10001`; la cadena va en el orden de `cadena_completa`: 800 · 700 · 800 · 580 y después 500 · 500). Se leen los
dos sentidos y gana el de mayor puntaje; con empate gana «invertida», como el motor (`ejecutar.py` elige con `max` sobre
las tuplas (puntaje, dirección)). La evidencia se usa tal cual la da el detector:

- `bloques_encontrados`: bloques con error ≤ 10 % (campo `encontrado` de la evidencia), de 6;
- `con_valores_registrados`: de esos, los que no tienen cuerdas vacías (`n_vacios` = 0);
- `parecido_pct`: redondeo de 100 × bloques_encontrados / 6;
- `error_medio_pct`: 100 × el promedio del `error` de los 6 bloques; un bloque que no está en la evidencia cuenta con
  error 1, como en el puntaje: es 100 × (−puntaje) / 6 (sin redondear);
- `cortes_en_borde_de_grupo` de `bordes_considerados`: los bordes son el inicio de cada bloque de la evidencia y el fin del
  último, **en el sentido de lectura** (en la lectura invertida, el inicio de un bloque es su `hasta + 1` y el fin del
  último es su `desde`); los extremos del quipu no cuentan, porque siempre son frontera (como `nucleo.contar_bordes_nb`).
  Con la ficha y sus 7 grupos da 5 de 5.

**Aviso:** en quipus largos con números redondos los seis bloques pueden aparecer por azar; por eso el parecido va siempre
al lado del valor p.

**Cuerdas que valen la suma de otras** (N0-20, `especificaciones/tablero-ideas.csv`): una cuerda con valor > 0 que es
exactamente igual a la suma de un **grupo completo** de 2 o más cuerdas, todas con valor registrado y al menos dos
distintas de 0 (si no, sería una copia y no una suma). El grupo puede ser
el vecino de la izquierda o de la derecha del grupo de la cuerda (`grupo_vecino`, la regla del tablero), o el resto de su
propio grupo (`mismo_grupo`, la relación de Ascher «la primera o la última cuerda de un grupo es el total de las demás»).
Los grupos son los tramos entre fronteras de grupo. En la ficha de Huánuco (grupos de la web oficial) hay una: la cuerda
11 (400) vale el resto de su grupo, 120 + 60 + 120 + 60 + 40, dentro del 800 de la comunidad; de grupo vecino, ninguna. No se buscan subconjuntos sueltos: con tantos números redondos,
cualquier valor sale como suma de algunas cuerdas por azar.
"""
from __future__ import annotations

import math

import numpy as np

from . import detectores, plantillas
from .datos import Quipu

N_BLOQUES = 6
UMBRAL_ENCONTRADO = 0.10  # el mismo `umbral_encontrado` del detector

DEFINICION = {
    "detector": "N3-01 cadena_con_huecos (tolerancia intervalo, plantilla ficha_QU10001, mejor de los dos sentidos)",
    "bloques_encontrados": "bloques con error ≤ 10 %, de 6",
    "con_valores_registrados": "de los encontrados, los que no tienen cuerdas vacías",
    "parecido_pct": "redondeo de 100 × bloques_encontrados / 6",
    "error_medio_pct": "100 × promedio del error de los 6 bloques (bloque ausente = 1): 100 × (−puntaje) / 6",
    "cortes_en_borde_de_grupo": "inicio de cada bloque y fin del último, en el sentido de lectura, que caen en una "
                                "frontera de grupo; sin los extremos del quipu (de bordes_considerados)",
    "sumas_de_otras": "cuerda con valor > 0 igual a la suma de un grupo completo de 2 o más cuerdas con valor "
                      "(grupo vecino o el resto de su propio grupo)",
}

_DET = None
_PLANTILLA = None


def _detector():
    global _DET, _PLANTILLA
    if _DET is None:
        _DET = detectores.obtener("cadena_con_huecos", {}, tolerancia="intervalo")
        _PLANTILLA = plantillas.obtener("ficha_QU10001")
    return _DET, _PLANTILLA


def mejor_evidencia(q: Quipu) -> tuple[list[dict], str | None]:
    """La evidencia de N3-01 en el sentido de mayor puntaje, como en el corpus. Con empate gana «invertida»: el motor
    (`quipu_lab/ejecutar.py`) elige con `max((puntaje, dirección))` y «invertida» > «directa». Sin evaluar: ([], None)."""
    det, pl = _detector()
    mejor = None
    for d in ("directa", "invertida"):
        r = det.puntuar(q, pl, d)
        if r.puntaje is None:
            return [], None
        if mejor is None or (r.puntaje, d) > (mejor[0], mejor[2]):
            mejor = (r.puntaje, r.evidencia, d)
    return mejor[1], mejor[2]


def parecido_desde_evidencia(evidencia: list[dict], frontera_grupo: np.ndarray | None,
                             direccion: str = "directa") -> dict:
    """Los campos del parecido a partir de la evidencia de N3-01 tal cual (lista de bloques con `desde`, `hasta`, `error`,
    `encontrado` y `n_vacios`, en índices del orden original) y del sentido de lectura que ganó. `frontera_grupo` tiene
    n + 1 valores; sin ella, los cortes quedan en None."""
    ev = list(evidencia or [])
    enc = [b for b in ev if b.get("encontrado")]
    suma_err = sum(float(b["error"]) for b in ev) + 1.0 * (N_BLOQUES - len(ev))  # = −puntaje
    cortes = considerados = None
    if frontera_grupo is not None and ev:
        fg = np.asarray(frontera_grupo, dtype=bool)
        n = len(fg) - 1
        if direccion == "invertida":  # al revés, un bloque «empieza» por su cuerda de más a la derecha
            bordes = [int(b["hasta"]) + 1 for b in ev] + [int(ev[-1]["desde"])]
        else:
            bordes = [int(b["desde"]) for b in ev] + [int(ev[-1]["hasta"]) + 1]
        interiores = [i for i in bordes if 0 < i < n]
        considerados = len(interiores)
        cortes = int(sum(bool(fg[i]) for i in interiores))
    return {
        "bloques_encontrados": len(enc),
        "con_valores_registrados": sum(1 for b in enc if not b.get("n_vacios")),
        "n_bloques": N_BLOQUES,
        "parecido_pct": int(math.floor(100 * len(enc) / N_BLOQUES + 0.5)),
        "error_medio_pct": 100 * suma_err / N_BLOQUES,
        "cortes_en_borde_de_grupo": cortes,
        "bordes_considerados": considerados,
    }


def parecido_quipu(q: Quipu) -> dict:
    """Parecido de un quipu: corre N3-01 en los dos sentidos y resume su mejor cadena. Agrega `direccion` y `evaluable`."""
    ev, d = mejor_evidencia(q)
    out = parecido_desde_evidencia(ev, q.frontera_grupo, d or "directa")
    out.update({"direccion": d, "evaluable": d is not None})
    return out


def grupos_de(frontera_grupo: np.ndarray) -> list[tuple[int, int]]:
    """Tramos [desde, hasta] (índices de cuerda, inclusive) entre fronteras de grupo consecutivas."""
    fg = np.asarray(frontera_grupo, dtype=bool)
    cortes = [i for i in range(len(fg)) if fg[i]]
    if not cortes or cortes[0] != 0:
        cortes = [0] + cortes
    if cortes[-1] != len(fg) - 1:
        cortes.append(len(fg) - 1)
    return [(a, b - 1) for a, b in zip(cortes, cortes[1:]) if b > a]


def sumas_de_otras(valor: np.ndarray, frontera_grupo: np.ndarray) -> list[dict]:
    """N0-20: cuerdas que valen exactamente la suma de un grupo completo (2 o más cuerdas, todas con valor).

    Devuelve una fila por relación: `cuerda` (índice 0-basado), `valor`, `tipo` (`grupo_vecino` o `mismo_grupo`) y
    `sumandos` (índices de las cuerdas que suman). Una cuerda puede salir más de una vez (con grupos distintos)."""
    v = np.asarray(valor, dtype=float)
    gr = grupos_de(frontera_grupo)
    de = {}
    for g, (a, b) in enumerate(gr):
        for i in range(a, b + 1):
            de[i] = g

    def completo(idx):
        x = v[idx]  # 2 o más cuerdas, todas con valor, y al menos 2 que no valen 0 (si no, es una copia y no una suma)
        return len(idx) >= 2 and not np.isnan(x).any() and int((x > 0).sum()) >= 2

    out = []
    for k in range(len(v)):
        if np.isnan(v[k]) or v[k] <= 0:
            continue
        g = de[k]
        a, b = gr[g]
        propios = [i for i in range(a, b + 1) if i != k]
        if completo(propios) and abs(v[propios].sum() - v[k]) < 1e-9:
            out.append({"cuerda": k, "valor": float(v[k]), "tipo": "mismo_grupo", "sumandos": propios})
        for h in (g - 1, g + 1):
            if 0 <= h < len(gr):
                c, d = gr[h]
                idx = list(range(c, d + 1))
                if completo(idx) and abs(v[idx].sum() - v[k]) < 1e-9:
                    out.append({"cuerda": k, "valor": float(v[k]), "tipo": "grupo_vecino", "sumandos": idx})
    return out
