"""Detector VF-02 «formato local con largos libres» (posterior y exploratorio; preregistro propio).

**Por qué existe.** VF-01 (`formato.py`) busca la parte local de la ficha a cualquier escala, pero exige que los seis tramos
tengan 4, 2, 1, 4, 1 y 3 cuerdas (±1). Una variante con otro número de cuerdas por categoría, como los quipus de ejecución
que describió Alejo Rojas, queda fuera. VF-02 quita ese filtro. Reglas: `especificaciones/preregistro-formato-libre.yaml`.

**Fórmula (una lámina).**
  1. *Tramos.* Las dos lecturas de VF-01: grupos físicos o rachas de color.
  2. *Estructura.* 6 tramos seguidos, de cualquier tamaño. En la lectura por colores, dos colores alternados A B A B A B.
  3. *Proporciones, sin escala.* d_k = ln(total del tramo k) − ln(R_k), con R = 360, 440, 240, 180, 40 y 120.
     D_prop = desviación típica de los d_k (un tramo con una cuerda sin valor no tiene total; hacen falta 4 totales).
  4. S = −D_prop por segmento; T = el mejor segmento del quipu (las dos lecturas, los dos sentidos). Sin segmento, T = −10.
  Es el núcleo de VF-01 con `tolerancia_largo` = 1 000 000 y `usar_motivo` = False.

**Qué barajan los nulos.** (i) N1-01 y (ii) los largos de los tramos, como VF-01. (iii) N1-30a, `barajar_orden_de_grupos`: los
grupos enteros cambian de lugar con sus cuerdas, valores y colores, y las rachas de color se recalculan (regla literal). Pone
a prueba el orden, que Rojas dijo que es fijo. p_VF02 = máx(p_i, p_ii, p_iii).

**Cómo podría engañarnos.** (1) Sin filtro de largos, cualquier quipu con 6 tramos tiene muchas ventanas; la búsqueda se
repite entera en cada barajada, así que eso entra en el p. (2) Un segmento con 4 totales se ajusta más fácil que uno con 6;
la sensibilidad preregistrada `min_tramos_con_total` = 6 lo muestra. (3) Los grupos de los quipus reales son homogéneos y el
nulo (i) rompe eso; el nulo (iii) lo conserva. (4) Con pocos grupos, el nulo (iii) tiene pocas permutaciones y el p no baja
de un piso. (5) No usa la parte estatal.
"""
from __future__ import annotations

import numba
import numpy as np

from .. import nulos, rutas
from ..aleatorio import barajar_nb
from ..datos import Quipu
from ..plantillas import Plantilla
from . import ErrorParametros, registrar_detector
from . import formato as F

NULO_ORDEN = "barajar_orden_de_grupos"
NULOS_VF02 = (nulos.NULO_BASE, "barajar_largos_de_tramo", NULO_ORDEN)
TOLERANCIA_LIBRE = 1_000_000


@numba.njit(cache=True)
def _permutar_grupos(vals, cc_canon, cg, orden):
    """El quipu con los grupos en el orden `orden`: valores, colores canónicos y cortes de grupo nuevos."""
    n = len(vals)
    G = len(cg) - 1
    v = np.empty(n)
    c = np.empty(n, dtype=np.int64)
    nc = np.empty(G + 1, dtype=np.int64)
    nc[0] = 0
    pos = 0
    for t in range(G):
        g = orden[t]
        for i in range(cg[g], cg[g + 1]):
            v[pos] = vals[i]
            c[pos] = cc_canon[i]
            pos += 1
        nc[t + 1] = pos
    return v, c, nc


@numba.njit(cache=True)
def _rachas_de_color(cc_canon):
    """Cortes de las rachas de color con la regla literal (cambia el color y los dos son conocidos) y el color de cada
    racha (el de su primera cuerda con color conocido; −1 si ninguna lo tiene). Igual que `formato.cortes_colores`."""
    n = len(cc_canon)
    tmp = np.empty(n + 1, dtype=np.int64)
    k = 0
    tmp[k] = 0
    k += 1
    for i in range(1, n):
        a = cc_canon[i - 1]
        b = cc_canon[i]
        if a != b and a >= 0 and b >= 0:
            tmp[k] = i
            k += 1
    tmp[k] = n
    k += 1
    cortes = tmp[:k].copy()
    col = np.full(k - 1, -1, dtype=np.int64)
    for t in range(k - 1):
        for i in range(cortes[t], cortes[t + 1]):
            if cc_canon[i] >= 0:
                col[t] = cc_canon[i]
                break
    return cortes, col


@numba.njit(cache=True)
def barajadas_orden_nb(vals, cc_canon, cg, semillas, usar_grupos, usar_colores, M, lnR, lnm, off, tol, min_tot, piso,
                       sin_motivo, usar_motivo):
    """Nulo (iii), N1-30a: los grupos cambian de orden con sus cuerdas (mismo barajado que `SplitMix64.barajar` sobre
    0..G−1, como `nulos.BarajarOrdenDeGrupos`). Con menos de 2 grupos, N1-01 con la misma semilla (como `nulos.py`)."""
    B = len(semillas)
    out_d = np.empty(B)
    out_i = np.empty(B)
    G = len(cg) - 1
    n = len(vals)
    idx = np.flatnonzero(~np.isnan(vals))
    base = vals[idx].copy()
    nada_c = np.array([0, n], dtype=np.int64)
    nada_col = np.full(1, -1, dtype=np.int64)
    for b in range(B):
        if G < 2:
            v = vals.copy()
            w = base.copy()
            barajar_nb(w, semillas[b])
            for t in range(len(idx)):
                v[idx[t]] = w[t]
            c = cc_canon.copy()
            nc = cg.copy()
        else:
            orden = np.arange(G)
            barajar_nb(orden, semillas[b])
            v, c, nc = _permutar_grupos(vals, cc_canon, cg, orden)
        if usar_colores:
            ccort, colc = _rachas_de_color(c)
        else:
            ccort, colc = nada_c, nada_col
        if not usar_grupos:
            nc = nada_c
        F._T_dos_sentidos(v, nc, ccort, colc, M, lnR, lnm, off, tol, min_tot, piso, sin_motivo, usar_motivo, out_d,
                          out_i, b)
    return out_d, out_i


@registrar_detector
class FormatoLibre(F.FormatoLocal):
    """VF-02: el núcleo de VF-01 sin filtro de largos ni motivos, con un tercer nulo (orden de los grupos)."""
    nombre = "formato_libre"
    idea_id = "VF-02"
    ideas = ("VF-02",)
    compuerta = "ninguna"          # exploratorio y posterior
    PARAMETROS = {"tolerancia_largo": TOLERANCIA_LIBRE, "min_tramos_con_total": 4, "piso_log": 0.5, "sin_motivo": 1.0,
                  "lecturas": ["grupos", "colores"], "usar_motivo": False}

    def validar(self) -> None:
        super().validar()
        if int(self.parametros["tolerancia_largo"]) != TOLERANCIA_LIBRE or bool(self.parametros["usar_motivo"]):
            raise ErrorParametros("VF-02 no tiene filtro de largos ni motivos (son lo que la distingue de VF-01)")

    def puntuar_barajadas(self, quipu: Quipu, plantilla: Plantilla | None, semillas: np.ndarray,
                          nulo: str | None = None, semillas_colores: np.ndarray | None = None) -> np.ndarray:
        nulo = nulo or nulos.NULO_BASE
        if nulo not in NULOS_VF02:
            raise ErrorParametros(f"VF-02 solo admite los nulos {NULOS_VF02}")
        if nulo != NULO_ORDEN:
            return super().puntuar_barajadas(quipu, plantilla, semillas, nulo, semillas_colores)
        B = len(semillas)
        if not self.evaluable(quipu):
            return np.full((B, 2), np.nan)
        lect = self.parametros["lecturas"]
        vals = np.asarray(quipu.valor, dtype=np.float64)
        cc = np.asarray(quipu.color_canon, dtype=np.int64)
        cg = F.cortes_grupos(quipu)
        od, oi = barajadas_orden_nb(vals, cc, cg, np.asarray(semillas, dtype=np.uint64), "grupos" in lect,
                                    "colores" in lect, *self._args())
        return np.column_stack([od, oi])


def T_real(det: FormatoLibre, q: Quipu) -> float:
    return F.T_real(det, q)


def p_besag_clifford(det: FormatoLibre, q: Quipu, nulo: str, semilla: int, h: int = 10, B_max: int = 10000,
                     trozo: int = 250) -> tuple[float, int, int, float]:
    """El mismo cálculo de VF-01 (`formato.p_besag_clifford`), que ya acepta cualquier nulo del detector."""
    return F.p_besag_clifford(det, q, nulo, semilla, h, B_max, trozo)
