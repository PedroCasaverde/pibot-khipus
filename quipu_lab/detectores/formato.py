"""Detector VF-01 «variantes del formato local» (posterior y exploratorio; preregistro propio).

**Por qué existe.** Alejo Rojas, autor del modelo, dijo el 28-nov-2026 que no hay que esperar un quipu con los valores del
modelo, sino **variantes del sistema**, y que «no deberíamos pensar en valores absolutos». También dijo que las 6
categorías locales van siempre en el mismo orden y que el **espaciado** es el criterio general: 6 grupos separados, o dos
colores alternados. CB-01 busca sumas cercanas a 800, 700, 580 y 500; VF-01 busca la **forma** de la parte local, a
cualquier escala. Reglas fijadas antes de correrlo: `especificaciones/preregistro-variantes-formato.yaml`.

**El formato (ficha QU10001, cuerdas 7 a 21).** Seis tramos seguidos de 4, 2, 1, 4, 1 y 3 cuerdas (extractores, tejedores,
pastores, productores, cazadores y artesanos), con totales proporcionales a 360 : 440 : 240 : 180 : 40 : 120.

**Fórmula (una lámina).**
  1. *Tramos.* Dos lecturas: los grupos físicos del quipu, o sus rachas de color.
  2. *Estructura (filtro).* Un segmento son 6 tramos seguidos con |L_k − M_k| ≤ 1 cuerdas. En la lectura por colores, además,
     dos colores alternados A B A B A B.
  3. *Proporciones, sin escala.* d_k = ln(total del tramo k) − ln(total del modelo k). Si el quipu es el modelo multiplicado
     por cualquier número, todos los d_k son iguales. D_prop = desviación típica de los d_k (un tramo con una cuerda sin
     valor no tiene total: falta, nunca vale 0; hacen falta 4 totales).
  4. *Motivos internos.* En los tramos con el largo exacto del modelo (2 a 1 de los extractores, 10 a 1 de los tejedores,
     iguales de los artesanos y productores), la misma idea cuerda por cuerda: D_motivo. Si no hay ninguno, D_motivo = 1.
  5. S = −(D_prop + D_motivo) por segmento; T = el mejor segmento del quipu (las dos lecturas, los dos sentidos).
     T = 0 es una copia perfecta a cualquier escala; sin ningún segmento, T = −10.

**Qué barajan los nulos.** (i) `barajar_valores_vacios_fijos` (N1-01): los valores entre las cuerdas con valor, con los vacíos,
los grupos y los colores fijos; pone a prueba las proporciones. (ii) `barajar_largos_de_tramo`: los largos de los grupos y de
las rachas de color cambian de orden, los valores se quedan en su cuerda; pone a prueba la estructura. La búsqueda completa
se repite en cada barajada. El p de VF-01 es el máximo de los dos (hay que ganarle a los dos).

**Cómo podría engañarnos.** (1) Los quipus con muchos grupos chicos (mediana del corpus: 4 cuerdas por grupo) tienen muchas
ventanas que pasan el filtro de largos; eso lo controla el nulo (ii). (2) Un segmento con pocos totales conocidos se ajusta
más fácil; la desviación típica con ddof = 1 y el mínimo de 4 totales lo frenan, y el nulo usa la misma regla. (3) El término
de motivos premia los tramos de valores parecidos entre sí (los grupos reales suelen serlo) y el nulo (i) rompe ese parecido:
un quipu con los largos del formato y grupos homogéneos puede ganarle al nulo (i) con proporciones al azar (revisión
independiente, 28-nov). Por eso se reporta también la versión sin motivos (`usar_motivo: false`), como sensibilidad declarada.
(4) El color de un plantado es de otro alfabeto que el del anfitrión; la revisión comprobó que no ayuda, porque los cortes de
la parte local salen de la propia ficha. (5) En un quipu con pocos grupos el nulo (ii) tiene pocas permutaciones y el p no
baja del piso (con 6 grupos, ≈ 0,004 aunque la copia sea perfecta). (6) No usa la parte estatal (pares iguales y el 500 + 500
final). (7) Un segmento con S ≤ −10 cuenta como «sin segmento» (T = −10); con valores de nudos no llega a pasar.
"""
from __future__ import annotations

import math

import numba
import numpy as np

from .. import nulos, rutas
from ..aleatorio import barajar_nb
from ..datos import Quipu
from ..plantillas import Plantilla
from . import Detector, ErrorParametros, Resultado, registrar_detector

CATEGORIAS = ("extractores", "tejedores", "pastores", "productores", "cazadores", "artesanos")
# Ficha QU10001, cuerdas 7 a 21 (recursos/huanuco-QU10001.csv); la prueba comprueba que coinciden con `plantillas`.
CUERDAS_MODELO = ((120, 60, 120, 60), (400, 40), (240,), (40, 40, 40, 60), (40,), (40, 40, 40))
LARGOS_MODELO = tuple(len(c) for c in CUERDAS_MODELO)            # (4, 2, 1, 4, 1, 3)
TOTALES_MODELO = tuple(sum(c) for c in CUERDAS_MODELO)           # (360, 440, 240, 180, 40, 120)
LECTURAS = ("grupos", "colores")
NULOS_VF = ("barajar_valores_vacios_fijos", "barajar_largos_de_tramo")
SIN_SEGMENTO = -10.0

_M = np.array(LARGOS_MODELO, dtype=np.int64)
_LNR = np.log(np.array(TOTALES_MODELO, dtype=np.float64))
_LNM = np.log(np.array([v for c in CUERDAS_MODELO for v in c], dtype=np.float64))
_OFF = np.concatenate([[0], np.cumsum(_M)]).astype(np.int64)


# ---------------------------------------------------------------------------------------------------------
# Tramos de cada lectura
# ---------------------------------------------------------------------------------------------------------

def cortes_grupos(q: Quipu) -> np.ndarray:
    """Inicios de los grupos físicos más el final n (los mismos tramos que usan los nulos por grupos)."""
    ini, _ = nulos.segmentos_de_grupo(q)
    return np.concatenate([ini, [q.n]]).astype(np.int64)


def cortes_colores(q: Quipu) -> tuple[np.ndarray, np.ndarray]:
    """Inicios de las rachas de color (cortes en `frontera_color`) más el final n, y el color de cada racha (el de su primera
    cuerda con color conocido; −1 si ninguna lo tiene)."""
    n = q.n
    cortes = np.concatenate([[0], np.flatnonzero(q.frontera_color[1:n]) + 1, [n]]).astype(np.int64)
    col = np.full(len(cortes) - 1, -1, dtype=np.int64)
    cc = np.asarray(q.color_canon)
    for t in range(len(cortes) - 1):
        conocidos = cc[cortes[t]:cortes[t + 1]]
        conocidos = conocidos[conocidos >= 0]
        if len(conocidos):
            col[t] = int(conocidos[0])
    return cortes, col


def invertir_cortes(cortes: np.ndarray, n: int) -> np.ndarray:
    return (n - cortes[::-1]).astype(np.int64)


# ---------------------------------------------------------------------------------------------------------
# Núcleo (numba): el mejor segmento de una lectura en un sentido
# ---------------------------------------------------------------------------------------------------------

@numba.njit(cache=True)
def mejor_segmento_nb(vals, cortes, col, usar_color, M, lnR, lnm, off, tol, min_tot, piso, sin_motivo, usar_motivo):
    """Devuelve (S del mejor segmento, índice de su primer tramo); (SIN_SEGMENTO, −1) si ninguno pasa la estructura.

    `vals` lleva NaN en los vacíos. `cortes` son los inicios de los tramos más el final. `col` es el color de cada tramo
    (solo se mira si `usar_color`)."""
    K = len(cortes) - 1
    mejor = -10.0
    jmejor = -1
    d = np.empty(6)
    for j in range(K - 5):
        ok = True
        for k in range(6):
            L = cortes[j + k + 1] - cortes[j + k]
            if abs(L - M[k]) > tol:
                ok = False
                break
        if not ok:
            continue
        if usar_color:
            a = col[j]
            b = col[j + 1]
            if a < 0 or b < 0 or a == b:
                continue
            if col[j + 2] != a or col[j + 4] != a or col[j + 3] != b or col[j + 5] != b:
                continue
        # proporciones entre tramos
        nk = 0
        for k in range(6):
            t = 0.0
            falta = False
            for i in range(cortes[j + k], cortes[j + k + 1]):
                v = vals[i]
                if np.isnan(v):
                    falta = True
                    break
                t += v
            if not falta:
                d[nk] = math.log(max(t, piso)) - lnR[k]
                nk += 1
        if nk < min_tot:
            continue
        media = 0.0
        for k in range(nk):
            media += d[k]
        media /= nk
        ss = 0.0
        for k in range(nk):
            ss += (d[k] - media) ** 2
        dprop = math.sqrt(ss / (nk - 1))
        # motivos internos: tramos con el largo exacto del modelo, de 2 o más cuerdas y sin vacíos
        ssm = 0.0
        gl = 0
        for k in range(6):
            a0 = cortes[j + k]
            L = cortes[j + k + 1] - a0
            if L != M[k] or L < 2:
                continue
            falta = False
            for i in range(L):
                if np.isnan(vals[a0 + i]):
                    falta = True
                    break
            if falta:
                continue
            me = 0.0
            for i in range(L):
                me += math.log(max(vals[a0 + i], piso)) - lnm[off[k] + i]
            me /= L
            for i in range(L):
                ssm += (math.log(max(vals[a0 + i], piso)) - lnm[off[k] + i] - me) ** 2
            gl += L - 1
        if not usar_motivo:
            dmot = 0.0
        else:
            dmot = math.sqrt(ssm / gl) if gl > 0 else sin_motivo
        s = -(dprop + dmot)
        if s > mejor:
            mejor = s
            jmejor = j
    return mejor, jmejor


@numba.njit(cache=True)
def _cortes_de_largos(largos):
    c = np.empty(len(largos) + 1, dtype=np.int64)
    c[0] = 0
    for i in range(len(largos)):
        c[i + 1] = c[i] + largos[i]
    return c


@numba.njit(cache=True)
def _invertir(cortes, n):
    K = len(cortes)
    out = np.empty(K, dtype=np.int64)
    for i in range(K):
        out[i] = n - cortes[K - 1 - i]
    return out


@numba.njit(cache=True)
def _T_dos_sentidos(vals, cg, cc, colc, M, lnR, lnm, off, tol, min_tot, piso, sin_motivo, usar_motivo, out_d, out_i, b):
    """T en los dos sentidos (máximo de las dos lecturas) para una barajada; escribe en out_d[b] y out_i[b]."""
    n = len(vals)
    vr = vals[::-1].copy()
    nada = np.zeros(1, dtype=np.int64)
    sg, _ = mejor_segmento_nb(vals, cg, nada, False, M, lnR, lnm, off, tol, min_tot, piso, sin_motivo, usar_motivo)
    sc, _ = mejor_segmento_nb(vals, cc, colc, True, M, lnR, lnm, off, tol, min_tot, piso, sin_motivo, usar_motivo)
    out_d[b] = max(sg, sc)
    cgr = _invertir(cg, n)
    ccr = _invertir(cc, n)
    colr = colc[::-1].copy()
    sg, _ = mejor_segmento_nb(vr, cgr, nada, False, M, lnR, lnm, off, tol, min_tot, piso, sin_motivo, usar_motivo)
    sc, _ = mejor_segmento_nb(vr, ccr, colr, True, M, lnR, lnm, off, tol, min_tot, piso, sin_motivo, usar_motivo)
    out_i[b] = max(sg, sc)


@numba.njit(cache=True)
def barajadas_valores_nb(vals, cg, cc, colc, semillas, M, lnR, lnm, off, tol, min_tot, piso, sin_motivo, usar_motivo):
    """Nulo (i), N1-01: los valores se permutan entre las cuerdas con valor (mismo barajado que `SplitMix64.barajar`)."""
    B = len(semillas)
    out_d = np.empty(B)
    out_i = np.empty(B)
    idx = np.flatnonzero(~np.isnan(vals))
    base = vals[idx].copy()
    v = vals.copy()
    for b in range(B):
        w = base.copy()
        barajar_nb(w, semillas[b])
        for t in range(len(idx)):
            v[idx[t]] = w[t]
        _T_dos_sentidos(v, cg, cc, colc, M, lnR, lnm, off, tol, min_tot, piso, sin_motivo, usar_motivo, out_d, out_i, b)
    return out_d, out_i


@numba.njit(cache=True)
def barajadas_largos_nb(vals, cg, cc, colc, semillas_g, semillas_c, M, lnR, lnm, off, tol, min_tot, piso, sin_motivo,
                        usar_motivo):
    """Nulo (ii): los largos de los grupos y de las rachas de color cambian de orden (la secuencia de colores de las rachas
    queda en su orden); los valores no se mueven."""
    B = len(semillas_g)
    out_d = np.empty(B)
    out_i = np.empty(B)
    lg0 = np.diff(cg)
    lc0 = np.diff(cc)
    for b in range(B):
        lg = lg0.copy()
        barajar_nb(lg, semillas_g[b])
        lc = lc0.copy()
        barajar_nb(lc, semillas_c[b])
        _T_dos_sentidos(vals, _cortes_de_largos(lg), _cortes_de_largos(lc), colc, M, lnR, lnm, off, tol, min_tot, piso,
                        sin_motivo, usar_motivo, out_d, out_i, b)
    return out_d, out_i


# ---------------------------------------------------------------------------------------------------------
# El detector
# ---------------------------------------------------------------------------------------------------------

@registrar_detector
class FormatoLocal(Detector):
    """VF-01. La plantilla no se usa: el formato sale de la ficha QU10001 (cuerdas 7 a 21), fijo en este módulo."""
    nombre = "formato_local"
    idea_id = "VF-01"
    ideas = ("VF-01",)
    compuerta = "ninguna"          # exploratorio y posterior: no tiene compuerta de calibración del motor
    # `usar_motivo` = False es la sensibilidad declarada después de la revisión independiente (S = −D_prop)
    PARAMETROS = {"tolerancia_largo": 1, "min_tramos_con_total": 4, "piso_log": 0.5, "sin_motivo": 1.0,
                  "lecturas": ["grupos", "colores"], "usar_motivo": True}

    def validar(self) -> None:
        p = self.parametros
        if int(p["tolerancia_largo"]) < 0:
            raise ErrorParametros("tolerancia_largo ≥ 0")
        if not 2 <= int(p["min_tramos_con_total"]) <= 6:
            raise ErrorParametros("min_tramos_con_total entre 2 y 6")
        if float(p["piso_log"]) <= 0:
            raise ErrorParametros("piso_log > 0")
        if not p["lecturas"] or any(x not in LECTURAS for x in p["lecturas"]):
            raise ErrorParametros(f"lecturas: una o las dos de {LECTURAS}")

    # -- piezas --------------------------------------------------------------------------------------------
    def _args(self):
        p = self.parametros
        return (_M, _LNR, _LNM, _OFF, int(p["tolerancia_largo"]), int(p["min_tramos_con_total"]), float(p["piso_log"]),
                float(p["sin_motivo"]), bool(p["usar_motivo"]))

    def _tramos(self, q: Quipu):
        """(cortes de grupos, cortes de colores, color de cada racha). Una lectura apagada queda sin tramos."""
        lect = self.parametros["lecturas"]
        cg = cortes_grupos(q) if "grupos" in lect else np.array([0, q.n], dtype=np.int64)
        if "colores" in lect:
            cc, colc = cortes_colores(q)
        else:
            cc, colc = np.array([0, q.n], dtype=np.int64), np.full(1, -1, dtype=np.int64)
        return cg, cc, colc

    def evaluable(self, quipu: Quipu) -> bool:
        if quipu.n < 6 or np.all(np.isnan(quipu.valor)):
            return False
        cg, cc, _ = self._tramos(quipu)
        return len(cg) - 1 >= 6 or len(cc) - 1 >= 6

    def segmento(self, q: Quipu, lectura: str, direccion: str) -> tuple[float, int, np.ndarray, np.ndarray, np.ndarray]:
        """(S, índice del primer tramo, valores leídos, cortes leídos, colores leídos) en una lectura y un sentido."""
        cg, cc, colc = self._tramos(q)
        vals = np.asarray(q.valor, dtype=np.float64)
        if lectura == "grupos":
            cortes, col, usar = cg, np.zeros(1, dtype=np.int64), False
        else:
            cortes, col, usar = cc, colc, True
        if direccion == "invertida":
            vals, cortes, col = vals[::-1].copy(), invertir_cortes(cortes, q.n), (col[::-1].copy() if usar else col)
        s, j = mejor_segmento_nb(vals, cortes, col, usar, *self._args())
        return float(s), int(j), vals, cortes, col

    def puntuar(self, quipu: Quipu, plantilla: Plantilla | None = None, direccion: str = "directa") -> Resultado:
        if direccion not in ("directa", "invertida"):
            raise ValueError(f"dirección desconocida: {direccion}")
        if not self.evaluable(quipu):
            return Resultado(None, [], False, False, 0, direccion)
        mejor = None
        for lectura in self.parametros["lecturas"]:
            s, j, vals, cortes, col = self.segmento(quipu, lectura, direccion)
            if mejor is None or s > mejor[0]:
                mejor = (s, j, lectura, vals, cortes, col)
        s, j, lectura, vals, cortes, col = mejor
        if j < 0:
            return Resultado(SIN_SEGMENTO, [], True, False, 0, direccion, detalle={"lectura": None})
        ev, det = self._evidencia(quipu, s, j, lectura, direccion, vals, cortes, col)
        return Resultado(puntaje=s, evidencia=ev, evaluable=True, exacto=bool(s > -1e-9),
                         n_vacios_en_bloques=int(det["vacios"]), direccion=direccion, detalle=det)

    def _evidencia(self, q, s, j, lectura, direccion, vals, cortes, col):
        n = q.n
        piso = float(self.parametros["piso_log"])
        ev = []
        totales, d = [], []
        vacios = 0
        for k in range(6):
            a, b = int(cortes[j + k]), int(cortes[j + k + 1])
            seg = vals[a:b]
            nv = int(np.isnan(seg).sum())
            vacios += nv
            tot = None if nv else float(seg.sum())
            totales.append(tot)
            if tot is not None:
                d.append(math.log(max(tot, piso)) - math.log(TOTALES_MODELO[k]))
            desde, hasta = (a, b - 1) if direccion == "directa" else (n - b, n - 1 - a)
            ev.append({"bloque": k + 1, "cadena": "formato_local", "categoria": CATEGORIAS[k], "desde": desde,
                       "hasta": hasta, "largo": b - a, "largo_modelo": LARGOS_MODELO[k],
                       "objetivo": float(TOTALES_MODELO[k]), "suma": tot, "n_vacios": nv,
                       "valores": [None if np.isnan(x) else float(x) for x in seg],
                       "color": (int(col[j + k]) if lectura == "colores" else None)})
        conocidos = [t for t in totales if t is not None]
        escala = float(np.exp(np.mean(d))) if d else float("nan")
        # proporciones normalizadas (solo con los tramos con total) frente a las del modelo en los mismos tramos
        idx = [k for k in range(6) if totales[k] is not None]
        suma_q = sum(conocidos)
        suma_m = sum(TOTALES_MODELO[k] for k in idx)
        for k in range(6):
            ev[k]["proporcion"] = (totales[k] / suma_q) if (totales[k] is not None and suma_q > 0) else None
            ev[k]["proporcion_modelo"] = (TOTALES_MODELO[k] / suma_m) if totales[k] is not None else None
        # bordes de grupo y de color en los 7 cortes del segmento (en el orden del quipu original)
        bordes = []
        for k in range(7):
            c = int(cortes[j + k])
            kk = c if direccion == "directa" else n - c
            bordes.append({"corte": kk, "grupo": bool(q.frontera_grupo[kk]), "color": bool(q.frontera_color[kk])})
        dprop = float(np.std(d, ddof=1)) if len(d) >= 2 else float("nan")
        det = {"lectura": lectura, "sentido": direccion, "D_prop": dprop, "D_motivo": float(-s - dprop),
               "escala_estimada": escala, "totales": totales, "largos": [e["largo"] for e in ev],
               "bordes": bordes, "vacios": vacios,
               "fronteras_de_grupo_dentro": int(sum(q.frontera_grupo[min(ev[0]["desde"], ev[-1]["desde"]) + 1:
                                                              max(ev[0]["hasta"], ev[-1]["hasta"]) + 1]))}
        return ev, det

    # -- barajadas ------------------------------------------------------------------------------------------
    def puntuar_barajadas(self, quipu: Quipu, plantilla: Plantilla | None, semillas: np.ndarray,
                          nulo: str | None = None, semillas_colores: np.ndarray | None = None) -> np.ndarray:
        """B × 2 (directa, invertida). `nulo` = N1-01 (por defecto) o `barajar_largos_de_tramo`; este último usa `semillas`
        para los grupos y `semillas_colores` (si no se dan, otras derivadas de `semillas`) para las rachas de color."""
        nulo = nulo or nulos.NULO_BASE
        if nulo not in NULOS_VF:
            raise ErrorParametros(f"VF-01 solo admite los nulos {NULOS_VF}")
        B = len(semillas)
        if not self.evaluable(quipu):
            return np.full((B, 2), np.nan)
        cg, cc, colc = self._tramos(quipu)
        vals = np.asarray(quipu.valor, dtype=np.float64)
        sem = np.asarray(semillas, dtype=np.uint64)
        if nulo == nulos.NULO_BASE:
            od, oi = barajadas_valores_nb(vals, cg, cc, colc, sem, *self._args())
        else:
            if semillas_colores is None:
                semillas_colores = np.array([rutas.semilla_para(int(s), "colores") for s in sem], dtype=np.uint64)
            od, oi = barajadas_largos_nb(vals, cg, cc, colc, sem, np.asarray(semillas_colores, dtype=np.uint64),
                                         *self._args())
        return np.column_stack([od, oi])


def T_real(det: FormatoLocal, q: Quipu) -> float:
    """T del quipu: el mejor de los dos sentidos (NaN si no es evaluable)."""
    r = [det.puntuar(q, None, d).puntaje for d in ("directa", "invertida")]
    r = [x for x in r if x is not None]
    return max(r) if r else float("nan")


def p_besag_clifford(det: FormatoLocal, q: Quipu, nulo: str, semilla: int, h: int = 10, B_max: int = 10000,
                     trozo: int = 250) -> tuple[float, int, int, float]:
    """p de un nulo con parada de Besag–Clifford: (p, barajadas hechas, excedencias, T real).

    Semillas: `rutas.semilla_barajada(semilla, '<nulo>|<unidad_id>', b)`; para las rachas de color del nulo (ii), la misma
    con `'<nulo>-colores|<unidad_id>'`."""
    t = T_real(det, q)
    if np.isnan(t):
        return 1.0, 0, 0, t
    hechas, ge = 0, 0
    while hechas < B_max:
        hasta = min(hechas + trozo, B_max)
        sem = np.array([rutas.semilla_barajada(semilla, f"{nulo}|{q.unidad_id}", b) for b in range(hechas, hasta)],
                       dtype=np.uint64)
        semc = None
        if nulo != nulos.NULO_BASE:
            semc = np.array([rutas.semilla_barajada(semilla, f"{nulo}-colores|{q.unidad_id}", b)
                             for b in range(hechas, hasta)], dtype=np.uint64)
        m = det.puntuar_barajadas(q, None, sem, nulo, semc)
        col = np.nanmax(m, axis=1)
        exced = np.cumsum(col >= t - 1e-12) + ge
        if exced[-1] >= h:
            corte = int(np.argmax(exced >= h)) + 1
            return h / (hechas + corte), hechas + corte, h, t
        ge = int(exced[-1])
        hechas = hasta
    return (ge + 1) / (B_max + 1), B_max, ge, t
