"""Detectores de bordes (oleada O3): N1-23 (bordes de color), N1-24 (bordes de grupo) y N3-04 (bordes de color o de grupo).

**Hipótesis (una frase):** en la ficha QU10001 los seis bordes de los bloques de suma caen en un cambio de color, y los grupos
físicos que publicó la web oficial (1–2 | 3–6 | 7–12 | 13–21 | …) coinciden con los bloques. Un quipu de la misma contabilidad
debería tener, en los bordes del tramo que suma, más cambios de color o de grupo que en cualquier otro lugar.

**Son detectores auxiliares, no principales.** No buscan el tramo: **lo elige la cadena de sumas** (N3-01, la ficha entera con
`hueco_entre_bloques` = 2) mirando solo los valores, sin ver el color ni los grupos. Después miden cuántos de los bordes
distintos de los bloques encontrados (error ≤ 10 % del objetivo) caen en un cambio de color o de grupo.

**Fórmula (v2, la que se usa).** Con m bordes distintos de los bloques encontrados (sin contar los extremos del quipu, que son frontera
siempre) y h aciertos, e i fronteras **interiores** de esos mismos bloques (entre sus cuerdas) con c cambios, T es la diferencia entre
dos proporciones, la de los bordes y la del interior, en unidades de su error típico:

    T = (h/m − c/i) / √( p̂(1 − p̂)(1/m + 1/i) ),   p̂ = (h + c)/(m + i)      (0 si m < `min_bordes`, i < 2 o p̂ ∈ {0, 1})

El interior de los propios bloques es el control: el modelo dice que el color (o el grupo) cambia en los bordes más que dentro de un
bloque. Así cada quipu se compara consigo mismo **en el mismo tramo**, y un quipu muy colorido (la mitad de las vecinas ya cambia de
color) no «acierta bordes por casualidad». Es la corrección que pide la ficha de N3-04 («se corrige por la tasa de cambio de ese mismo
quipu»), hecha **local**. La primera versión (v1, `estadistico: global`) usaba como control la tasa de cambio del quipu entero,
p₀: (h − m·p₀)/√(m·p₀(1 − p₀)). La revisión independiente (Opus) mostró que en la variante sin señal quedaba una correlación de −0,71 entre
T y la tasa del anfitrión (el tramo plantado tiene una tasa fija y el resto del quipu, la suya), que el AUC ≈ 0,5 esconde porque los
signos se cancelan. v1 queda disponible para comparar. Si el canal no varía en todo el quipu (p₀ = 0 o 1) el quipu no es evaluable.

**Qué baraja el nulo (`nulo_barajadas`).**
  * `valores` (por defecto): N1-01. Baraja los valores, **vuelve a elegir la cadena** en cada barajada y mide de nuevo. Pregunta:
    «¿cuánto acierta un tramo que suma por azar?».
  * `rotar_colores` (N1-28), `barajar_colores` (N1-26), `ushuffle` (N1-29, conserva los pares de colores vecinos; oleada O7) y `rotar_grupos`: dejan la cadena fija y mueven solo la secuencia de
    color o los bordes de grupo. Pregunta: «dado el tramo que suma, ¿el color cae en sus bordes más que al azar?». La cadena
    se elige solo con los valores, así que no hay doble uso de los datos.

**Cómo podría engañarnos.** (1) En los plantados `homologo` el color y el grupo cambian en los bordes **por construcción**
(`p_borde` = 0,8, `p_grupo` = 0,5): el AUC sale alto por el supuesto del generador, no por el corpus. Por eso se mide también en
la variante sin señal (`p_borde` = 0,5, `p_grupo` = 0), donde debe dar AUC ≈ 0,5. (2) Con `rotar_colores` el valor p mínimo es 1/n.
(3) `barajar_colores` rompe las bandas y da valores p demasiado chicos en quipus muy bandeados. (4) Si la cadena no encuentra
nada, el puntaje es 0 y el detector no aporta: **no es un detector de existencia del modelo, sino de apoyo** de CB-01.

NV-06: `regla_color` = `estricta` (el compuesto tal cual: `W:KB` ≠ `KB:W`) o `sin_orden` (mismos componentes en cualquier orden).
En el corpus oficial solo cambian 9 de 37.526 fronteras entre las dos reglas.
"""
from __future__ import annotations

import numpy as np

from .. import nucleo, nulos_color
from ..aleatorio import SplitMix64
from ..datos import Quipu
from ..plantillas import Plantilla
from . import ErrorParametros, Resultado, registrar_detector
from .cadena import KMAX, CadenaConHuecos

NULOS_ADMITIDOS = ("valores", "rotar_colores", "barajar_colores", "rotar_grupos", "ushuffle")
CANALES = ("color", "grupo", "union")
REGLAS_COLOR = ("estricta", "sin_orden")


def estadistico(m, h, i=None, c=None, min_bordes: int = 2, p0: float | None = None, min_interior: int = 2):
    """v2 (contraste borde/interior): T = (h/m − c/i)/√(p̂(1−p̂)(1/m+1/i)); 0 si faltan bordes o interior o si p̂ es 0 o 1.
    v1 (`p0` dado, sin `i` ni `c`): T = (h − m·p₀)/√(m·p₀(1−p₀)). Acepta números o arreglos."""
    m = np.asarray(m, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    if p0 is not None:
        if not 0.0 < p0 < 1.0:
            t = np.zeros(np.broadcast(m, h).shape)
        else:
            t = np.where(m >= min_bordes, (h - m * p0) / np.sqrt(np.maximum(m, 1.0) * p0 * (1.0 - p0)), 0.0)
        return t if t.ndim else float(t)
    i = np.asarray(i, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    pool = (h + c) / np.maximum(m + i, 1.0)
    den = np.sqrt(pool * (1.0 - pool) * (1.0 / np.maximum(m, 1.0) + 1.0 / np.maximum(i, 1.0)))
    ok = (m >= min_bordes) & (i >= min_interior) & (pool > 0.0) & (pool < 1.0) & (den > 0)
    t = np.where(ok, (h / np.maximum(m, 1.0) - c / np.maximum(i, 1.0)) / np.where(den > 0, den, 1.0), 0.0)
    return t if t.ndim else float(t)


def tasa_interior(fr: np.ndarray) -> float:
    """p₀: la fracción de fronteras interiores (sin los extremos) que tienen cambio."""
    n = len(fr) - 1
    return float(fr[1:n].mean()) if n > 1 else float("nan")


class _BordesBase(CadenaConHuecos):
    """Cadena de la ficha entera (N3-01) y conteo de los bordes de sus bloques sobre un canal."""
    canal = "color"
    # La cadena se elige solo con los valores: los parámetros `exigir_borde_*` de la cadena no existen aquí.
    PARAMETROS = {**{k: v for k, v in CadenaConHuecos.PARAMETROS.items() if not k.startswith("exigir_borde")},
                  "nulo_barajadas": "valores", "regla_color": "estricta", "min_bordes": 2, "estadistico": "contraste"}

    def validar(self) -> None:
        super().validar()
        p = self.parametros
        if p["nulo_barajadas"] not in NULOS_ADMITIDOS:
            raise ErrorParametros(f"nulo_barajadas debe ser uno de {NULOS_ADMITIDOS}")
        if p["regla_color"] not in REGLAS_COLOR:
            raise ErrorParametros(f"regla_color debe ser uno de {REGLAS_COLOR} (NV-06)")
        if p["estadistico"] not in ("contraste", "global"):
            raise ErrorParametros("estadistico: «contraste» (v2, borde contra interior) o «global» (v1, tasa del quipu entero)")
        if int(p["min_bordes"]) < 1:
            raise ErrorParametros("min_bordes ≥ 1")
        if p["nulo_barajadas"] == "rotar_grupos" and self.canal == "color":
            raise ErrorParametros("rotar_grupos no mueve el color: no sirve para este detector")
        if p["nulo_barajadas"] in ("rotar_colores", "barajar_colores", "ushuffle") and self.canal == "grupo":
            raise ErrorParametros("los nulos de color no mueven los grupos: no sirven para N1-24")

    # -- canales ------------------------------------------------------------------------------------------
    def _fr_color(self, q: Quipu) -> np.ndarray:
        if self.parametros["regla_color"] == "sin_orden":
            return q.extra.get("frontera_color_simetrico", q.frontera_color)   # los plantados no llevan compuestos al revés
        return q.frontera_color

    def _p0(self, q: Quipu) -> float:
        fc, fg = self._fr_color(q), q.frontera_grupo
        if self.canal == "color":
            return tasa_interior(fc)
        if self.canal == "grupo":
            return tasa_interior(fg)
        return tasa_interior(fc | fg)

    def evaluable(self, quipu: Quipu) -> bool:
        if not super().evaluable(quipu) or quipu.n < 4:
            return False
        p0 = self._p0(quipu)
        return 0.0 < p0 < 1.0

    def _columna(self) -> int:
        return {"color": 1, "grupo": 2, "union": 3}[self.canal]

    def _T(self, cuenta, p0: float):
        """T con los conteos (…, 8) de `contar_bordes_nb` (un solo caso o una matriz); usa el estadístico elegido."""
        cuenta = np.asarray(cuenta)
        col, minb = self._columna(), int(self.parametros["min_bordes"])
        m, h = cuenta[..., 0], cuenta[..., col]
        if self.parametros["estadistico"] == "global":
            return estadistico(m, h, min_bordes=minb, p0=p0)
        return estadistico(m, h, cuenta[..., 4], cuenta[..., 4 + col], min_bordes=minb)

    # -- la cadena (solo con los valores) ---------------------------------------------------------------
    def _mejor_cadena(self, q: Quipu, plantilla: Plantilla, rev: bool):
        """Mejor cadena de sumas en el sentido pedido: (T, desde, hasta, errb, nombre). Sin restricción de bordes."""
        n = q.n
        v = q.valor[::-1] if rev else q.valor
        lo = q.vmin[::-1] if rev else q.vmin
        hi = q.vmax[::-1] if rev else q.vmax
        vacio = np.isnan(v)
        xmin = np.where(vacio, lo, v)
        xmax = np.where(vacio, hi, v)
        pmin, pmax, pn = nucleo.prefijos_nb(xmin, xmax, vacio)
        todo = np.ones(n + 1, dtype=bool)
        L, modo, pct, cvac = self._args()
        nombres, objs, huecos, ks = self._cadenas(plantilla)
        mejor = (-np.inf, None)
        for c in range(len(nombres)):
            K = int(ks[c])
            d = np.empty(KMAX, dtype=np.int64)
            h = np.empty(KMAX, dtype=np.int64)
            e = np.empty(KMAX)
            t = nucleo.mejor_cadena_nb(pmin, pmax, pn, todo, objs[c, :K], huecos[c, :K], L, modo, pct, cvac, True, d, h, e)
            if t > mejor[0]:
                mejor = (t, (d[:K].copy(), h[:K].copy(), e[:K].copy(), nombres[c], objs[c, :K].copy()))
        return mejor[0], *mejor[1]

    def _conteo(self, desde, hasta, errb, fc, fg) -> np.ndarray:
        out = np.empty(8, dtype=np.int64)
        nucleo.contar_bordes_nb(desde, hasta, errb, len(desde), float(self.parametros["umbral_encontrado"]), fc, fg, out)
        return out

    # -- el puntaje real ---------------------------------------------------------------------------------
    def puntuar(self, quipu: Quipu, plantilla: Plantilla, direccion: str = "directa") -> Resultado:
        if direccion not in ("directa", "invertida"):
            raise ValueError(f"dirección desconocida: {direccion}")
        if not self.evaluable(quipu):
            return Resultado(None, [], False, False, 0, direccion)
        n = quipu.n
        rev = direccion == "invertida"
        tcad, desde, hasta, errb, nombre, objs = self._mejor_cadena(quipu, plantilla, rev)
        fc, fg = self._fr_color(quipu), quipu.frontera_grupo
        if rev:
            fc, fg = fc[::-1].copy(), fg[::-1].copy()
        cuenta = self._conteo(desde, hasta, errb, fc, fg)
        p0 = self._p0(quipu)
        t = float(self._T(cuenta, p0))
        evidencia = []
        for k in range(len(desde)):
            if desde[k] < 0:
                continue
            a, b = (n - 1 - int(hasta[k]), n - 1 - int(desde[k])) if rev else (int(desde[k]), int(hasta[k]))
            evidencia.append({
                "bloque": k + 1, "cadena": nombre, "desde": a, "hasta": b, "objetivo": float(objs[k]),
                "suma": float(np.nansum(quipu.valor[a:b + 1])), "error": float(errb[k]),
                "encontrado": bool(errb[k] <= float(self.parametros["umbral_encontrado"])),
                "borde_color": bool(self._fr_color(quipu)[a] and self._fr_color(quipu)[b + 1]),
                "borde_grupo": bool(quipu.frontera_grupo[a] and quipu.frontera_grupo[b + 1]),
                "borde_inicio_color": bool(self._fr_color(quipu)[a]), "borde_fin_color": bool(self._fr_color(quipu)[b + 1]),
                "borde_inicio_grupo": bool(quipu.frontera_grupo[a]), "borde_fin_grupo": bool(quipu.frontera_grupo[b + 1]),
            })
        return Resultado(puntaje=t, evidencia=evidencia, evaluable=True, exacto=False, n_vacios_en_bloques=0,
                         direccion=direccion,
                         detalle={"cadena": nombre, "T_cadena": float(tcad), "bordes": int(cuenta[0]),
                                  "aciertos": int(cuenta[self._columna()]), "interior": int(cuenta[4]),
                                  "cambios_interior": int(cuenta[4 + self._columna()]), "p0": p0, "canal": self.canal})

    # -- las barajadas -------------------------------------------------------------------------------------
    def puntuar_barajadas(self, quipu: Quipu, plantilla: Plantilla, semillas: np.ndarray) -> np.ndarray:
        B = len(semillas)
        if not self.evaluable(quipu):
            return np.full((B, 2), np.nan)
        if self.parametros["nulo_barajadas"] == "valores":
            fc = self._fr_color(quipu)
            fg = quipu.frontera_grupo
            _, objs, huecos, ks = self._cadenas(plantilla)
            L, modo, pct, cvac = self._args()
            cuenta = nucleo.barajadas_bordes_nb(quipu.valor, quipu.vmin, quipu.vmax, fc, fc[::-1].copy(), fg,
                                                fg[::-1].copy(), np.asarray(semillas, dtype=np.uint64), objs, huecos, ks,
                                                L, modo, pct, cvac, float(self.parametros["umbral_encontrado"]))
            return np.asarray(self._T(cuenta, self._p0(quipu)))
        # Nulos de canal: la cadena real se queda donde está; solo se mueve el color o el grupo.
        nulo = nulos_color.NULOS_CANAL[self.parametros["nulo_barajadas"]]
        cadenas = []
        for rev in (False, True):
            _, d, h, e, _, _ = self._mejor_cadena(quipu, plantilla, rev)
            cadenas.append((d, h, e))
        out = np.empty((B, 2))
        for b in range(B):
            qn = nulo.generar(quipu, SplitMix64(int(semillas[b])))
            fc, fg = self._fr_color(qn), qn.frontera_grupo
            p0 = self._p0(qn)
            for s, rev in enumerate((False, True)):
                d, h, e = cadenas[s]
                f1, f2 = (fc[::-1].copy(), fg[::-1].copy()) if rev else (fc, fg)
                c = self._conteo(d, h, e, f1, f2)
                out[b, s] = float(self._T(c, p0)) if (0.0 < p0 < 1.0 or self.parametros["estadistico"] == "contraste") else np.nan
        return out


@registrar_detector
class BordesColor(_BordesBase):
    """N1-23: los bordes de los bloques de suma caen en cambios de color."""
    nombre = "bordes_color"
    idea_id = "N1-23"
    ideas = ("N1-23",)
    canal = "color"
    compuerta = "auxiliar"


@registrar_detector
class BordesGrupo(_BordesBase):
    """N1-24: los bordes de los bloques de suma caen en cambios de grupo físico (el espacio entre grupos)."""
    nombre = "bordes_grupo"
    idea_id = "N1-24"
    ideas = ("N1-24",)
    canal = "grupo"
    compuerta = "auxiliar"


@registrar_detector
class BordesBloqueColor(_BordesBase):
    """N3-04: los bordes de los bloques caen en un cambio de color **o** de grupo, corregido por la tasa de cambio de ese mismo
    quipu (la mitad de las vecinas ya cambia de color, así que un borde «acierta» por casualidad a menudo)."""
    nombre = "bordes_bloque_color"
    idea_id = "N3-04"
    ideas = ("N3-04",)
    canal = "union"
    compuerta = "auxiliar"
