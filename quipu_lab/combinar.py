"""Combinadores (etapa 3C): juntan los puntajes ya guardados de varias ideas, sin volver a correr los detectores.

Un **combinador** recibe, para cada unidad (un quipu o un plantado), el z y el p de varias ideas y devuelve **un solo
puntaje**: más alto quiere decir «más parecido a Huánuco». Los parámetros (pesos, umbrales) se eligen solo con
plantados de entrenamiento y se miden con plantados de validación (etapa 3C, `herramientas/combinar_3c.py`); **nunca**
con el corpus real (REGLAS §6, sin fuga de información).

Convenciones comunes (las mismas en todos los combinadores, para plantados, fondo y controles por igual):

* **La primera entrada es el núcleo** (la cadena de sumas, N3-01 o N0-02, si está). Si el núcleo no es evaluable
  (z vacío), la unidad no es evaluable: sale del ranking, como en `evaluacion.puestos_plantados`.
* **Una entrada auxiliar vacía es neutra**, no cero de evidencia en contra: z = 0 (la media de su nulo), rango = 0,5,
  p = sin aporte (se reparte el peso entre las que sí tienen p). Es una decisión declarada, no un vacío tratado como
  cero por descuido: los detectores de bordes no son evaluables en cerca de la mitad de los quipus (sin cadena con
  dos bordes), y castigar eso castigaría a los quipus cortos.
* **z se corta en ±8** (`TOPE_Z`): con desviación nula casi cero, z puede salir enorme y una sola entrada mandaría.

Tipos (tabla de la etapa 3C): fusión de puntajes (`suma_z`), fusión de rangos (`rangos`, `rrf`), fusión de valores p
(`cauchy` = N1-12, que aguanta dependencia; `fisher`, que supone independencia y solo se reporta), reglas lógicas
(`regla_y`, `regla_o`) y apilamiento (`apilamiento` = CB-05, regresión logística entrenada con plantados).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

TOPE_Z = 8.0
P_MIN = 1e-15
P_MAX = 1 - 1 / 1001     # el p más alto con B = 1000 que no es 1 (una entrada con p ≈ 1 no hunde a la unidad)
DESEMPATE = 1e-6         # los empates de p (el piso 1/(B + 1)) se rompen por la media de los z, sin reordenar p distintos
K_RRF = 60.0


# ---------------------------------------------------------------------------------------------------------
# Piezas comunes
# ---------------------------------------------------------------------------------------------------------

def preparar_z(z: np.ndarray) -> np.ndarray:
    """Corta z en ±TOPE_Z (deja los vacíos como NaN)."""
    return np.clip(np.asarray(z, dtype=float), -TOPE_Z, TOPE_Z)


def percentil_contra(valores: np.ndarray, referencia: np.ndarray) -> np.ndarray:
    """Fracción de la referencia (sin vacíos) con valor ≤ cada valor; NaN → 0,5 (neutro)."""
    ref = np.sort(referencia[~np.isnan(referencia)])
    out = np.full(len(valores), 0.5)
    ok = ~np.isnan(valores)
    if len(ref):
        out[ok] = np.searchsorted(ref, valores[ok], side="right") / len(ref)
    return out


def puesto_contra(valores: np.ndarray, referencia: np.ndarray) -> np.ndarray:
    """1 + número de valores de la referencia (sin vacíos) mayores; NaN → la mitad de la referencia (neutro)."""
    ref = np.sort(referencia[~np.isnan(referencia)])
    out = np.full(len(valores), 1 + len(ref) / 2.0)
    ok = ~np.isnan(valores)
    out[ok] = 1 + len(ref) - np.searchsorted(ref, valores[ok], side="right")
    return out


def cauchy_p(P: np.ndarray, pesos: np.ndarray) -> np.ndarray:
    """Combinación de Cauchy (Liu y Xie, 2020; N1-12): T = Σ wᵢ·tan((0,5 − pᵢ)π) / Σ wᵢ, p = 0,5 − arctan(T)/π.

    Vale aunque las pruebas dependan entre sí (la cola de T sigue siendo la de una Cauchy estándar). Los p vacíos no
    aportan y su peso se reparte entre los demás; sin ningún p, el resultado es NaN."""
    P = np.clip(np.asarray(P, dtype=float), P_MIN, P_MAX)
    w = np.broadcast_to(np.asarray(pesos, dtype=float), P.shape)
    ok = ~np.isnan(P)
    wt = np.where(ok, w, 0.0)
    suma = wt.sum(axis=1)
    t = np.where(ok, np.tan((0.5 - np.where(ok, P, 0.5)) * np.pi), 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        T = (wt * t).sum(axis=1) / suma
        p = 0.5 - np.arctan(T) / np.pi
    p[suma <= 0] = np.nan
    # la cola de la Cauchy da p ≈ 0 en coma flotante: se acota para poder tomar el logaritmo
    return np.clip(p, P_MIN, 1.0)


def fisher_p(P: np.ndarray) -> np.ndarray:
    """Fisher: −2 Σ log pᵢ contra χ² con 2k grados (k = p presentes). **Supone independencia**: con detectores que
    miran la misma cadena es anticonservador; solo se reporta como comparación."""
    P = np.clip(np.asarray(P, dtype=float), P_MIN, 1.0)
    ok = ~np.isnan(P)
    x = -2.0 * np.where(ok, np.log(np.where(ok, P, 1.0)), 0.0).sum(axis=1)
    k = ok.sum(axis=1)
    p = np.where(k > 0, stats.chi2.sf(x, np.maximum(2 * k, 1)), np.nan)
    return np.clip(p, P_MIN, 1.0)


# ---------------------------------------------------------------------------------------------------------
# El combinador: una función pura de matrices (filas = unidades, columnas = entradas)
# ---------------------------------------------------------------------------------------------------------

@dataclass
class Combinacion:
    """Una combinación congelable: qué entradas, de qué tipo y con qué parámetros.

    `entradas`: ids de idea (la primera es el núcleo). `pesos`: uno por entrada auxiliar (el núcleo pesa 1).
    `umbral`: solo para `regla_y`. `coef`: solo para `apilamiento` (se llena con `entrenar_apilamiento`)."""
    metodo: str
    entradas: tuple[str, ...]
    pesos: tuple[float, ...] = ()
    umbral: float = 0.0
    coef: tuple[float, ...] = ()
    nombre: str = ""
    extra: dict = field(default_factory=dict)

    def clave(self) -> str:
        if self.nombre:
            return self.nombre
        w = ",".join(f"{x:g}" for x in self.pesos)
        u = f"|t={self.umbral:g}" if self.metodo == "regla_y" else ""
        return f"{self.metodo}[{'+'.join(self.entradas)}]" + (f"(w={w})" if w else "") + u

    def a_dict(self) -> dict:
        return {"metodo": self.metodo, "entradas": list(self.entradas), "pesos": list(self.pesos),
                "umbral": self.umbral, "coef": list(self.coef), "clave": self.clave()}


def puntuar(c: Combinacion, Z: np.ndarray, P: np.ndarray, Zref: np.ndarray | None = None) -> np.ndarray:
    """Puntaje combinado de cada fila. `Z` y `P` (n × k) en el orden de `c.entradas`. `Zref` es la tabla de z de las
    unidades de referencia (el fondo del ranking), que necesitan los métodos por rangos. NaN = no evaluable."""
    Z = preparar_z(Z)
    k = Z.shape[1]
    nucleo_ok = ~np.isnan(Z[:, 0])
    w = np.array((1.0,) + tuple(c.pesos), dtype=float)
    if len(w) != k and c.metodo not in ("apilamiento",):
        if c.metodo in ("suma_z", "rangos", "cauchy") and len(c.pesos) == 0:
            w = np.ones(k)
        elif c.metodo not in ("rrf", "fisher", "regla_y", "regla_o", "sola", "sola_p"):
            raise ValueError(f"{c.clave()}: hacen falta {k - 1} pesos")
    Z0 = np.where(np.isnan(Z), 0.0, Z)
    if c.metodo == "sola":
        s = Z[:, 0].copy()
    elif c.metodo == "sola_p":
        # la idea sola ordenada por su valor p (−log10 p) en vez de por z: con el p hay un piso (1/(B+1)) pero no el
        # techo de z de los quipus cortos (revisión de la U1). Es la línea base justa de la fusión de valores p.
        s = -np.log10(np.clip(np.asarray(P[:, 0], dtype=float), P_MIN, 1.0))
    elif c.metodo == "suma_z":
        s = Z0 @ w
    elif c.metodo == "rangos":
        if Zref is None:
            raise ValueError("rangos necesita la referencia")
        Zr = preparar_z(Zref)
        R = np.column_stack([percentil_contra(Z[:, j], Zr[:, j]) for j in range(k)])
        s = R @ w
    elif c.metodo == "rrf":
        if Zref is None:
            raise ValueError("rrf necesita la referencia")
        Zr = preparar_z(Zref)
        s = np.column_stack([1.0 / (K_RRF + puesto_contra(Z[:, j], Zr[:, j])) for j in range(k)]).sum(axis=1)
    elif c.metodo == "cauchy":
        s = -np.log10(cauchy_p(P, w))
    elif c.metodo == "fisher":
        s = -np.log10(fisher_p(P))
    elif c.metodo == "regla_y":
        # «Y»: la cadena manda el orden, pero solo arriba si cada auxiliar evaluable pasa el umbral; si alguna
        # auxiliar evaluable queda bajo el umbral, la unidad baja 100 puntos (debajo de todas las que cumplen).
        # Una auxiliar vacía no rompe la regla (neutra).
        aux = Z[:, 1:]
        falla = np.any(np.where(np.isnan(aux), False, aux < c.umbral), axis=1)
        s = Z[:, 0] - 100.0 * falla
    elif c.metodo == "regla_o":
        s = np.nanmax(Z, axis=1)
    elif c.metodo == "apilamiento":
        X = rasgos_apilamiento(Z)
        coef = np.asarray(c.coef, dtype=float)
        s = X @ coef[1:] + coef[0]
    else:
        raise KeyError(f"método de combinación desconocido: {c.metodo}")
    s = np.asarray(s, dtype=float)
    if c.metodo in ("sola_p", "cauchy", "fisher"):
        # Revisión de la 3C: con B = 1000 muchos plantados quedan en el piso del p y empatan; el empate se rompe por la
        # media de los z presentes (determinista), no al azar. 1e-6 · |z| ≤ 8e-6, menos que la distancia entre dos p
        # distintos en −log10 (≥ 4e-4 con B = 1000).
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            zbar = np.nanmean(Z, axis=1)
        s = s + DESEMPATE * np.where(np.isnan(zbar), 0.0, zbar)
    s[~nucleo_ok] = np.nan
    return s


def p_combinado(c: Combinacion, Z: np.ndarray, P: np.ndarray, cov_nula: np.ndarray | None = None) -> np.ndarray:
    """Valor p de la combinación para la FPR y el KS en controles barajados.

    * `cauchy`, `fisher`, `sola`: el p de su fórmula (o el de la entrada sola).
    * `suma_z`: p = 1 − Φ(s / √(wᵀΣw)), con Σ la covarianza nula de los z estimada en los controles de
      **entrenamiento** (`cov_nula`; sin ella, Σ = I, que supone independencia).
    * Los demás no tienen p propio: NaN (su FPR se mide contra un fondo, ver `herramientas/combinar_3c.py`)."""
    if c.metodo == "cauchy":
        w = np.array((1.0,) + tuple(c.pesos)) if c.pesos else np.ones(Z.shape[1])
        p = cauchy_p(P, w)
    elif c.metodo == "fisher":
        p = fisher_p(P)
    elif c.metodo in ("sola", "sola_p"):
        p = np.asarray(P[:, 0], dtype=float).copy()
    elif c.metodo == "suma_z":
        w = np.array((1.0,) + tuple(c.pesos)) if c.pesos else np.ones(Z.shape[1])
        S = np.eye(len(w)) if cov_nula is None else cov_nula
        s = puntuar(c, Z, P)
        p = stats.norm.sf(s / np.sqrt(float(w @ S @ w)))
    else:
        return np.full(Z.shape[0], np.nan)
    p[np.isnan(preparar_z(Z)[:, 0])] = np.nan
    return p


def cov_nula_z(Z: np.ndarray) -> np.ndarray:
    """Covarianza de los z en controles barajados, con los vacíos de las auxiliares como 0 (igual que en `suma_z`),
    solo en las filas con núcleo evaluable."""
    Z = preparar_z(Z)
    Z = Z[~np.isnan(Z[:, 0])]
    Z0 = np.where(np.isnan(Z), 0.0, Z)
    return np.cov(Z0, rowvar=False).reshape(Z.shape[1], Z.shape[1])


def rasgos_apilamiento(Z: np.ndarray) -> np.ndarray:
    """Rasgos del apilamiento: el z de cada entrada (vacío → 0). Sin la marca de «no evaluable» (revisión de la 3C: los
    auxiliares casi nunca están vacíos en los plantados y sí en la mitad del fondo, así que la marca delataba al plantado)."""
    Z = preparar_z(Z)
    return np.where(np.isnan(Z), 0.0, Z)


def entrenar_apilamiento(entradas: tuple[str, ...], Zpos: np.ndarray, Zneg: np.ndarray, C: float = 1.0) -> Combinacion:
    """CB-05: regresión logística (L2, C = 1, clases equilibradas) de plantados contra controles barajados, **solo**
    con unidades de entrenamiento. Las filas con núcleo vacío no entran."""
    from sklearn.linear_model import LogisticRegression

    Zpos = Zpos[~np.isnan(preparar_z(Zpos)[:, 0])]
    Zneg = Zneg[~np.isnan(preparar_z(Zneg)[:, 0])]
    X = np.vstack([rasgos_apilamiento(Zpos), rasgos_apilamiento(Zneg)])
    y = np.r_[np.ones(len(Zpos)), np.zeros(len(Zneg))]
    m = LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(X, y)
    return Combinacion("apilamiento", tuple(entradas), coef=(float(m.intercept_[0]),) + tuple(float(x) for x in m.coef_[0]))


# ---------------------------------------------------------------------------------------------------------
# Interfaz vieja (etapa 2): se mantiene para no romper a quien la use
# ---------------------------------------------------------------------------------------------------------

class Combinador:
    nombre = ""
    idea_id = ""

    def __init__(self, parametros: dict | None = None):
        self.parametros = dict(parametros or {})

    def combinar(self, tablas: dict[str, pd.DataFrame]) -> pd.DataFrame:
        """`tablas`: id_experimento → DataFrame con `unidad_id`, `plantilla`, `z`. Devuelve `unidad_id`, `plantilla`, `puntaje`."""
        raise NotImplementedError


class FusionRangosPonderada(Combinador):
    """Promedio ponderado de los rangos (percentiles) de z de cada entrada, dentro de la misma tabla."""
    nombre = "fusion_rangos_ponderada"
    idea_id = "CB-01"

    def combinar(self, tablas: dict[str, pd.DataFrame]) -> pd.DataFrame:
        pesos = self.parametros.get("pesos") or {k: 1.0 for k in tablas}
        total = float(sum(pesos.get(k, 0.0) for k in tablas))
        if total <= 0:
            raise ValueError("Los pesos del combinador deben sumar más que cero")
        partes = []
        for k, df in tablas.items():
            d = df[["unidad_id", "plantilla", "z"]].copy()
            d["rango"] = d.groupby("plantilla")["z"].rank(pct=True, na_option="bottom")
            d["w"] = pesos.get(k, 0.0) / total
            partes.append(d)
        junto = pd.concat(partes)
        junto["aporte"] = junto["rango"] * junto["w"]
        return junto.groupby(["unidad_id", "plantilla"], as_index=False)["aporte"].sum().rename(columns={"aporte": "puntaje"})


REGISTRO_COMBINADORES: dict[str, type[Combinador]] = {FusionRangosPonderada.nombre: FusionRangosPonderada}


def obtener(nombre: str, parametros: dict | None = None) -> Combinador:
    if nombre not in REGISTRO_COMBINADORES:
        raise KeyError(f"combinador no registrado: {nombre}. Hay: {sorted(REGISTRO_COMBINADORES)}")
    return REGISTRO_COMBINADORES[nombre](parametros)
