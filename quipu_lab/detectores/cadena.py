"""Detector «cadena ordenada de bloques» (N0-02, con N0-01, N0-03, N0-04, N0-05 y N0-07).

**Hipótesis (una frase):** un quipu de la misma contabilidad que el de Huánuco tiene, en orden y seguidos, bloques de
cuerdas que suman 800 y 700 (el Estado) o 800 y 580 (la comunidad), más un 500 aparte, que puede estar lejos y ser un
tramo de varias cuerdas.

**Fórmula:** para cada cadena de la plantilla (por ejemplo `[800, 700, {aparte: 500}]`), cada escala y cada sentido de
lectura, se busca la cadena de tramos de cuerdas vecinas que minimiza la suma de los errores por bloque (ver
`nucleo.py`). El puntaje es T = −(esa suma), continuo entre −(número de bloques) y 0. El puntaje del quipu es el de la
mejor cadena (el máximo). Los vacíos son rangos [0, U] y nunca ceros.

**Qué baraja el nulo:** los valores entre las cuerdas con valor, con los vacíos en su sitio (N1-01); la búsqueda
completa se repite en cada barajada (N1-02), con las dos lecturas.

**Cómo podría engañarnos:** un tramo con muchos vacíos es compatible con casi cualquier objetivo (por eso `costo_vacio`);
con un hueco libre para el 500 casi siempre hay un 500 más adelante (por eso `hueco_max` se fija antes de mirar el
corpus); los quipus largos tienen más inicios donde probar. Se mide con la FPR en barajados y con los señuelos.
"""
from __future__ import annotations

import numpy as np

from .. import nucleo, nulos
from ..datos import Quipu
from ..plantillas import Plantilla
from . import Detector, ErrorParametros, Resultado, registrar_detector

KMAX = 8  # bloques por cadena como máximo


def interpretar_cadena(spec, hueco_max: int) -> tuple[list[float], list[int]]:
    """De `[800, 700, {aparte: 500}]` a objetivos `[800, 700, 500]` y huecos `[0, 0, hueco_max]`."""
    objetivos, huecos = [], []
    for i, item in enumerate(spec):
        if isinstance(item, dict):
            if set(item) != {"aparte"}:
                raise ErrorParametros(f"un bloque de la cadena solo puede ser un número o {{aparte: n}}: {item}")
            objetivos.append(float(item["aparte"]))
            huecos.append(0 if i == 0 else int(hueco_max))
        else:
            objetivos.append(float(item))
            huecos.append(0)
    if not 1 <= len(objetivos) <= KMAX:
        raise ErrorParametros(f"una cadena tiene entre 1 y {KMAX} bloques")
    if any(o <= 0 for o in objetivos):
        raise ErrorParametros("los objetivos deben ser positivos")
    return objetivos, huecos


@registrar_detector
class CadenaOrdenada(Detector):
    nombre = "cadena_ordenada"
    idea_id = "N0-02"
    ideas = ("N0-01", "N0-02", "N0-03", "N0-04", "N0-05", "N0-07")
    PARAMETROS = {
        "cadenas": None,                 # si está, reemplaza las cadenas de la plantilla (vale para todas las plantillas)
        "exigir_borde_color": False,     # cada bloque debe empezar y terminar en un cambio de color
        "exigir_borde_grupo": False,     # ídem con el cambio de grupo físico
        "max_cuerdas_por_bloque": 12,    # L
        "hueco_max": 20,                 # H: cuerdas libres entre el bloque anterior y el bloque «aparte». Provisional: se
                                         # fija en el preregistro antes de mirar el corpus (N0-03)
        "costo_vacio": 0.05,             # error que se suma por cada vacío dentro de un bloque (coincidencia compatible)
        "escalas": [1],                  # N0-09: los objetivos se multiplican por cada escala y se toma la mejor
        "min_cuerdas_con_valor": 3,      # menos que esto: el quipu no es evaluable
        "umbral_encontrado": 0.1,        # un bloque cuenta como «encontrado» si su error es de hasta el 10 % del objetivo
    }

    def validar(self) -> None:
        p = self.parametros
        if int(p["max_cuerdas_por_bloque"]) < 1 or int(p["hueco_max"]) < 0:
            raise ErrorParametros("max_cuerdas_por_bloque ≥ 1 y hueco_max ≥ 0")
        if float(p["costo_vacio"]) < 0:
            raise ErrorParametros("costo_vacio no puede ser negativo")
        if not p["escalas"] or any(float(e) <= 0 for e in p["escalas"]):
            raise ErrorParametros("escalas: lista de números positivos")
        if p["cadenas"] is not None:
            for spec in p["cadenas"].values():
                interpretar_cadena(spec, int(p["hueco_max"]))

    # -- arreglos de la configuración ---------------------------------------------------------------------
    def _cadenas(self, plantilla: Plantilla) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
        p = self.parametros
        fuente = p["cadenas"] if p["cadenas"] is not None else plantilla.cadenas
        nombres, objs, huecos, ks = [], [], [], []
        for nombre, spec in fuente.items():
            o, h = interpretar_cadena(spec, int(p["hueco_max"]))
            for escala in p["escalas"]:
                nombres.append(f"{nombre}@{float(escala):g}")
                fila_o = np.zeros(KMAX)
                fila_h = np.zeros(KMAX, dtype=np.int64)
                fila_o[:len(o)] = np.array(o) * float(escala)
                fila_h[:len(h)] = h
                objs.append(fila_o)
                huecos.append(fila_h)
                ks.append(len(o))
        return nombres, np.array(objs), np.array(huecos), np.array(ks, dtype=np.int64)

    def _fronteras(self, q: Quipu) -> tuple[np.ndarray, np.ndarray]:
        fr = np.ones(q.n + 1, dtype=bool)
        if self.parametros["exigir_borde_color"]:
            fr &= q.frontera_color
        if self.parametros["exigir_borde_grupo"]:
            fr &= q.frontera_grupo
        return fr, fr[::-1].copy()

    def _args(self) -> tuple:
        p = self.parametros
        return (int(p["max_cuerdas_por_bloque"]), nucleo.MODOS[self.tolerancia], float(self.tolerancia_pct),
                float(p["costo_vacio"]))

    def evaluable(self, quipu: Quipu) -> bool:
        return int(np.sum(~np.isnan(quipu.valor))) >= int(self.parametros["min_cuerdas_con_valor"])

    # -- el puntaje real, con evidencia ----------------------------------------------------------------------
    def puntuar(self, quipu: Quipu, plantilla: Plantilla, direccion: str = "directa") -> Resultado:
        if direccion not in ("directa", "invertida"):
            raise ValueError(f"dirección desconocida: {direccion}")
        if not self.evaluable(quipu):
            return Resultado(None, [], False, False, 0, direccion)
        n = quipu.n
        rev = direccion == "invertida"
        v = quipu.valor[::-1] if rev else quipu.valor
        lo = quipu.vmin[::-1] if rev else quipu.vmin
        hi = quipu.vmax[::-1] if rev else quipu.vmax
        vacio = np.isnan(v)
        xmin = np.where(vacio, lo, v)
        xmax = np.where(vacio, hi, v)
        pmin, pmax, pn = nucleo.prefijos_nb(xmin, xmax, vacio)
        fr_f, fr_r = self._fronteras(quipu)
        fr = fr_r if rev else fr_f
        L, modo, pct, cvac = self._args()
        nombres, objs, huecos, ks = self._cadenas(plantilla)
        mejor = (-np.inf, -1, None)
        for c in range(len(nombres)):
            K = int(ks[c])
            desde = np.empty(KMAX, dtype=np.int64)
            hasta = np.empty(KMAX, dtype=np.int64)
            errb = np.empty(KMAX)
            t = nucleo.mejor_cadena_nb(pmin, pmax, pn, fr, objs[c, :K], huecos[c, :K], L, modo, pct, cvac, True,
                                       desde, hasta, errb)
            if t > mejor[0]:
                mejor = (t, c, (desde[:K].copy(), hasta[:K].copy(), errb[:K].copy()))
        t, c, (desde, hasta, errb) = mejor
        evidencia = []
        n_vac = 0
        n_enc = 0
        for k in range(len(desde)):
            if desde[k] < 0:
                continue
            a, b = (n - 1 - int(hasta[k]), n - 1 - int(desde[k])) if rev else (int(desde[k]), int(hasta[k]))
            trozo = quipu.valor[a:b + 1]
            suma = float(np.nansum(trozo))
            vac = int(np.isnan(trozo).sum())
            encontrado = bool(errb[k] <= float(self.parametros["umbral_encontrado"]))
            if encontrado:
                n_vac += vac
                n_enc += 1
            objetivo = float(objs[c, k])
            evidencia.append({
                "bloque": k + 1, "cadena": nombres[c], "desde": a, "hasta": b, "objetivo": objetivo,
                "suma": suma, "suma_min": float(quipu.vmin[a:b + 1].sum()), "suma_max": float(quipu.vmax[a:b + 1].sum()),
                "residuo": objetivo - suma, "n_vacios": vac, "error": float(errb[k]), "encontrado": encontrado,
                "borde_color": bool(quipu.frontera_color[a] and quipu.frontera_color[b + 1]),
                "borde_grupo": bool(quipu.frontera_grupo[a] and quipu.frontera_grupo[b + 1]),
            })
        return Resultado(puntaje=float(t), evidencia=evidencia, evaluable=True,
                         exacto=n_enc > 0 and n_vac == 0, n_vacios_en_bloques=n_vac, direccion=direccion,
                         detalle={"cadena": nombres[c], "bloques_encontrados": n_enc})

    # -- las barajadas, con el núcleo en numba ----------------------------------------------------------------
    def puntuar_barajadas(self, quipu: Quipu, plantilla: Plantilla, semillas: np.ndarray,
                          nulo: str | None = None) -> np.ndarray:
        if not self.evaluable(quipu):
            return np.full((len(semillas), 2), np.nan)
        fr_f, fr_r = self._fronteras(quipu)
        _, objs, huecos, ks = self._cadenas(plantilla)
        L, modo, pct, cvac = self._args()
        if nulo is not None and nulo != nulos.NULO_BASE:
            a = nulos.obtener(nulo).args_numba(quipu)
            if a.tipo == 2 and (self.parametros["exigir_borde_color"] or self.parametros["exigir_borde_grupo"]):
                raise NotImplementedError("barajar_orden_de_grupos con bordes exigidos: las fronteras cambian en cada barajada "
                                          "(lo define la oleada de bordes)")
            if a.tipo != 0:
                return nucleo.barajadas_cadena_nulo_nb(quipu.valor, quipu.vmin, quipu.vmax, fr_f, fr_r,
                                                       np.asarray(semillas, dtype=np.uint64), objs, huecos, ks, L, modo, pct, cvac,
                                                       a.tipo, a.seg_ini, a.seg_fin, a.clase, a.pool, a.off)
        return nucleo.barajadas_cadena_nb(quipu.valor, quipu.vmin, quipu.vmax, fr_f, fr_r,
                                          np.asarray(semillas, dtype=np.uint64), objs, huecos, ks, L, modo, pct, cvac)


def cadena_completa(plantilla: Plantilla) -> list:
    """La ficha entera en su orden: Estado (1–2 y 3–6) y comunidad (7–12 y 13–21) **seguidos**, y después los dos 500 aparte
    (cuerdas 25 y 26). Para cualquier plantilla con los bloques `estatal-1`, `estatal-2`, `local-1`, `local-2`,
    `estatal-aparte` y `local-aparte`, incluidos los señuelos."""
    ob = {b.nombre: b.objetivo for b in plantilla.bloques}
    return [ob["estatal-1"], ob["estatal-2"], ob["local-1"], ob["local-2"], {"aparte": ob["estatal-aparte"]},
            {"aparte": ob["local-aparte"]}]


@registrar_detector
class CadenaConHuecos(CadenaOrdenada):
    """N3-01: la programación dinámica de la cadena sobre **la ficha entera** (`cadena_completa`: los cuatro bloques de
    suma seguidos y los dos 500 aparte), dejando **cuerdas ajenas entre un bloque y el siguiente**
    (`hueco_entre_bloques`) y admitiendo bloques de hasta 15 cuerdas (por las inserciones).

    **Hipótesis:** un quipu de la misma contabilidad tiene, en orden, los dos pares de bloques (800 · 700 y 800 · 580) y
    después los dos 500, y entre medio puede haber cuerdas que no pertenecen a ninguna lista (en la ficha hay 18 entre el
    bloque 3–6 y su 500; Alejo Rojas habló de «añadiduras» que se pueden restar). **Por qué la cadena entera:** con las
    listas por separado, un 800 · 700 · 500 aparece por azar en el 15 % de los barajados de la ficha misma (z ≈ 1,5); con
    los seis bloques en orden, en ninguno de 2000 (z ≈ 3). **Fórmula:** la de `cadena_ordenada`, con `hueco[k]` =
    `hueco_entre_bloques` para los bloques que van seguidos. **Nulo:** el mismo (N1-01, búsqueda completa repetida).
    **Cómo podría engañarnos:** si el quipu homólogo trae una sola de las dos listas (el caso `parcial`), esta cadena no lo
    ve; por eso `cadena_ordenada` sigue existiendo. Cada hueco libre da más maneras de acertar por azar: lo miden la FPR y
    el z del nulo. Con `cadena_completa` = False, `hueco_entre_bloques` = 0 y `max_cuerdas_por_bloque` = 12 es exactamente `cadena_ordenada`.
    """
    nombre = "cadena_con_huecos"
    idea_id = "N3-01"
    ideas = ("N3-01",)
    PARAMETROS = {**CadenaOrdenada.PARAMETROS, "max_cuerdas_por_bloque": 15, "hueco_entre_bloques": 2,
                  "cadena_completa": True}

    def validar(self) -> None:
        super().validar()
        if int(self.parametros["hueco_entre_bloques"]) < 0:
            raise ErrorParametros("hueco_entre_bloques ≥ 0")

    def _cadenas(self, plantilla: Plantilla):
        p = self.parametros
        if p["cadena_completa"] and p["cadenas"] is None:
            fuente = {"completa": cadena_completa(plantilla)}
            guardado, p["cadenas"] = p["cadenas"], fuente
            try:
                nombres, objs, huecos, ks = super()._cadenas(plantilla)
            finally:
                p["cadenas"] = guardado
        else:
            nombres, objs, huecos, ks = super()._cadenas(plantilla)
        h = int(p["hueco_entre_bloques"])
        for c in range(len(ks)):
            for k in range(1, int(ks[c])):
                if huecos[c, k] == 0:
                    huecos[c, k] = h
        return nombres, objs, huecos, ks
