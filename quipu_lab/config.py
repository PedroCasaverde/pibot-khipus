"""Lectura y validación del YAML de un experimento (`especificaciones/config.md`).

El motor se niega a correr si falta un campo obligatorio o si sobra uno que no conoce, así una errata no se
convierte en un experimento distinto sin que nadie lo note.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import yaml

from . import rutas

TIPOS = {"detector", "nulo", "combinador", "plantados", "corpus", "robustez"}
PLANTILLAS = {"ficha_QU10001", "papel_1549", "senuelos"}
DIRECCIONES = {"directa", "ambas"}
TOLERANCIAS = {"exacta", "intervalo", "relativa", "binaria", "difusa"}
MODOS_NULO = {"fijas", "besag_clifford"}
CORPUS = {"oficial", "oficial_medium", "ampliado", "okr100", "okr100_retirados", "dariodemh"}
SELECCIONES = {"elegibles", "todos", "lista", "primeros_n", "ninguno"}
SELECCIONES_REALES = SELECCIONES - {"ninguno"}
TIPOS_PLANTADO = {"copia", "homologo", "escalado", "parcial", "gemelo", "copia_escalada", "copia_sin_color", "copia_color_unico"}
TAMANOS = {"minima", "mediana", "completa"}
DONDE = {"local", "ec2", "fargate"}
COMPUERTAS = {"principal", "auxiliar", "nulo", "combinador", "ninguna"}
CAMPOS_PLANTADOS = {"tipos", "niveles_ruido", "ensayos", "por_ensayo", "escalas", "semilla_ensayos", "p_borde", "p_interno", "p_grupo", "p_une",
                    "plantillas_origen", "senuelos_origen", "nombre", "fondo", "controles", "senuelos_hacia", "subconjunto",
                    "nulo_fondo", "nulo_controles", "p_corte_redondo", "perfil_danos", "grupos_ficha"}
METRICAS = {"R@5", "P@5", "AP", "MRR", "FPR@0.01", "FPR@0.05", "FPR@0.10", "FPR_conservador", "KS_D", "AUC", "delta_R@5_base",
            "gemelo@1", "especificidad", "LR", "frec_top5", "jaccard", "RBO", "curva_especificacion",
            "curva_recuperacion", "R@5_senuelo", "especificidad_razon", "spearman_z_largo", "bloques_acertados", "p_valor", "q_bh", "z", "segundos_por_unidad", "frac_evaluables"}

OBLIGATORIOS = ["experimento", "tipo", "ideas", "plantillas", "direccion", "tolerancia", "nulo", "semilla", "corpus",
                "quipus", "tamano", "particion", "ejecucion", "metricas", "compuerta"]
OPCIONALES = ["detector", "combinador", "tolerancia_pct", "plantados", "preregistro", "notas", "prueba_tecnica", "linea_base"]

# Qué recorta cada tamaño (REGLAS.md §3 y config.md)
TAMANO_QUIPUS = {"minima": 10, "mediana": 50}
TAMANO_B = {"minima": 100, "mediana": 1000}
TAMANO_ENSAYOS = {"minima": 10, "mediana": 50}


class ErrorConfig(ValueError):
    """El YAML no cumple el formato."""


@dataclass
class Config:
    d: dict
    texto: str
    ruta: str = ""

    @property
    def sha256(self) -> str:
        return rutas.sha256_texto(self.texto)

    @property
    def id_experimento(self) -> str:
        return f"{self.d['experimento']}-{self.d['tamano']}"

    def __getitem__(self, k):
        return self.d[k]

    def get(self, k, defecto=None):
        return self.d.get(k, defecto)

    # -- lo que queda después de aplicar el tamaño ---------------------------------------------------------
    @property
    def B(self) -> int:
        B = int(self.d["nulo"]["B"])
        return min(B, TAMANO_B[self.d["tamano"]]) if self.d["tamano"] in TAMANO_B else B

    @property
    def n_quipus_tamano(self) -> int | None:
        return TAMANO_QUIPUS.get(self.d["tamano"])

    @property
    def ensayos(self) -> int:
        p = self.d.get("plantados") or {}
        e = int(p.get("ensayos", 0))
        t = TAMANO_ENSAYOS.get(self.d["tamano"])
        return min(e, t) if t is not None else e

    @property
    def semilla(self) -> int:
        return int(self.d["semilla"])

    @property
    def prueba_tecnica(self) -> bool:
        return bool(self.d.get("prueba_tecnica", False))


def _exigir(cond: bool, msg: str) -> None:
    if not cond:
        raise ErrorConfig(msg)


def _entero(d: dict, clave: str, ruta: str, minimo: int = 0) -> int:
    v = d.get(clave)
    _exigir(isinstance(v, int) and not isinstance(v, bool) and v >= minimo, f"{ruta}.{clave} debe ser un entero ≥ {minimo}")
    return v


# Nulos que un detector implementa él mismo en `puntuar_barajadas` (no son generadores de quipus barajados, así que no
# están en `nulos.REGISTRO_NULOS` ni sirven como `plantados.nulo_fondo`). Sin esta lista, la comprobación de la O2 rechazaba
# las configuraciones de NV-11 de la O3 (las dos oleadas corrieron en paralelo; lo encontró la 3C el 28-nov).
NULOS_DE_DETECTOR = {"barajar_tamanos_de_grupo": "NV-11 (detectores/grupos.py): baraja el orden de los tamaños de grupo"}


def nulos_registrados(incluir_de_detector: bool = False) -> set[str]:
    from . import nulos, nulos_color  # noqa: F401  (import tardío: evita un ciclo; `nulos_color` registra N1-26, N1-28 y N1-29)
    return set(nulos.REGISTRO_NULOS) | (set(NULOS_DE_DETECTOR) if incluir_de_detector else set())


def validar(d: dict) -> dict:
    """Comprueba el diccionario y devuelve una copia con los valores por defecto puestos."""
    _exigir(isinstance(d, dict), "El YAML debe ser un mapa de campos")
    faltan = [c for c in OBLIGATORIOS if c not in d]
    _exigir(not faltan, f"Faltan campos obligatorios: {faltan}")
    sobran = sorted(set(d) - set(OBLIGATORIOS) - set(OPCIONALES))
    _exigir(not sobran, f"Campos que el motor no conoce: {sobran}")
    d = {k: v for k, v in d.items()}

    _exigir(isinstance(d["experimento"], str) and d["experimento"] and " " not in d["experimento"],
            "experimento: texto sin espacios")
    _exigir(d["tipo"] in TIPOS, f"tipo debe ser uno de {sorted(TIPOS)}")
    _exigir(isinstance(d["ideas"], list) and d["ideas"] and all(isinstance(i, str) for i in d["ideas"]),
            "ideas: lista de IDs")

    # detector
    if d["tipo"] != "nulo":
        _exigir("detector" in d, "detector.nombre es obligatorio salvo en tipo nulo")
    if "detector" in d:
        det = d["detector"]
        _exigir(isinstance(det, dict) and set(det) <= {"nombre", "parametros"} and "nombre" in det,
                "detector: {nombre, parametros}")
        det.setdefault("parametros", {})
        _exigir(isinstance(det["parametros"], dict), "detector.parametros debe ser un mapa")

    # combinador
    if d["tipo"] == "combinador":
        _exigir("combinador" in d, "tipo combinador exige el campo combinador")
    if "combinador" in d:
        c = d["combinador"]
        _exigir(isinstance(c, dict) and set(c) <= {"nombre", "entradas", "parametros"} and {"nombre", "entradas"} <= set(c),
                "combinador: {nombre, entradas, parametros}")
        _exigir(isinstance(c["entradas"], list) and c["entradas"], "combinador.entradas: lista no vacía")
        c.setdefault("parametros", {})
        if d["tipo"] == "corpus":
            # con tipo corpus, las entradas son las configuraciones de detectores (configs/…yaml) que se
            # recalculan sobre el corpus real; con tipo combinador, son id_experimento ya guardados
            _exigir(all(isinstance(e, str) and e.endswith((".yaml", ".yml")) for e in c["entradas"]),
                    "con tipo corpus, combinador.entradas es la lista de configuraciones (configs/….yaml)")
            _exigir("detector" in d, "tipo corpus con combinador exige detector (lo que se recalcula)")

    # plantillas, dirección, tolerancia
    _exigir(isinstance(d["plantillas"], list) and d["plantillas"] and set(d["plantillas"]) <= PLANTILLAS,
            f"plantillas: lista de {sorted(PLANTILLAS)}")
    _exigir(d["direccion"] in DIRECCIONES, f"direccion debe ser una de {sorted(DIRECCIONES)}")
    _exigir(d["tolerancia"] in TOLERANCIAS, f"tolerancia debe ser una de {sorted(TOLERANCIAS)}")
    if d["tolerancia"] in ("relativa", "binaria", "difusa"):
        _exigir("tolerancia_pct" in d and 0 < float(d["tolerancia_pct"]) < 1, "tolerancia relativa, binaria o difusa exige tolerancia_pct entre 0 y 1")
    else:
        _exigir("tolerancia_pct" not in d, "tolerancia_pct solo va con tolerancia relativa, binaria o difusa")
        d["tolerancia_pct"] = 0.0

    # nulo
    nu = d["nulo"]
    _exigir(isinstance(nu, dict) and {"nombre", "modo", "B"} <= set(nu) and set(nu) <= {"nombre", "modo", "B", "h"},
            "nulo: {nombre, modo, B, h}")
    _exigir(nu["modo"] in MODOS_NULO, f"nulo.modo debe ser uno de {sorted(MODOS_NULO)}")
    _exigir(nu["nombre"] in nulos_registrados(True), f"nulo.nombre debe ser un nulo registrado: {sorted(nulos_registrados(True))}")
    _entero(nu, "B", "nulo", 1)
    if nu["modo"] == "besag_clifford":
        nu.setdefault("h", 10)
        _entero(nu, "h", "nulo", 1)
    else:
        _exigir("h" not in nu, "nulo.h solo va con besag_clifford")

    _entero(d, "semilla", "")
    _exigir(d["corpus"] in CORPUS, f"corpus debe ser uno de {sorted(CORPUS)}")

    # quipus
    q = d["quipus"]
    _exigir(isinstance(q, dict) and "seleccion" in q and set(q) <= {"seleccion", "n", "lista"}, "quipus: {seleccion, n, lista}")
    _exigir(q["seleccion"] in SELECCIONES, f"quipus.seleccion debe ser una de {sorted(SELECCIONES)}")
    if q["seleccion"] == "primeros_n":
        _entero(q, "n", "quipus", 1)
    if q["seleccion"] == "lista":
        _exigir(isinstance(q.get("lista"), list) and q["lista"], "quipus.lista: lista de codigo_qu")
    if q["seleccion"] not in ("primeros_n", "lista"):
        _exigir("n" not in q and "lista" not in q, "quipus.n y quipus.lista solo van con primeros_n y lista")

    # plantados
    if "plantados" in d:
        p = d["plantados"]
        _exigir(isinstance(p, dict) and set(p) <= CAMPOS_PLANTADOS, f"plantados: solo se admiten los campos {sorted(CAMPOS_PLANTADOS)}")
        _exigir(set(p.get("tipos", [])) <= TIPOS_PLANTADO and p.get("tipos"), f"plantados.tipos: lista de {sorted(TIPOS_PLANTADO)}")
        _exigir(p.get("niveles_ruido") and all(0 <= float(x) <= 1 for x in p["niveles_ruido"]), "plantados.niveles_ruido: lista")
        _entero(p, "ensayos", "plantados", 1)
        _exigir(p.get("por_ensayo") in (1, 5), "plantados.por_ensayo debe ser 1 o 5")
        p.setdefault("escalas", [0.5, 2])
        p.setdefault("semilla_ensayos", 20261127)
        _entero(p, "semilla_ensayos", "plantados")
        p.setdefault("p_borde", 0.8)
        p.setdefault("p_grupo", 0.5)
        _exigir(0 <= float(p["p_borde"]) <= 1 and 0 <= float(p["p_grupo"]) <= 1, "plantados.p_borde y p_grupo entre 0 y 1")
        p.setdefault("plantillas_origen", [x for x in d["plantillas"] if x != "senuelos"])
        _exigir(p["plantillas_origen"] and set(p["plantillas_origen"]) <= set(d["plantillas"]) - {"senuelos"},
                "plantados.plantillas_origen debe ser un subconjunto de plantillas (sin senuelos)")
        if p.get("senuelos_origen"):
            _exigir(set(p["senuelos_origen"]) == {"n", "por_senuelo", "ruido"}, "plantados.senuelos_origen: {n, por_senuelo, ruido}")
        # Opciones de la corrida: no cambian los ensayos guardados (no entran en su huella)
        for campo in ("nulo_fondo", "nulo_controles"):
            if campo in p:
                _exigir(isinstance(p[campo], str) and p[campo] in nulos_registrados(), f"plantados.{campo}: un nulo registrado ({sorted(nulos_registrados())})")
        p.setdefault("fondo", True)
        p.setdefault("controles", 500)
        _exigir(isinstance(p["controles"], int) and p["controles"] >= 0, "plantados.controles: entero ≥ 0")
        if p.get("senuelos_hacia"):
            _exigir(set(p["senuelos_hacia"]) == {"n", "ruido", "ensayos"}, "plantados.senuelos_hacia: {n, ruido, ensayos}")
        if p.get("subconjunto"):
            _exigir(set(p["subconjunto"]) <= {"tipos", "niveles_ruido", "plantillas_origen", "ensayos", "sin_senuelos_origen"}, "plantados.subconjunto: campos desconocidos")
    else:
        _exigir(d["tipo"] != "plantados", "tipo plantados exige el campo plantados")
    if d["tipo"] in ("detector", "corpus"):
        _exigir(q["seleccion"] != "ninguno", f"tipo {d['tipo']} necesita quipus reales (quipus.seleccion ≠ ninguno)")

    _exigir(d["tamano"] in TAMANOS, f"tamano debe ser uno de {sorted(TAMANOS)}")
    if "linea_base" in d:
        _exigir(isinstance(d["linea_base"], str) and " " not in d["linea_base"] and d["tipo"] == "plantados",
                "linea_base: nombre del experimento de la línea base (sin el tamaño), solo en tipo plantados")

    # partición y ejecución
    pa = d["particion"]
    _exigir(isinstance(pa, dict) and set(pa) == {"unidades_por_parte"}, "particion: {unidades_por_parte}")
    _entero(pa, "unidades_por_parte", "particion", 1)
    ej = d["ejecucion"]
    _exigir(isinstance(ej, dict) and "donde" in ej and set(ej) <= {"donde", "procesos", "timeout_s"}, "ejecucion: {donde, procesos, timeout_s}")
    _exigir(ej["donde"] in DONDE, f"ejecucion.donde debe ser uno de {sorted(DONDE)}")
    ej.setdefault("procesos", "auto" if ej["donde"] != "local" else 1)
    _exigir(ej["procesos"] == "auto" or (isinstance(ej["procesos"], int) and ej["procesos"] >= 1), "ejecucion.procesos: entero o auto")
    if "timeout_s" in ej:
        _exigir(isinstance(ej["timeout_s"], int) and 0 < ej["timeout_s"] <= 3600, "ejecucion.timeout_s: entero ≤ 3600")

    _exigir(isinstance(d["metricas"], list) and set(d["metricas"]) <= METRICAS,
            f"metricas: lista de nombres válidos {sorted(METRICAS)}")
    _exigir(d["compuerta"] in COMPUERTAS, f"compuerta debe ser una de {sorted(COMPUERTAS)}")

    # candado del preregistro (diseño §2bis.5): cualquier selección del corpus real lo exige
    real = d["corpus"] in ("oficial", "oficial_medium") and q["seleccion"] in SELECCIONES_REALES
    tecnica = bool(d.get("prueba_tecnica", False))
    if tecnica:
        # Excepción acotada: la corrida mínima de la etapa 2 solo mide tiempos y reproducibilidad.
        _exigir(d["tamano"] == "minima" and d["compuerta"] == "ninguna" and q["seleccion"] == "primeros_n" and q["n"] <= 10
                and set(d["metricas"]) <= {"segundos_por_unidad", "frac_evaluables"},
                "prueba_tecnica solo vale con tamano minima, compuerta ninguna, primeros_n ≤ 10 y métricas de tiempo")
    if real and not tecnica:
        _exigir("preregistro" in d, "Sobre el corpus real (elegibles, todos, lista o primeros_n) el campo preregistro es obligatorio")
    return d


def cargar(ruta: str | Path) -> Config:
    ruta = Path(ruta)
    texto = ruta.read_text(encoding="utf-8")
    return desde_texto(texto, str(ruta))


def desde_texto(texto: str, ruta: str = "") -> Config:
    try:
        crudo = yaml.safe_load(texto)
    except yaml.YAMLError as e:  # pragma: no cover
        raise ErrorConfig(f"YAML inválido: {e}") from e
    return Config(validar(crudo), texto, ruta)


# ---------------------------------------------------------------------------------------------------------
# Preregistro y versión del código
# ---------------------------------------------------------------------------------------------------------

def _git(args: list[str], cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=30)


def verificar_preregistro(ruta_relativa: str, raiz: Path | None = None) -> str:
    """Comprueba que el preregistro esté registrado en git, sin cambios, y devuelve su huella SHA-256.

    Lanza `ErrorConfig` si el archivo no existe, no está en git o tiene cambios sin guardar. Así no se puede
    «preregistrar» después de ver el ranking (diseño §2bis.5).
    """
    import os
    raiz = Path(raiz or rutas.RAIZ)
    ruta = raiz / ruta_relativa
    if not ruta.exists():
        raise ErrorConfig(f"Falta el preregistro {ruta_relativa}: sin él no se escribe el ranking real")
    if not (raiz / ".git").exists():
        # Dentro del contenedor no hay git. La laptop, que sí lo comprobó, pasa la huella esperada en
        # PREREGISTRO_SHA256 al lanzar el trabajo, y aquí solo se verifica que el archivo de la imagen sea ese.
        esperada = os.environ.get("PREREGISTRO_SHA256", "")
        huella = rutas.sha256_archivo(ruta)
        if not esperada or esperada != huella:
            raise ErrorConfig("Sin git, el preregistro solo se acepta si PREREGISTRO_SHA256 es la huella del archivo "
                              f"({huella[:12]}…): la laptop la comprueba contra git antes de lanzar el trabajo")
        return huella
    r = _git(["ls-files", "--error-unmatch", ruta_relativa], raiz)
    if r.returncode != 0:
        raise ErrorConfig(f"El preregistro {ruta_relativa} no está registrado en git (git add y commit antes de correr)")
    r = _git(["status", "--porcelain", "--", ruta_relativa], raiz)
    if r.stdout.strip():
        raise ErrorConfig(f"El preregistro {ruta_relativa} tiene cambios sin guardar en git")
    return rutas.sha256_archivo(ruta)


def version_codigo(raiz: Path | None = None) -> str:
    """Commit de git del motor; termina en `-sucio` si hay cambios sin guardar. En el contenedor, el archivo o la
    variable `VERSION_CODIGO`."""
    import os
    if os.environ.get("VERSION_CODIGO"):
        return os.environ["VERSION_CODIGO"]
    raiz = Path(raiz or rutas.RAIZ)
    archivo = raiz / "VERSION_CODIGO"   # lo escribe infra/construir-imagen.ps1 dentro de la imagen
    if archivo.exists():
        return archivo.read_text(encoding="utf-8").strip() or "desconocida"
    try:
        h = _git(["rev-parse", "HEAD"], raiz)
        if h.returncode != 0:
            return "desconocida"
        sucio = _git(["status", "--porcelain", "--untracked-files=no"], raiz).stdout.strip() != ""
        return h.stdout.strip() + ("-sucio" if sucio else "")
    except (OSError, subprocess.SubprocessError):
        return "desconocida"
