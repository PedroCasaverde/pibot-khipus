"""Fotos reales de los quipus para la vista de detalle de PiBot (demo/).

Qué hace, en orden:
1. Lee las unidades de la demo por prioridad: los 5 candidatos (salidas/m1/top5_criterio.csv), los 20
   primeros del ranking y las 448 fichas (demo/datos/datos-real.json) y los 71 externos del KFG
   (demo/datos/datos-externos.json).
2. Toma el museo y el número de inventario de cada quipu del registro del OKR
   (_inventario/equivalencias_codigos.csv) y del catálogo del KFG (_inventario/kfg_catalogo_campos.csv).
3. Los empareja con los metadatos de museo ya descargados en recursos/externos/estructurados/:
   DDB (Ethnologisches Museum de Berlín y Linden-Museum de Stuttgart), Europeana (Världskulturmuseet de
   Gotemburgo), Cleveland Museum of Art y Smithsonian (NMNH y NMAI).
   Regla: el mismo museo y el mismo número de inventario, después de normalizar solo la escritura
   (espacios, puntos, ceros a la izquierda y el año abreviado de Gotemburgo: «31.5.7.b» = «1931.05.0007b»;
   los números de los ejemplos son inventados).
   - confianza «alta»: el número es de un solo quipu del registro;
   - confianza «media»: el mismo número de museo agrupa varios quipus (la foto puede mostrar también a los otros).
   Nada más entra (confianza baja): un número parecido, solo la base sin la letra, el mismo número en otro museo,
   o un quipu para el que el OKR y el KFG dan números distintos.
   En Berlín la letra entre paréntesis del registro («VA12345(A)») es la parte del quipu, no del número del museo.
   De la DDB se dejan fuera las imágenes que no son el objeto (la ficha de catálogo antigua, «Karteikarte»).
4. Descarga (solo lectura, con pausa entre pedidos, sin datos personales) las imágenes cuya licencia permite
   mostrarlas con crédito, las reduce a 1400 px de lado largo (WebP calidad 78: unos 96 KB por foto, la mitad que en
   JPEG) y las guarda como demo/fotos/<codigo_qu>-<n>.webp (o <codigo_kfg>-<n>.webp para los externos), hasta 3 por quipu, primero la
   foto principal del museo (el objeto entero).
5. Escribe demo/datos/datos-fotos.js y .json:
     window.DATOS_FOTOS = {"<unidad_id>": [{archivo, titulo, credito, licencia, fuente_url, ancho, alto}, ...]}
     window.DATOS_FOTOS_ENLACES = {"<unidad_id>": "<ficha del museo sin foto abierta>"}
   y, para revisar cómo se comprobó cada foto, salidas/fotos/emparejamiento.csv y salidas/fotos/resumen.json
   (fuera de la carpeta demo/, que se publica con la web).

Las fotos y el índice no van a git (.gitignore). Lo descargado en crudo queda en recursos/externos/fotos-museos/
(también fuera de git) y se reutiliza al volver a correr: una segunda corrida no pide nada a internet.

Uso (desde la raíz del repositorio):
    .venv/Scripts/python.exe -I herramientas/fotos_quipus.py                  # todo
    .venv/Scripts/python.exe -I herramientas/fotos_quipus.py --sin-descargar  # solo el emparejamiento
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
EST = RAIZ / "recursos" / "externos" / "estructurados"
INV = EST / "_inventario"
CACHE = RAIZ / "recursos" / "externos" / "fotos-museos"
DIR_FOTOS = RAIZ / "demo" / "fotos"
DIR_REVISION = RAIZ / "salidas" / "fotos"   # emparejamiento.csv y resumen.json: para revisar, no se publican con la web
SALIDA_JS = RAIZ / "demo" / "datos" / "datos-fotos.js"
SALIDA_JSON = RAIZ / "demo" / "datos" / "datos-fotos.json"

LADO_MAX = 1400        # en pantalla la foto se ve a unos 830 px: 1400 cubre las pantallas de alta densidad
CALIDAD = 78           # WebP: la mitad de peso que el JPEG de antes, sin pérdida visible
MAX_FOTOS = 3
LADO_MIN = 400          # una imagen más chica no sirve para la vista de detalle
PAUSA_S = 1.0           # entre pedidos a un mismo servicio
AGENTE = "Mozilla/5.0 (compatible; quipus-uso-academico/1.0)"
CLAVES_FOTO = ("archivo", "titulo", "credito", "licencia", "fuente_url", "ancho", "alto")

DDB_BINARIOS = "https://api.deutsche-digitale-bibliothek.de/2/items/{id}/binaries"
DDB_IIIF = "https://iiif.deutsche-digitale-bibliothek.de/image/2/{ref}/full/!{lado},{lado}/0/default.jpg"
DDB_ITEM = "https://www.deutsche-digitale-bibliothek.de/item/{id}"
SMB_OBJETO = "https://id.smb.museum/object/{n}"

# Licencias que permiten mostrar la imagen en la web, con crédito y sin fines de lucro. BY-NC-ND también: permite
# mostrarla tal cual con crédito; aquí solo se reduce el tamaño (cambio técnico de formato, sin recortes ni retoques).
# Imágenes de la DDB que no son fotos del quipu: la ficha de catálogo antigua (anverso «VS» y reverso «RS»), dibujos
RE_NO_ES_EL_OBJETO = re.compile(r"karteikarte|katalogkarte|inventarkarte|zeichnung", re.I)
RE_LICENCIA_OK = re.compile(r"^(CC0 1\.0|Dominio público \(PDM 1\.0\)|CC (BY|BY-SA|BY-NC|BY-NC-SA|BY-NC-ND) \d\.\d( [A-Z]{2})?)$")


# ----------------------------------------------------------------------------------------------------------------
# Normalización (funciones puras: las prueba tests/test_fotos_quipus.py sin datos)
# ----------------------------------------------------------------------------------------------------------------

def licencia_corta(texto: str | None) -> str | None:
    """URL o etiqueta de licencia -> nombre corto («CC BY-NC-SA 4.0», «CC0 1.0»). None si no es una licencia abierta conocida."""
    t = (texto or "").strip().lower()
    if not t:
        return None
    if t == "cc0" or "publicdomain/zero" in t:
        return "CC0 1.0"
    if "publicdomain/mark" in t:
        return "Dominio público (PDM 1.0)"
    m = re.search(r"creativecommons\.org/licenses/([a-z-]+)/(\d\.\d)(?:/([a-z]{2}))?", t)
    if m:
        tipo, version, pais = m.groups()
        return f"CC {tipo.upper()} {version}" + (f" {pais.upper()}" if pais else "")
    return None


def se_puede_mostrar(licencia: str | None) -> bool:
    return bool(licencia) and bool(RE_LICENCIA_OK.match(licencia))


def familia_museo(museo: str | None) -> str | None:
    """Qué museo es, solo para los que tienen metadatos descargados. None = otro museo (no se empareja)."""
    m = (museo or "").lower()
    if "ethnologisches museum" in m or ("berlin" in m and ("völkerkunde" in m or "ethnolog" in m)):
        return "berlin"
    if "rldskultur" in m or "world culture" in m or "göteborg" in m or "goteborg" in m or "gothenburg" in m:
        return "goteborg"
    if "cleveland museum of art" in m:
        return "cleveland"
    if "linden" in m and "museum" in m:
        return "linden"
    if "smithsonian" in m and "natural history" in m:
        return "nmnh"
    if "american indian" in m:
        return "nmai"
    return None


# «V A 12345», «VA12345», «VA.012345», «VA12345A», «V A 12345 j», «VA12345(A)» (la letra entre paréntesis es la
# parte del quipu en el registro, no parte del número del museo)
RE_VA = re.compile(r"V\s*\.?\s*A\s*\.?\s*0*(\d{3,6})(?:\s*([A-Za-z]{1,2})(?![A-Za-z0-9]))?\s*(\([A-Za-z]\))?")
RE_GBG = re.compile(r"^(\d{2}|\d{4})\.(\d{1,2})\.(\d{1,4})\.?([a-z](?:-[a-z])?)?$")


def numeros_berlin(texto: str | None) -> set[str]:
    """Números V A normalizados («VA12345», «VA12345A»); sin la parte entre paréntesis."""
    return {f"VA{int(n)}{(s or '').upper()}" for n, s, _ in RE_VA.findall(texto or "")}


def formato_va(n: str) -> str:
    """«VA12345» -> «V A 12345»; «VA12345A» -> «V A 12345 a» (como lo escribe el museo)."""
    m = re.fullmatch(r"VA(\d+)([A-Z]*)", n)
    return f"V A {m.group(1)}" + (f" {m.group(2).lower()}" if m.group(2) else "") if m else n


def numero_gotemburgo(texto: str | None) -> str | None:
    """«1937.12.45» -> «1937.12.0045»; «31.5.7.b» -> «1931.05.0007b»; «33.8.2» -> «1933.08.0002»."""
    t = (texto or "").strip().lower().replace(" ", "")
    m = RE_GBG.match(t)
    if not m:
        return None
    anio, a, b, suf = m.groups()
    if len(anio) == 2:
        anio = "19" + anio
    return f"{anio}.{int(a):02d}.{int(b):04d}{suf or ''}"


def numeros(familia: str, texto: str | None) -> set[str]:
    """Números de inventario normalizados de un campo de texto, según el museo."""
    t = (texto or "").strip()
    if not t or familia is None:
        return set()
    if familia == "berlin":
        return numeros_berlin(t)
    if familia == "goteborg":
        return {n for n in (numero_gotemburgo(p) for p in re.split(r"[;,]\s*|\s+", t)) if n}
    if familia == "cleveland":
        return set(re.findall(r"(?<![\d.])\d{4}\.\d+(?:\.\d+)?(?![\d.])", t))
    if familia == "linden":
        return {re.sub(r"0*(\d+)", r"\1", p.replace(" ", "").upper()) for p in re.split(r"[;,]", t) if p.strip()}
    if familia == "nmnh":  # número USNM: «A123456-0» = «123456»
        return {str(int(n)) for n in re.findall(r"(?<![\d/])[A-Z]?0*(\d{4,7})(?:-\d+)?(?![\d/])", t.upper())}
    if familia == "nmai":
        return set(re.findall(r"(?<![\d/])\d{1,2}/\d{3,5}(?![\d/])", t))
    return set()


def unidades_que_comparten(codigos: set[str]) -> int:
    """Cuántos quipus distintos hay detrás de un conjunto de códigos del registro (KH9001 + KH9001A..D = 4)."""
    por_base = defaultdict(set)
    for c in codigos:
        por_base[c[:6]].add(c)
    n = 0
    for base, cs in por_base.items():
        con_letra = {c for c in cs if len(c) > 6}
        n += len(con_letra) if con_letra else 1
    return n


def fotografo(texto: str | None) -> str | None:
    """«Fotograf*in: Erika Muster» -> «Erika Muster»."""
    t = re.sub(r"^\s*(Fotograf\*?in|Fotograf|Foto|Photo(grapher)?)\s*:\s*", "", (texto or "").strip(), flags=re.I)
    if not t or t.lower() in ("unbekannt", "unknown", "nicht bekannt"):
        return None
    return t


def archivo_foto(base: str, n: int) -> str:
    """Nombre del archivo: «QU0999-1.webp» o «KT999-1.webp» (solo letras, cifras y guiones)."""
    return re.sub(r"[^A-Za-z0-9-]", "", base) + f"-{n}.webp"


# ----------------------------------------------------------------------------------------------------------------
# Lectura de unidades, registro y fuentes
# ----------------------------------------------------------------------------------------------------------------

def leer_json(ruta: Path):
    return json.loads(ruta.read_text(encoding="utf-8"))


def unidades() -> list[dict]:
    """Unidades de la demo en orden de prioridad, sin repetir: top 5 > 20 primeros > fichas > externos."""
    vistas: dict[str, dict] = {}

    def agregar(uid, grupo, puesto, base, kh):
        if uid not in vistas:
            vistas[uid] = {"unidad_id": uid, "grupo": grupo, "puesto": puesto, "base": base, "kh": kh}

    with open(RAIZ / "salidas" / "m1" / "top5_criterio.csv", encoding="utf-8", newline="") as f:
        for r in sorted(csv.DictReader(f), key=lambda r: int(r["puesto_top5"])):
            qu, kh = r["unidad_id"].split("/")
            agregar(r["unidad_id"], "top5", int(r["puesto_top5"]), qu, kh)
    real = leer_json(RAIZ / "demo" / "datos" / "datos-real.json")
    for x in real["ranking"]:
        qu, kh = x["unidad_id"].split("/")
        agregar(x["unidad_id"], "top20", x["puesto"], qu, kh)
    for x in real["parecido"]["fichas"]:
        qu, kh = x["unidad_id"].split("/")
        agregar(x["unidad_id"], "ficha", x.get("puesto"), qu, kh)
    for x in leer_json(RAIZ / "demo" / "datos" / "datos-externos.json")["externos"]:
        agregar(x["unidad_id"], "externo", x.get("puesto_hipotetico"), x["codigo_kfg"], x["codigo_kfg"])
    return list(vistas.values())


def registro() -> dict[str, list[tuple[str, str, str]]]:
    """código KH/KT/RA -> [(museo, número, de dónde)] del registro del OKR y del catálogo del KFG."""
    reg: dict[str, list] = defaultdict(list)
    with open(INV / "equivalencias_codigos.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            reg[r["codigo_kh"].strip()].append((r["museo"], r["numero_museo"], "registro OKR"))
    with open(INV / "kfg_catalogo_campos.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            reg[r["codigo"].strip()].append((r["museo"], r["numero_museo"], "catálogo KFG"))
    return reg


def pares_de(reg, kh: str) -> list[tuple[str, str, str]]:
    pares = list(reg.get(kh, []))
    if kh[:6] != kh:
        pares += reg.get(kh[:6], [])
    return pares


def indice_comparten(reg) -> dict[str, dict[str, set[str]]]:
    """familia -> número normalizado -> códigos del registro que lo usan."""
    out: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for codigo, pares in reg.items():
        for museo, numero, _ in pares:
            fam = familia_museo(museo)
            for n in numeros(fam, numero):
                out[fam][n].add(codigo)
    return out


def fuentes() -> dict[str, dict[str, list[dict]]]:
    """familia -> número normalizado -> registros de museo (ya descargados) con ese número."""
    idx: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))

    # DDB: Berlín (número V A en una línea propia de «view») y Linden-Museum (última línea de «view»)
    vistos = set()
    for a in sorted((EST / "museos-ddb-api").glob("*.json")):
        for x in leer_json(a)["docs"]:
            if x["id"] in vistos:
                continue
            vistos.add(x["id"])
            prov = (x.get("dataprovider_fct") or [""])[0]
            vista = [v.strip() for v in x.get("view", []) if isinstance(v, str)]
            if prov.startswith("Ethnologisches Museum"):
                fam, crudos = "berlin", [v for v in vista if RE_VA.fullmatch(v)]
            elif prov.startswith("Linden-Museum"):
                fam, crudos = "linden", vista[-1:]
            else:
                continue
            m = re.search(r"/(\d+)$", x.get("provider_item_id") or "")
            pagina = SMB_OBJETO.format(n=m.group(1)) if fam == "berlin" and m else DDB_ITEM.format(id=x["id"])
            for crudo in crudos:
                rec = {"fuente": "DDB", "id": x["id"], "familia": fam, "tipo": "objeto", "numero_fuente": crudo,
                       "proveedor": prov, "licencia": licencia_corta((x.get("license") or [""])[0]),
                       "fotografo": fotografo((x.get("caption_2") or [""])[0]),
                       "con_imagen": x.get("digitalisat") == "true", "pagina": pagina}
                for n in numeros(fam, crudo):
                    idx[fam][n].append(rec)

    # Europeana: Världskulturmuseet de Gotemburgo (número en la primera línea de la descripción) y fotos de archivo
    # de ese museo que muestran quipus de Berlín («kat.nr. VA.012345»)
    vistos = set()
    for a in sorted((EST / "museos-europeana-api").glob("*.json")):
        for x in leer_json(a)["items"]:
            if x["id"] in vistos or (x.get("dataProvider") or [""])[0] != "Museum of World Culture":
                continue
            vistos.add(x["id"])
            desc = [d for d in (x.get("dcDescription") or []) if isinstance(d, str)]
            base = {"fuente": "Europeana", "id": x["id"], "proveedor": "Världskulturmuseet",
                    "licencia": licencia_corta((x.get("rights") or [""])[0]),
                    "imagen": (x.get("edmIsShownBy") or [None])[0], "pagina": (x.get("edmIsShownAt") or [None])[0],
                    "titulo_fuente": (x.get("title") or [""])[0], "con_imagen": bool(x.get("edmIsShownBy"))}
            n = numero_gotemburgo(desc[0]) if desc else None
            if n:
                idx["goteborg"][n].append(dict(base, familia="goteborg", tipo="objeto", numero_fuente=desc[0]))
            for d in desc:
                if "berlin" in d.lower() and re.search(r"VA\.\d", d):
                    for nb in numeros_berlin(d):
                        idx["berlin"][nb].append(dict(base, familia="berlin", tipo="foto_archivo", numero_fuente=d.strip()))

    # Cleveland Museum of Art Open Access
    for a in sorted((EST / "museo-cleveland-api").glob("*.json")):
        for x in leer_json(a).get("data", []):
            imgs = []
            for im in [x.get("images") or {}] + list(x.get("alternate_images") or []):
                url = ((im.get("print") or im.get("web") or {}) if isinstance(im, dict) else {}).get("url")
                if url and url not in imgs:
                    imgs.append(url)
            rec = {"fuente": "Cleveland", "id": str(x["id"]), "familia": "cleveland", "tipo": "objeto",
                   "numero_fuente": x["accession_number"], "proveedor": "The Cleveland Museum of Art",
                   "licencia": licencia_corta(x.get("share_license_status")), "imagenes": imgs,
                   "pagina": x.get("url"), "titulo_fuente": x.get("title"), "credito_fuente": x.get("creditline"),
                   "con_imagen": bool(imgs)}
            for n in numeros("cleveland", x["accession_number"]):
                if rec not in idx["cleveland"][n]:
                    idx["cleveland"][n].append(rec)

    # Smithsonian Open Access (NMNH y NMAI): ningún quipu trae imagen CC0 («Image withheld»), solo la ficha
    vistos = set()
    for a in sorted((EST / "museo-smithsonian-openaccess").glob("*.json")):
        for x in leer_json(a)["response"]["rows"]:
            unidad = x.get("unitCode")
            fam = {"NMNHANTHRO": "nmnh", "NMAI": "nmai"}.get(unidad)
            if not fam or x["id"] in vistos:
                continue
            vistos.add(x["id"])
            dnr = x.get("content", {}).get("descriptiveNonRepeating", {})
            etiqueta = "USNM Number" if fam == "nmnh" else "Catalog Number"
            medios = (dnr.get("online_media") or {}).get("media") or []
            for i in x.get("content", {}).get("freetext", {}).get("identifier", []):
                if i.get("label") != etiqueta:
                    continue
                pagina = (dnr.get("record_link") or dnr.get("guid") or "").replace("http://n2t.net/", "https://n2t.net/")
                rec = {"fuente": "Smithsonian", "id": x["id"], "familia": fam, "tipo": "objeto",
                       "numero_fuente": i.get("content"), "proveedor": dnr.get("data_source"),
                       "licencia": None, "con_imagen": bool(medios), "pagina": pagina or None,
                       "titulo_fuente": x.get("title")}
                for n in numeros(fam, i.get("content")):
                    idx[fam][n].append(rec)
    return idx


# ----------------------------------------------------------------------------------------------------------------
# Emparejamiento
# ----------------------------------------------------------------------------------------------------------------

def emparejar(units, reg, comparten, idx) -> dict[str, list[dict]]:
    """unidad_id -> candidatos [{rec, numero, numero_registro, museo_registro, de_donde, confianza, comparten}]."""
    out = {}
    for u in units:
        cands, vistos = [], set()
        pares = pares_de(reg, u["kh"])
        # números que da cada lista (OKR, KFG) para cada museo: si las listas no coinciden, ese número no vale
        por_lista: dict[tuple[str, str], set[str]] = defaultdict(set)
        for museo, numero, de_donde in pares:
            por_lista[(familia_museo(museo), de_donde)] |= numeros(familia_museo(museo), numero)
        for museo, numero, de_donde in pares:
            fam = familia_museo(museo)
            for n in sorted(numeros(fam, numero)):
                if any(n not in ns for (f, _), ns in por_lista.items() if f == fam and ns):
                    continue  # el OKR y el KFG dan números distintos para este quipu: confianza baja, no entra
                for rec in idx.get(fam, {}).get(n, []):
                    clave = (rec["fuente"], rec["id"], rec["tipo"])
                    if clave in vistos:
                        continue
                    vistos.add(clave)
                    k = unidades_que_comparten(comparten[fam][n])
                    cands.append({"rec": rec, "numero": n, "numero_registro": numero, "museo_registro": museo,
                                  "de_donde": de_donde, "comparten": k, "confianza": "alta" if k <= 1 else "media"})
        # primero los objetos del propio museo, después las fotos de archivo; alta antes que media
        cands.sort(key=lambda c: (c["rec"]["tipo"] != "objeto", c["confianza"] != "alta"))
        out[u["unidad_id"]] = cands
    return out


# ----------------------------------------------------------------------------------------------------------------
# Descargas (solo lectura, con pausa) y preparación de las imágenes
# ----------------------------------------------------------------------------------------------------------------

class Descargas:
    def __init__(self, pausa: float = PAUSA_S):
        import requests  # solo hace falta si se descarga
        self.s = requests.Session()
        self.s.headers["User-Agent"] = AGENTE
        self.pausa = pausa
        self.ultimo: dict[str, float] = {}
        self.pedidos = 0
        self.fallos: list[str] = []

    def _esperar(self, url: str):
        host = url.split("/")[2]
        falta = self.pausa - (time.time() - self.ultimo.get(host, 0.0))
        if falta > 0:
            time.sleep(falta)
        self.ultimo[host] = time.time()

    def bytes(self, url: str, cache: Path) -> bytes | None:
        if cache.exists() and cache.stat().st_size > 0:
            return cache.read_bytes()
        err = "sin respuesta"
        for intento in range(3):
            self._esperar(url)
            self.pedidos += 1
            try:
                r = self.s.get(url, timeout=90)
            except Exception as e:  # red caída, tiempo agotado
                err = f"{type(e).__name__}"
            else:
                if r.status_code == 200 and r.content:
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    cache.write_bytes(r.content)
                    return r.content
                err = f"HTTP {r.status_code}"
                if r.status_code not in (429, 500, 502, 503, 504):
                    break
            time.sleep(3 * (intento + 1))
        self.fallos.append(f"{url} ({err})")
        return None


def nombre_cache(url: str, ext: str = ".bin") -> str:
    return hashlib.sha1(url.encode("utf-8")).hexdigest()[:20] + ext


def imagenes_de(rec: dict, dl: Descargas) -> list[dict]:
    """Imágenes de un registro de museo: [{url, licencia, fotografo}], en el orden del museo (la principal primero)."""
    if not rec.get("con_imagen"):
        return []
    if rec["fuente"] == "DDB":
        datos = dl.bytes(DDB_BINARIOS.format(id=rec["id"]), CACHE / "ddb-binarios" / f"{rec['id']}.json")
        if not datos:
            return []
        b = json.loads(datos.decode("utf-8")).get("binary") or []
        b = [b] if isinstance(b, dict) else b
        b = [x for x in b if str(x.get("mimetype", "")).startswith("image/") and x.get("ref")
             and not RE_NO_ES_EL_OBJETO.search(str(x.get("name") or ""))]
        b.sort(key=lambda x: (not x.get("primary"), x.get("position") or 0))
        return [{"url": DDB_IIIF.format(ref=x["ref"], lado=LADO_MAX), "licencia": licencia_corta(x.get("kind")) or rec["licencia"],
                 "fotografo": fotografo(x.get("name2")) or rec.get("fotografo")} for x in b]
    if rec["fuente"] == "Europeana":
        return [{"url": rec["imagen"], "licencia": rec["licencia"], "fotografo": None}] if rec.get("imagen") else []
    if rec["fuente"] == "Cleveland":
        return [{"url": u, "licencia": rec["licencia"], "fotografo": None} for u in rec.get("imagenes", [])]
    return []


def preparar(datos: bytes, destino: Path) -> tuple[int, int] | None:
    """Abre la imagen descargada, la endereza, la reduce a LADO_MAX px de lado largo y la guarda en WebP calidad CALIDAD."""
    from PIL import Image, ImageOps
    try:
        im = Image.open(io.BytesIO(datos))
        im.load()
    except Exception:
        return None
    im = ImageOps.exif_transpose(im).convert("RGB")
    if max(im.size) < LADO_MIN:
        return None
    im.thumbnail((LADO_MAX, LADO_MAX), Image.LANCZOS)
    destino.parent.mkdir(parents=True, exist_ok=True)
    im.save(destino, "WEBP", quality=CALIDAD, method=6)
    return im.size


# ----------------------------------------------------------------------------------------------------------------
# Textos de cada foto
# ----------------------------------------------------------------------------------------------------------------

def titulo_y_credito(c: dict, img: dict) -> tuple[str, str]:
    rec, num = c["rec"], c["rec"]["numero_fuente"]
    nota = f" (este número del museo agrupa {c['comparten']} quipus)" if c["confianza"] == "media" else ""
    foto = f" / Foto: {img['fotografo']}" if img.get("fotografo") else ""
    if rec["fuente"] == "DDB" and rec["familia"] == "berlin":
        return (f"Quipu {num}, Ethnologisches Museum de Berlín{nota}",
                f"Staatliche Museen zu Berlin, Ethnologisches Museum{foto} (vía Deutsche Digitale Bibliothek)")
    if rec["fuente"] == "DDB":
        return (f"Quipu {num}, Linden-Museum Stuttgart{nota}",
                f"Linden-Museum Stuttgart, Staatliches Museum für Völkerkunde{foto} (vía Deutsche Digitale Bibliothek)")
    if rec["fuente"] == "Europeana" and rec["tipo"] == "foto_archivo":
        nb = [formato_va(n) for n in sorted(numeros_berlin(rec["numero_fuente"]))]
        return (f"Foto de archivo del quipu {', '.join(nb)} del museo de Berlín, guardada en el Världskulturmuseet{nota}",
                "Världskulturmuseet, Gotemburgo (Statens museer för världskultur), vía Europeana")
    if rec["fuente"] == "Europeana":
        return (f"Quipu {num}, Världskulturmuseet de Gotemburgo{nota}",
                "Världskulturmuseet, Gotemburgo (Statens museer för världskultur), vía Europeana")
    if rec["fuente"] == "Cleveland":
        return (f"{rec.get('titulo_fuente') or 'Khipu'}, {num}{nota}",
                f"The Cleveland Museum of Art, {rec.get('credito_fuente') or 'Open Access'}, {num}")
    return (f"Quipu {num}{nota}", rec.get("proveedor") or rec["fuente"])


# ----------------------------------------------------------------------------------------------------------------
# Programa
# ----------------------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sin-descargar", action="store_true", help="solo empareja; usa lo que ya esté en el caché")
    ap.add_argument("--pausa", type=float, default=PAUSA_S, help="segundos entre pedidos a un mismo servicio")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    units = unidades()
    reg = registro()
    comparten = indice_comparten(reg)
    idx = fuentes()
    cands = emparejar(units, reg, comparten, idx)
    if args.sin_descargar:  # solo el emparejamiento: no toca demo/fotos/ ni el índice
        c = Counter()
        for u in units:
            for x in cands[u["unidad_id"]]:
                c[(u["grupo"], x["rec"]["fuente"], x["rec"]["tipo"], x["confianza"], bool(x["rec"].get("con_imagen")))] += 1
        con = Counter(u["grupo"] for u in units if cands[u["unidad_id"]])
        print("unidades:", dict(Counter(u["grupo"] for u in units)), "| con algún registro de museo:", dict(con))
        for k, n in sorted(c.items()):
            print(n, k)
        return 0
    dl = Descargas(pausa=args.pausa)

    fotos: dict[str, list[dict]] = {}
    enlaces: dict[str, str] = {}
    filas = []
    for u in units:
        uid = u["unidad_id"]
        lista, usadas = [], set()
        for c in cands[uid]:
            if len(lista) >= MAX_FOTOS:
                break
            for img in imagenes_de(c["rec"], dl):
                if len(lista) >= MAX_FOTOS:
                    break
                if not se_puede_mostrar(img["licencia"]) or img["url"] in usadas:
                    continue
                datos = dl.bytes(img["url"], CACHE / "crudo" / nombre_cache(img["url"], ".img"))
                if datos is None:
                    continue
                nombre = archivo_foto(u["base"], len(lista) + 1)
                tam = preparar(datos, DIR_FOTOS / nombre)
                if tam is None:
                    continue
                usadas.add(img["url"])
                titulo, credito = titulo_y_credito(c, img)
                lista.append({"archivo": f"fotos/{nombre}", "titulo": titulo, "credito": credito,
                              "licencia": img["licencia"], "fuente_url": c["rec"]["pagina"],
                              "ancho": tam[0], "alto": tam[1]})
                filas.append({"unidad_id": uid, "grupo": u["grupo"], "puesto": u["puesto"], "archivo": f"fotos/{nombre}",
                              "fuente": c["rec"]["fuente"], "tipo": c["rec"]["tipo"], "museo_registro": c["museo_registro"],
                              "numero_registro": c["numero_registro"], "de_donde": c["de_donde"],
                              "numero_fuente": c["rec"]["numero_fuente"], "numero_normalizado": c["numero"],
                              "quipus_con_ese_numero": c["comparten"], "confianza": c["confianza"],
                              "como_se_comprobo": ("mismo museo y mismo número de inventario"
                                                   + ("" if c["confianza"] == "alta" else "; el número agrupa varios quipus")),
                              "licencia": img["licencia"], "imagen_url": img["url"], "fuente_url": c["rec"]["pagina"]})
        if lista:
            fotos[uid] = lista
        else:
            pag = next((c["rec"]["pagina"] for c in cands[uid] if c["rec"].get("pagina")), None)
            if pag:
                enlaces[uid] = pag
                c0 = next(c for c in cands[uid] if c["rec"].get("pagina"))
                filas.append({"unidad_id": uid, "grupo": u["grupo"], "puesto": u["puesto"], "archivo": "",
                              "fuente": c0["rec"]["fuente"], "tipo": "solo_enlace", "museo_registro": c0["museo_registro"],
                              "numero_registro": c0["numero_registro"], "de_donde": c0["de_donde"],
                              "numero_fuente": c0["rec"]["numero_fuente"], "numero_normalizado": c0["numero"],
                              "quipus_con_ese_numero": c0["comparten"], "confianza": c0["confianza"],
                              "como_se_comprobo": "mismo museo y mismo número de inventario; sin imagen abierta",
                              "licencia": c0["rec"].get("licencia") or "", "imagen_url": "", "fuente_url": pag})

    # Fotos que ya no están en el índice (de una corrida anterior): se borran para que la carpeta calce con el índice
    DIR_FOTOS.mkdir(parents=True, exist_ok=True)
    en_indice = {Path(f["archivo"]).name for v in fotos.values() for f in v}
    for p in [*DIR_FOTOS.glob("*.jpg"), *DIR_FOTOS.glob("*.webp")]:   # también los JPG de la versión anterior
        if p.name not in en_indice:
            p.unlink()

    SALIDA_JSON.write_text(json.dumps({"DATOS_FOTOS": fotos, "DATOS_FOTOS_ENLACES": enlaces}, ensure_ascii=False),
                           encoding="utf-8")
    SALIDA_JS.write_text("// Generado por herramientas/fotos_quipus.py. No editar a mano.\n"
                         f"window.DATOS_FOTOS = {json.dumps(fotos, ensure_ascii=False)};\n"
                         f"window.DATOS_FOTOS_ENLACES = {json.dumps(enlaces, ensure_ascii=False)};\n", encoding="utf-8")
    DIR_REVISION.mkdir(parents=True, exist_ok=True)
    for viejo in ("emparejamiento.csv", "resumen.json"):  # de una versión anterior, que los dejaba junto a las fotos
        (DIR_FOTOS / viejo).unlink(missing_ok=True)
    with open(DIR_REVISION / "emparejamiento.csv", "w", encoding="utf-8", newline="") as f:
        cols = ["unidad_id", "grupo", "puesto", "archivo", "fuente", "tipo", "museo_registro", "numero_registro", "de_donde",
                "numero_fuente", "numero_normalizado", "quipus_con_ese_numero", "confianza", "como_se_comprobo",
                "licencia", "imagen_url", "fuente_url"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(filas)

    # Resumen (sin códigos: los grupos y los puestos de los candidatos bastan para el registro)
    grupo = {u["unidad_id"]: u for u in units}
    fotos_planas = [(uid, f) for uid, v in fotos.items() for f in v]
    conf = {(r["unidad_id"], r["archivo"]): r["confianza"] for r in filas if r["archivo"]}
    fuente_de = {(r["unidad_id"], r["archivo"]): r["fuente"] + (" (foto de archivo)" if r["tipo"] == "foto_archivo" else "")
                 for r in filas if r["archivo"]}
    resumen = {
        "unidades": dict(Counter(u["grupo"] for u in units)),
        "fotos": len(fotos_planas),
        "quipus_con_foto": dict(Counter(grupo[u]["grupo"] for u in fotos)),
        "quipus_solo_enlace": dict(Counter(grupo[u]["grupo"] for u in enlaces)),
        "fotos_por_fuente": dict(Counter(fuente_de[(uid, f["archivo"])] for uid, f in fotos_planas)),
        "fotos_por_licencia": dict(Counter(f["licencia"] for _, f in fotos_planas)),
        "fotos_por_confianza": dict(Counter(conf[(uid, f["archivo"])] for uid, f in fotos_planas)),
        "quipus_por_confianza_de_su_primera_foto": dict(Counter(conf[(uid, v[0]["archivo"])] for uid, v in fotos.items())),
        "top5": {f"candidato {u['puesto']}": ("foto" if u["unidad_id"] in fotos else "enlace" if u["unidad_id"] in enlaces else "nada")
                 + (f" ({conf[(u['unidad_id'], fotos[u['unidad_id']][0]['archivo'])]}, {len(fotos[u['unidad_id']])} fotos)"
                    if u["unidad_id"] in fotos else "")
                 for u in units if u["grupo"] == "top5"},
        "pedidos_red": dl.pedidos,
        "fallos_red": dl.fallos,
    }
    # los 20 primeros del ranking incluyen a los 5 candidatos: contarlos sobre la lista del ranking
    real = leer_json(RAIZ / "demo" / "datos" / "datos-real.json")
    ids20 = [x["unidad_id"] for x in real["ranking"]]
    resumen["top20_con_foto"] = sum(1 for i in ids20 if i in fotos)
    resumen["top20_solo_enlace"] = sum(1 for i in ids20 if i in enlaces)
    (DIR_REVISION / "resumen.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(resumen, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
