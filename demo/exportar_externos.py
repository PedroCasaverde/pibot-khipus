"""Arma `demo/datos/datos-externos.json` y `.js` (fuera de git) desde `salidas/externos/externos_demo.json`.

Los quipus externos son los del Khipu Field Guide 2026 que no están en el corpus oficial (`herramientas/externos_kfg.py`,
registro `etapas/registros/externos-kfg.md`). Exploratorio y posterior: no entran al ranking ni al top 5. La demo los muestra
en PiBot detrás del botón «+ 71 khipus del Khipu Field Guide»; si el archivo no está, el botón no aparece.

Uso:  python -I demo/exportar_externos.py

Antes de escribir comprueba que ningún externo tenga el código de una ficha o de un quipu del corpus oficial.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
ORIGEN = RAIZ / "salidas" / "externos" / "externos_demo.json"
LIMPIOS = RAIZ / "salidas" / "limpios" / "quipus_limpios.parquet"
DESTINO = RAIZ / "demo" / "datos"


def codigos_corpus() -> tuple[set[str], set[str]]:
    of = pd.read_parquet(LIMPIOS, columns=["codigo_qu", "codigo_kh"])
    return set(of["codigo_kh"]), set(of["codigo_qu"])


def armar(origen: dict, kh: set[str], qu: set[str]) -> dict:
    malos = [e["codigo_kfg"] for e in origen["externos"]
             if e["codigo_kfg"] in kh or e["unidad_id"].split("/")[0] in qu or e["unidad_id"].split("/")[-1] in kh]
    if malos:
        raise SystemExit(f"{len(malos)} externos tienen el código de una ficha del corpus: no se exporta")
    if len(origen["externos"]) != origen["n_externos"]:
        raise SystemExit("externos_demo.json no trae todos los externos que dice")
    sys.path.insert(0, str(RAIZ))
    from herramientas.vf01 import region  # noqa: E402  (la regla del filtro «Región» de PiBot, la misma de VF-01)
    paq = dict(origen)
    paq["externos"] = [dict(e, region=region(e.get("procedencia"))) for e in origen["externos"]]
    paq["meta"] = {"generado_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                   "fuente": "salidas/externos/externos_demo.json (herramientas/externos_kfg.py)",
                   "exploratorio": True, "region": "herramientas/vf01.py, region(), sobre la procedencia"}
    return paq


def main() -> int:
    if not ORIGEN.exists():
        raise SystemExit(f"Falta {ORIGEN}: corre primero herramientas/externos_kfg.py")
    origen = json.loads(ORIGEN.read_text(encoding="utf-8"))
    paq = armar(origen, *codigos_corpus())
    texto = json.dumps(paq, ensure_ascii=False, separators=(",", ":"))
    DESTINO.mkdir(parents=True, exist_ok=True)
    (DESTINO / "datos-externos.json").write_text(texto, encoding="utf-8")
    (DESTINO / "datos-externos.js").write_text("// Generado por demo/exportar_externos.py. No editar a mano.\n"
                                               f"window.DEMO_EXTERNOS = {texto};\n", encoding="utf-8")
    print(f"datos-externos: {len(paq['externos'])} quipus externos ({len(texto) / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
