"""Corre las configuraciones de la etapa 4 en los tres tamaños (mínima → mediana → completa) y agrega cada una.

Uso:  python herramientas/correr_4.py [patrón ...]       (sin patrón: todas las `configs/E4-*.yaml`, en el orden de abajo)

Se salta un tamaño que ya está `completo` en `salidas/experimentos/`. Si un tamaño falla, no pasa al siguiente de esa
configuración (REGLAS §3) y sigue con la próxima. Bitácora: `salidas/logs4/correr_4.log`.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
PY = sys.executable
LOG = RAIZ / "salidas" / "logs4" / "correr_4.log"
ORDEN = ["-fijas", "-bc", "-senuelos", "-ampliado", "-sens-"]


def _orden(p: Path) -> tuple:
    n = p.stem
    entrada = any(x in n for x in ("N3-01", "N0-02", "N1-24"))
    for i, s in enumerate(ORDEN):
        if s in n:
            return (i, 0 if entrada else 1, n)
    return (9, 1, n)


def _completo(exp: str, tamano: str) -> bool:
    r = RAIZ / "salidas" / "experimentos" / f"{exp}-{tamano}.json"
    return r.exists() and json.loads(r.read_text(encoding="utf-8")).get("estado") == "completo"


def log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    linea = f"{time.strftime('%H:%M:%S')} {msg}"
    print(linea, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(linea + "\n")


def correr(cfg: Path) -> bool:
    exp = cfg.stem
    for t in ("minima", "mediana", "completa"):
        if _completo(exp, t):
            log(f"{exp} {t}: ya estaba completo")
            continue
        t0 = time.time()
        for mod in ("ejecutar", "agregar"):
            r = subprocess.run([PY, "-m", f"quipu_lab.{mod}", str(cfg.relative_to(RAIZ)), "--tamano", t], cwd=RAIZ,
                               capture_output=True, text=True, encoding="utf-8", errors="replace")
            if r.returncode != 0:
                log(f"{exp} {t}: FALLÓ {mod}: {(r.stderr or r.stdout)[-800:]}")
                return False
        log(f"{exp} {t}: completo en {time.time() - t0:.0f} s")
    return True


def main(argv: list[str]) -> int:
    cfgs = sorted((RAIZ / "configs").glob("E4-*.yaml"), key=_orden)
    if argv:
        cfgs = [c for c in cfgs if any(a in c.stem for a in argv)]
    log(f"inicio: {len(cfgs)} configuraciones")
    malos = [c.stem for c in cfgs if not correr(c)]
    log(f"fin: {len(cfgs) - len(malos)} bien, {len(malos)} con fallas {malos}")
    return 1 if malos else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
