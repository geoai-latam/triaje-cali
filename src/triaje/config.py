"""Carga de los parametros congelados y rutas del proyecto."""
from __future__ import annotations

import hashlib
from pathlib import Path

import yaml

RAIZ = Path(__file__).resolve().parents[2]
CONFIG = RAIZ / "config" / "params.yaml"

DATA = RAIZ / "data"
RAW = DATA / "raw"
CHIPS = DATA / "chips"
VECTORS = DATA / "vectors"
SELLADO = DATA / "SELLADO"
OUTPUTS = RAIZ / "outputs"

for d in (RAW, CHIPS, VECTORS, OUTPUTS):
    d.mkdir(parents=True, exist_ok=True)

with CONFIG.open(encoding="utf-8") as fh:
    P = yaml.safe_load(fh)


def hash_config() -> str:
    """
    SHA-256 de params.yaml.

    Se registra junto al ranking congelado: es la prueba de que los parametros
    no se movieron despues de ver la respuesta.
    """
    return hashlib.sha256(CONFIG.read_bytes()).hexdigest()


def aoi_9377() -> tuple[float, float, float, float]:
    a = P["aoi"]
    return a["xmin"], a["ymin"], a["xmax"], a["ymax"]


def sello_intacto() -> bool:
    """Comprueba que la verdad de referencia no se ha tocado."""
    man = SELLADO / "MANIFIESTO.txt"
    if not man.exists():
        return False
    for linea in man.read_text(encoding="utf-8").splitlines():
        if not linea.strip():
            continue
        esperado, nombre = linea.split(None, 1)
        f = SELLADO / nombre.strip().lstrip("*")
        if not f.exists():
            return False
        if hashlib.sha256(f.read_bytes()).hexdigest() != esperado:
            return False
    return True
