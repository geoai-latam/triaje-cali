"""
Descarga la verdad de referencia del IGAC y la sella.

La verdad de referencia no viaja con el repositorio: son registros de una red de
reportes, con direcciones, que el IGAC publica en su propio servicio. Este script
los baja de ahí a data/SELLADO/ y escribe el MANIFIESTO con su hash.

    capa 0 -> copernicus_pts.json  (21 puntos de Copernicus EMS con grado)
    capa 1 -> afectaciones.json    (338 poligonos de la red local)
    destruidos.json                (los 39 "Destruido"/"Destroyed", [lon, lat, etiqueta, obs])

Si el hash no coincide con el de la corrida original (abajo), el IGAC cambio la
capa despues del 4 de septiembre de 2026 y las cifras del README pueden moverse.

Regla: no se abre hasta la evaluacion (ver data/SELLADO/LEEME.txt).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from triaje.config import SELLADO          # noqa: E402
from triaje.sources import verdad          # noqa: E402

ORIGINAL = {
    "afectaciones.json": "21000a2b1dc1dde7915bfe25642774217459c977f2731798074bc005ac9208db",
    "copernicus_pts.json": "cadf857b4e9eb45e03ccdc3aa72a2e0be1f87cc941d78ee768e5caeb49b3a96e",
    "destruidos.json": "34095a92446fba10064a2f36feb35ec790fefafd83b8ac6bea0b5c342250b3b6",
}

LEEME = """VERDAD DE REFERENCIA - descargada con scripts/00b_referencia.py

NO ABRIR hasta la fase de evaluacion.
Estos archivos NO se usan para: elegir el AOI, fijar grid_size, fijar umbrales,
calibrar el prompt, ni decidir cuando parar. Solo para puntuar el resultado ya congelado.

CONTAMINACION DECLARADA - sitios ya vistos durante el desarrollo, quemados como dev set:
  coper_a, coper_b, huv, imbanaco, mantis, twintowers, cantabria, limonar
Excluidos de la metrica principal.
"""


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    SELLADO.mkdir(parents=True, exist_ok=True)
    cop = verdad(0)
    afe = verdad(1)
    for nombre, capa in (("capa 0", cop), ("capa 1", afe)):
        if "error" in capa or not capa.get("features"):
            print(f"FALLA  el servicio del IGAC no devolvio la {nombre}: {str(capa.get('error', 'sin features'))[:200]}")
            print("       No se escribe nada. Vuelve a intentarlo mas tarde: el servicio a veces cae.")
            return 1
    (SELLADO / "copernicus_pts.json").write_text(json.dumps(cop, ensure_ascii=False), encoding="utf-8")
    (SELLADO / "afectaciones.json").write_text(json.dumps(afe, ensure_ascii=False), encoding="utf-8")

    destr = []
    for f in cop.get("features", []):
        if f["attributes"].get("damage_gra") == "Destroyed":
            g = f["geometry"]
            destr.append([g["x"], g["y"], "COPERNICUS Destroyed", f["attributes"].get("info", "")])
    for f in afe.get("features", []):
        a = f["attributes"]
        if a.get("Concepto") == "Destruido":
            destr.append([a["Coord_X"], a["Coord_Y"], "LOCAL Destruido", a.get("obs", "")])
    (SELLADO / "destruidos.json").write_text(json.dumps(destr, ensure_ascii=False), encoding="utf-8")
    (SELLADO / "LEEME.txt").write_text(LEEME, encoding="utf-8")

    lineas, iguales = [], 0
    for nombre, h0 in ORIGINAL.items():
        h = sha(SELLADO / nombre)
        lineas.append(f"{h} *{nombre}")
        iguales += h == h0
        print(f"{'igual' if h == h0 else 'DISTINTO'}  {nombre}")
    (SELLADO / "MANIFIESTO.txt").write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print(f"{len(cop.get('features', []))} puntos Copernicus, {len(afe.get('features', []))} poligonos, {len(destr)} destruidos")
    if iguales < len(ORIGINAL):
        print("Aviso: la capa del IGAC no es byte a byte la de la corrida original; las cifras pueden moverse.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
