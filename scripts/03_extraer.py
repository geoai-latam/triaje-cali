"""
Paso 1.4 — Descarga de bloques. NO se materializan los chips.

POR QUE BLOQUES Y NO CHIPS
Pedir un chip por edificio serian 305.388 peticiones: a un segundo cada una,
85 horas solo de latencia. Y guardarlos serian ~30 GB en un tercio de millon
de archivos. Los bloques son lo caro de traer; cortar de ellos es gratis, y
asi la Fase 2 puede probar variantes de resolucion sin volver a descargar.

Se descargan solo los 406 bloques que contienen edificios -- de 744 que cubren
el rectangulo, 338 estan vacios porque el vuelo de 2026 cubre 226 km2 de los
434 del envolvente. Medido: 13,7 MB por bloque en 2022 y 8,0 MB en 2026.

INTERCALADO PRE/POST
El proceso muere por memoria del sistema cada pocas decenas de bloques (la
maquina tenia 3,8 GB libres de 32, con un juego ocupando 2 GB). Bajando primero
toda una fecha quedaron 152 bloques de 2022 contra 3 de 2026: cero pares
utilizables. Alternando, cada muerte deja un frente parejo y lo hecho sirve.

Reanudable y en streaming: si el bloque existe no se vuelve a pedir, y la
respuesta va a disco en trozos sin sostenerse en memoria.

    python scripts/03_extraer.py --prueba     # 3 pares
    python scripts/03_extraer.py              # todo
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from triaje.config import RAW, aoi_9377                         # noqa: E402
from triaje.sources import Orto                                 # noqa: E402


def bloques_con_edificios(orto: Orto, df: pd.DataFrame) -> list[dict]:
    """Solo los bloques que contienen al menos una huella."""
    out = []
    for i, (bb, sz) in enumerate(orto.bloques(aoi_9377())):
        m = ((df.cx >= bb[0]) & (df.cx < bb[2]) &
             (df.cy >= bb[1]) & (df.cy < bb[3]))
        if int(m.sum()):
            out.append(dict(i=i, bbox=list(bb), size=list(sz)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prueba", action="store_true")
    a = ap.parse_args()

    # solo las columnas necesarias: el parquet completo son ~150 MB
    df = pd.read_parquet(RAW / "huellas_union.parquet", columns=["cx", "cy"])

    ortos = {k: Orto.cargar(k) for k in ("pre", "post")}
    listas = {k: bloques_con_edificios(o, df) for k, o in ortos.items()}
    if a.prueba:
        listas = {k: v[:3] for k, v in listas.items()}
    for k in listas:
        (RAW / "bloques" / k).mkdir(parents=True, exist_ok=True)

    n = max(len(v) for v in listas.values())
    print(f"pre {len(listas['pre'])} bloques  ·  post {len(listas['post'])}"
          f"  ·  intercalados", flush=True)

    mb = {"pre": 0.0, "post": 0.0}
    bajados = saltados = 0
    t0 = time.time()
    for k in range(n):
        for clave in ("pre", "post"):
            bl = listas[clave]
            if k >= len(bl):
                continue
            b = bl[k]
            f = RAW / "bloques" / clave / f"b{b['i']:05d}.jpg"
            if f.exists() and f.stat().st_size > 1000:
                mb[clave] += f.stat().st_size / 1e6
                saltados += 1
                continue
            try:
                ortos[clave].export_a_disco(tuple(b["bbox"]), tuple(b["size"]), f)
            except Exception as e:                               # noqa: BLE001
                print(f"   [{clave}] b{b['i']:05d} FALLO {type(e).__name__}",
                      flush=True)
                continue
            mb[clave] += f.stat().st_size / 1e6
            bajados += 1
            if bajados % 20 == 0:
                dt = time.time() - t0
                pend = max(2 * n - 2 * (k + 1) - 0, 0)
                falta = pend * dt / max(bajados, 1)
                print(f"   par {k+1:>4}/{n}   "
                      f"pre {mb['pre']/1000:4.2f} GB  post {mb['post']/1000:4.2f} GB"
                      f"   faltan ~{falta/60:.0f} min", flush=True)

    total = (time.time() - t0) / 60
    print(f"\n   pre {mb['pre']/1000:.2f} GB   post {mb['post']/1000:.2f} GB")
    print(f"   {bajados} nuevos, {saltados} ya estaban   ·   {total:.1f} min")
    print("   los chips se cortan de estos bloques cuando hagan falta.")
    print("   No se escribe indice: chips.cargar_indice() lo deriva del disco,")
    print("   asi no queda desincronizado si el proceso muere a medias.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
