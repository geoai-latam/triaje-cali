"""
Paso 2.0 — Traer DINOv3 desde el .dlpk de Esri.

El paquete de Living Atlas es publico y se baja anonimo: 1,21 GB. Dentro hay
tres cosas que importan, verificadas byte a byte:

  dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth   1.213.059.235 B
  DINOv3.py                                     la funcion raster de Esri
  dino-hub/dinov3/**                            copia del repo de Meta

El hash `eadcf0ff` corresponde a la rama SAT493M de dinov3_vitl16() en el repo
de Meta (LVD1689M seria `8aa4cbdd`). Es ViT-L/16: 300 M de parametros, 1024
dimensiones, entrada de 256 px y parche de 16.

Bajar de aqui y no de HuggingFace tiene una ventaja practica -- HF exige
aceptar la licencia y dar datos de contacto -- pero la licencia DINOv3 de Meta
aplica igual. Son los mismos pesos.

    python scripts/04_modelo.py
"""
from __future__ import annotations

import sys
import time
import zipfile
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from triaje.config import P, RAW                                # noqa: E402

URL = ("https://www.arcgis.com/sharing/rest/content/items/"
       f"{P['modelo']['dlpk_item']}/data")


def descargar(destino: Path) -> Path:
    if destino.exists() and destino.stat().st_size > 1_000_000_000:
        print(f"  ya esta: {destino.name}  {destino.stat().st_size/1e9:.2f} GB")
        return destino
    print(f"  bajando {URL}", flush=True)
    t0 = time.time()
    n = 0
    # streaming: nunca 1,2 GB en memoria
    with requests.get(URL, stream=True, timeout=300,
                      headers={"User-Agent": "triaje-cali/0.1"}) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(destino, "wb") as fh:
            for trozo in r.iter_content(chunk_size=4 << 20):
                fh.write(trozo)
                n += len(trozo)
                if n % (200 << 20) < (4 << 20):
                    pct = 100 * n / total if total else 0
                    print(f"   {n/1e9:.2f} GB  {pct:5.1f} %  "
                          f"{n/1e6/(time.time()-t0):.0f} MB/s", flush=True)
    print(f"  {n/1e9:.2f} GB en {(time.time()-t0)/60:.1f} min")
    return destino


def main() -> int:
    dest = RAW / "dinov3"
    dest.mkdir(parents=True, exist_ok=True)
    dlpk = dest / "dinov3.dlpk"

    descargar(dlpk)

    print("\n  extrayendo...")
    with zipfile.ZipFile(dlpk) as z:
        nombres = z.namelist()
        print(f"  {len(nombres)} entradas en el paquete")
        z.extractall(dest)

    pth = next(dest.rglob("*sat493m*.pth"), None)
    hub = next((p for p in dest.rglob("dino-hub") if p.is_dir()), None)
    emd = next(dest.rglob("*.emd"), None)

    print(f"\n  pesos  {pth.name if pth else 'NO ENCONTRADO'}"
          f"  {pth.stat().st_size/1e9:.2f} GB" if pth else "  pesos NO ENCONTRADOS")
    print(f"  hub    {hub if hub else 'NO ENCONTRADO'}")
    if emd:
        import json
        d = json.loads(emd.read_text(encoding="utf-8"))
        print(f"\n  .emd declara:")
        for k in ("ModelType", "ImageHeight", "ImageWidth", "PatchSize",
                  "ExtractBands", "ImageSpaceUsed"):
            if k in d:
                print(f"     {k:<16} {d[k]}")
        # comprobacion contra lo que tenemos congelado en params
        if d.get("ImageHeight") != P["modelo"]["entrada_px"]:
            print(f"  !! params dice entrada_px={P['modelo']['entrada_px']} "
                  f"pero el .emd dice {d.get('ImageHeight')}")
        if d.get("PatchSize") != P["modelo"]["patch"]:
            print(f"  !! params dice patch={P['modelo']['patch']} "
                  f"pero el .emd dice {d.get('PatchSize')}")
    return 0 if (pth and hub) else 1


if __name__ == "__main__":
    raise SystemExit(main())
