"""
Paso 1.2c — Union de Overture y Microsoft, deduplicada.

Por que no basta ninguno solo, medido sobre el mismo terreno:

  - En la zona densa de prueba Overture tiene 30.157 huellas contra 19.320 de
    Microsoft. Parece mejor.
  - Pero el 15 % de las de Microsoft no tienen ninguna de Overture a menos de
    10 m: son huecos reales de Overture.
  - Y la inspeccion visual en una zona de baja densidad muestra lo contrario:
    Microsoft traza casi todos los edificios y Overture apenas aparece.

La razon es estructural. Overture es una union de fuentes -- OSM, Microsoft,
Google, Esri -- asi que su cobertura hereda la desigualdad de OSM: densa donde
hay mapeo comunitario, pobre donde no. Microsoft es un extractor unico corriendo
de forma uniforme; peor en el core, mejor en la periferia.

Un punto ciego no se ve en el resultado. Un edificio sin huella nunca entra al
ranking, y su ausencia no deja rastro. Por eso se unen: cuesta un 9 % mas de
computo y elimina un sesgo medido.

Ambas versiones son ANTERIORES al sismo -- Overture 2026-07-22, Microsoft
2026-02-03 -- asi que ninguna codifica la respuesta.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pyproj import Transformer                                  # noqa: E402
from scipy.spatial import cKDTree                               # noqa: E402
from shapely import wkt as swkt                                 # noqa: E402
from shapely.geometry import Point, shape                       # noqa: E402
from shapely.ops import transform as stransform                 # noqa: E402

from triaje.config import RAW                                   # noqa: E402

R_DEDUP = 10.0          # dos centroides a menos de esto son el mismo edificio


def main() -> int:
    t = Transformer.from_crs("EPSG:4326", "EPSG:9377", always_xy=True)
    solape = swkt.loads((RAW / "solape_real.wkt").read_text())

    ov = pd.read_parquet(RAW / "huellas_solape.parquet")
    ov = ov.assign(fuente="overture")
    print(f"Overture (ya recortado al solape)   {len(ov):,}")

    ms_rows = []
    with gzip.open(RAW / "ms_cali.csv.gz", "rt", encoding="utf-8") as fh:
        for linea in fh:
            linea = linea.strip()
            if not linea.startswith("{"):
                continue
            try:
                g = shape(json.loads(linea)["geometry"])
            except Exception:                                    # noqa: BLE001
                continue
            g9 = stransform(lambda x, y, z=None: t.transform(x, y), g)
            c = g9.centroid
            if not solape.contains(c):
                continue
            mnx, mny, mxx, mxy = g9.bounds
            ms_rows.append(dict(id=None, cx=c.x, cy=c.y,
                                area_m2=g9.area,
                                ancho_m=min(mxx - mnx, mxy - mny),
                                wkt=g9.wkt, fuente="microsoft",
                                height=np.nan, num_floors=np.nan,
                                **{"class": None, "subtype": None,
                                   "roof_shape": None}))
    ms = pd.DataFrame(ms_rows)
    print(f"Microsoft dentro del solape         {len(ms):,}")

    # dedup: se conservan TODAS las de Overture y solo las de MS sin pareja
    kv = cKDTree(ov[["cx", "cy"]].values)
    d, _ = kv.query(ms[["cx", "cy"]].values)
    nuevas = ms[d > R_DEDUP].copy()
    print(f"\nde Microsoft, sin pareja a {R_DEDUP:.0f} m    {len(nuevas):,}"
          f"   ({100*len(nuevas)/len(ms):.1f} % de MS)")

    cols = [c for c in ov.columns if c in nuevas.columns]
    union = pd.concat([ov[cols], nuevas[cols]], ignore_index=True)
    union.to_parquet(RAW / "huellas_union.parquet")

    print(f"\n{'='*56}")
    print(f"  UNION           {len(union):,}")
    print(f"    overture      {int((union.fuente=='overture').sum()):,}"
          f"   ({100*(union.fuente=='overture').mean():.1f} %)")
    print(f"    microsoft     {int((union.fuente=='microsoft').sum()):,}"
          f"   ({100*(union.fuente=='microsoft').mean():.1f} %)")
    print(f"  aumento sobre Overture solo   +{100*len(nuevas)/len(ov):.1f} %")
    print(f"{'='*56}")
    print(f"\n  ancho mediano   overture {union[union.fuente=='overture'].ancho_m.median():5.1f} m"
          f"   ·  microsoft {union[union.fuente=='microsoft'].ancho_m.median():5.1f} m")
    print(f"  barrido: {2*len(union):,} inferencias "
          f"~ {2*len(union)/190/60:.0f} min a 190 img/s")
    print(f"\n  -> {RAW/'huellas_union.parquet'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
