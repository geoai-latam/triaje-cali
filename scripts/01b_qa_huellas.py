"""
Paso 1.2b — Recorte al AOI real y control de calidad de las huellas.

La consulta a Overture se hace con un bbox en lat/lon, que es mayor que el
rectangulo del solape en EPSG:9377: reproyectar un rectangulo da una figura
rotada, y el envolvente sobra por los cuatro lados. Aqui se recorta.

Y se mide lo que decide el diseno: el tamano de las huellas. Con el
desplazamiento por relieve medido, la fraccion de techo que cae dentro de su
propia huella depende del ancho del edificio:

    ancho   d=0,76 m   d=2,52 m   d=4,80 m
      8 m      87 %       60 %       33 %
     20 m      95 %       83 %       69 %
     60 m      98 %       94 %       89 %

Por eso la estratificacion en tres regimenes no es opcional.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pyproj import Transformer                                  # noqa: E402
from shapely import wkt as swkt                                 # noqa: E402
from shapely.ops import transform as stransform                 # noqa: E402

from triaje.config import P, RAW, aoi_9377                      # noqa: E402


def fraccion_techo(ancho_m: float, d_m: float) -> float:
    """Fraccion del techo dentro de la huella, offset a 45 grados."""
    c = d_m / np.sqrt(2)
    if c >= ancho_m:
        return 0.0
    return float(((ancho_m - c) / ancho_m) ** 2)


def main() -> int:
    src = RAW / f"huellas_{P['huellas']['release'].replace('.', '_')}.parquet"
    df = pd.read_parquet(src)
    print(f"leidas {len(df):,} huellas de {src.name}\n")

    aoi = aoi_9377()
    t = Transformer.from_crs("EPSG:4326", f"EPSG:{P['aoi']['crs']}", always_xy=True)

    geoms, areas, anchos, cx, cy = [], [], [], [], []
    for w in df["wkt"]:
        g = stransform(lambda x, y, z=None: t.transform(x, y), swkt.loads(w))
        c = g.centroid
        geoms.append(g); cx.append(c.x); cy.append(c.y)
        areas.append(g.area)
        mnx, mny, mxx, mxy = g.bounds
        anchos.append(min(mxx - mnx, mxy - mny))   # lado menor del envolvente

    df["cx"], df["cy"] = cx, cy
    df["area_m2"], df["ancho_m"] = areas, anchos

    dentro = ((df.cx >= aoi[0]) & (df.cx <= aoi[2]) &
              (df.cy >= aoi[1]) & (df.cy <= aoi[3]))
    fuera = int((~dentro).sum())
    df = df[dentro].reset_index(drop=True)

    print(f"recorte al AOI real  ->  {len(df):,} dentro,  {fuera:,} descartadas "
          f"({100*fuera/(len(df)+fuera):.1f} % de sobra del bbox)\n")

    a = df["ancho_m"].values
    print("ANCHO DE HUELLA (lado menor del envolvente)")
    for q in (10, 25, 50, 75, 90, 99):
        print(f"   p{q:<3} {np.percentile(a, q):7.1f} m")
    print(f"   media {a.mean():6.1f} m")

    print("\nFRACCION DE TECHO DENTRO DE LA HUELLA, por regimen medido")
    print(f"   {'':>22}{'d=0,76 m':>11}{'d=2,52 m':>11}{'d=4,80 m':>11}")
    for etiqueta, ancho in (("p25", np.percentile(a, 25)),
                            ("mediana", np.percentile(a, 50)),
                            ("p75", np.percentile(a, 75))):
        f = [fraccion_techo(ancho, d) for d in (0.76, 2.52, 4.80)]
        print(f"   {etiqueta:>10} ({ancho:5.1f} m) "
              f"{100*f[0]:9.0f} %{100*f[1]:9.0f} %{100*f[2]:9.0f} %")

    print("\nAREA")
    print(f"   mediana {np.median(df.area_m2):8.1f} m2"
          f"   ·  p90 {np.percentile(df.area_m2, 90):8.1f} m2")
    chico = int((df.area_m2 < 30).sum())
    print(f"   menores de 30 m2: {chico:,} ({100*chico/len(df):.1f} %)"
          "   <- probable ruido o cobertizos")

    print("\nATRIBUTOS")
    for c in ("height", "num_floors", "class"):
        k = df[c].notna().sum()
        print(f"   {c:<12} {k:>8,}  ({100*k/len(df):4.1f} %)")

    salida = RAW / "huellas_aoi.parquet"
    df.drop(columns=["wkt"]).assign(wkt=[g.wkt for g in
                                         np.array(geoms, dtype=object)[dentro.values]]
                                    ).to_parquet(salida)
    print(f"\n-> {salida}")
    print(f"   {len(df):,} huellas en EPSG:{P['aoi']['crs']}, listas para recortar chips")
    print(f"   barrido estimado: {2*len(df):,} inferencias "
          f"~ {2*len(df)/190/60:.0f} min a 190 img/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
