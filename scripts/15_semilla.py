"""
Paso 0' -- Arranque sin etiquetas: elegir celdas semilla con el ShakeMap del USGS.

Pregunta: si no existieran los 171 reportes, se llegaria a los colapsos?
Aqui no se usa ninguna etiqueta. Solo:
  1. el ShakeMap del evento (publico, ~30 min despues del sismo): PSA 0,3 s en
     el centro de cada celda de 250 m con >= 10 edificios;
  2. el 25 % de celdas con mayor sacudida = zona de busqueda;
  3. una muestra aleatoria de N celdas de esa zona, semilla fija.
Esas celdas las lee el LLM (13_cuadricula.py con CELDAS=...), y lo que marque con
confianza alta se vuelve la etiqueta semilla de la sonda (16_bootstrap.py).

Medido en Cali (2026-10-14, solo para evaluar, no para elegir): el 25 % de celdas
con mayor PSA 0,3 s contiene 15 de los 20 destruidos; el 2,5 % superior, 0.
Sirve para acotar la zona, no para ubicar edificios.

uso: python scripts/15_semilla.py [N=40] [fraccion=0.25]
"""
from __future__ import annotations

import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from triaje.config import DATA, OUTPUTS                # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
FRAC = float(sys.argv[2]) if len(sys.argv) > 2 else 0.25
EVENTO = "us6000tjl2"                                  # M 7,4 San Jose del Palmar, 10 ago 2026
SM = DATA / "raw" / "shakemap"
OUT = OUTPUTS / "semilla"
OUT.mkdir(parents=True, exist_ok=True)
SEMILLA = 20261014


def bajar_shakemap() -> None:
    if (SM / "psa0p3_mean.flt").exists():
        return
    SM.mkdir(parents=True, exist_ok=True)
    url = f"https://earthquake.usgs.gov/fdsnws/event/1/query?eventid={EVENTO}&format=geojson"
    ev = json.loads(urllib.request.urlopen(url).read().decode("utf-8"))
    z = ev["properties"]["products"]["shakemap"][0]["contents"]["download/raster.zip"]["url"]
    urllib.request.urlretrieve(z, SM / "raster.zip")
    zipfile.ZipFile(SM / "raster.zip").extractall(SM)


def muestrear(nombre: str, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    h = dict(l.split() for l in (SM / f"{nombre}.hdr").read_text().splitlines() if l.strip())
    nc, nr = int(h["NCOLS"]), int(h["NROWS"])
    dx, dy = float(h["XDIM"]), float(h["YDIM"])
    x0, ytop = float(h["ULXMAP"]) - dx / 2, float(h["ULYMAP"]) + dy / 2     # ULXMAP = centro del pixel
    a = np.fromfile(SM / f"{nombre}.flt", dtype="<f4").reshape(nr, nc)
    return a[((ytop - lat) / dy).astype(int), ((lon - x0) / dx).astype(int)]


def main() -> int:
    import arcpy
    bajar_shakemap()
    # solo geometria: cuantas huellas hay por celda (nada de etiquetas)
    r = pd.read_parquet(OUTPUTS / "ranking.parquet", columns=["cx", "cy"])
    c = (r.assign(gx=(r.cx // 250).astype(int), gy=(r.cy // 250).astype(int))
          .groupby(["gx", "gy"]).size().rename("n").reset_index())
    c = c[c.n >= 10].reset_index(drop=True)
    s9377, s4326 = arcpy.SpatialReference(9377), arcpy.SpatialReference(4326)
    ll = [arcpy.PointGeometry(arcpy.Point(x * 250 + 125, y * 250 + 125), s9377).projectAs(s4326).firstPoint
          for x, y in zip(c.gx, c.gy)]
    lon, lat = np.array([p.X for p in ll]), np.array([p.Y for p in ll])
    for n in ("psa0p3_mean", "mmi_mean", "pgv_mean"):
        c[n] = muestrear(n, lon, lat)
    corte = c.psa0p3_mean.quantile(1 - FRAC)
    c["zona_busqueda"] = c.psa0p3_mean >= corte
    zona = c[c.zona_busqueda]
    sel = zona.sample(N, random_state=SEMILLA)
    c.to_csv(OUT / "celdas_shakemap.csv", index=False)
    sel[["gx", "gy", "n", "psa0p3_mean"]].to_csv(OUT / "celdas_semilla.csv", index=False)
    print(f"celdas con >=10 edificios: {len(c):,}  ·  zona de busqueda ({FRAC:.0%} con mayor PSA 0,3 s): "
          f"{len(zona):,} celdas = {len(zona) * 0.0625:.1f} km2, {zona.n.sum():,} edificios")
    print(f"semilla: {N} celdas al azar (semilla {SEMILLA}), {sel.n.sum():,} edificios, {N * 25} recuadros")
    print(f"-> {OUT / 'celdas_semilla.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
