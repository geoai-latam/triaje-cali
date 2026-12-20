"""
Paso 1a — Huellas de Overture sobre el AOI completo.

Version 2026-07-22.0, ANTERIOR al sismo del 10 de agosto. La del 19 de agosto
trae 258 edificios mas en la zona danada: Overture ingiere OSM, hubo mapeo
post-evento, y esas huellas podrian estar codificando la respuesta.

Overture y OSM trazan TECHOS, no lotes -- estan digitalizados desde imagen
aerea. Para agrupar embeddings sobre lo que la camara vio, es justo lo que
hace falta. Un poligono catastral marcaria donde termina la propiedad, no
donde esta el techo en la foto.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pyproj import Transformer                                  # noqa: E402

from triaje.config import P, RAW, aoi_9377                      # noqa: E402
from triaje.sources import huellas                              # noqa: E402


def main() -> int:
    aoi = aoi_9377()
    # rasterio._warp no carga su DLL en el entorno de Pro (choca con el GDAL
    # de ArcGIS); pyproj si. Se transforman las cuatro esquinas y se toma el
    # envolvente: reproyectar un rectangulo da una figura rotada.
    t = Transformer.from_crs(f"EPSG:{P['aoi']['crs']}", "EPSG:4326", always_xy=True)
    esquinas = [t.transform(x, y)
                for x in (aoi[0], aoi[2]) for y in (aoi[1], aoi[3])]
    w = min(c[0] for c in esquinas); e = max(c[0] for c in esquinas)
    s = min(c[1] for c in esquinas); n = max(c[1] for c in esquinas)
    print(f"AOI  {aoi}  (EPSG:{P['aoi']['crs']})")
    print(f"     {w:.5f} {s:.5f} {e:.5f} {n:.5f}  (EPSG:4326)")
    print(f"release  {P['huellas']['release']}  <- anterior al sismo\n")

    print("consultando Overture (~1-2 min)...")
    df = huellas((w, s, e, n))

    salida = RAW / f"huellas_{P['huellas']['release'].replace('.', '_')}.parquet"
    df.to_parquet(salida)

    km2 = (aoi[2] - aoi[0]) * (aoi[3] - aoi[1]) / 1e6
    print(f"\n  edificios         {len(df):,}")
    print(f"  densidad          {len(df)/km2:.0f} / km2  (sobre {km2:.0f} km2)")
    for c in ("height", "num_floors"):
        k = df[c].notna().sum()
        print(f"  con {c:<12}  {k:,}  ({100*k/max(len(df),1):.1f} %)")
    print(f"\n  -> {salida}")

    if df["num_floors"].notna().mean() < 0.10:
        print("\n  Nota: Overture casi no trae altura. La altura por edificio")
        print("  sale de la longitud de sombra (ver scripts/02_solar.py), que")
        print("  es lo que vuelve calculable el desplazamiento por relieve.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
