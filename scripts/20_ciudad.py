"""
Replica en otra ciudad del mismo sismo. Primera: Buenaventura.

Pregunta: la metodologia de Cali funciona en una ciudad que no se uso para
disenarla? Buenaventura es puerto, con palafitos y madera; Cali no.

  post  IGAC ortoBuenaventura, 13 ago 2026, 10 cm, RGB+NIR
  pre   IGAC orto76109buenaventura, 3 nov 2023, 8 cm (se pide a 10 cm)
  huellas  Microsoft Global ML Buildings 2026-02-03 (anterior al sismo)
  verdad   IGAC afectacionbuenaventura_emergenciachoco: Destruido / Afectado /
           Por Confirmar. Solo se usa para MEDIR, y para simular los primeros
           k colapsos reportados.

Etapas, cada una con cache en data/ciudades/<ciudad>/:
  huellas -> bloques post -> embeddings post (CLS DINOv3, chip 25,6 m) -> verdad

uso: python scripts/20_ciudad.py [etapa]     etapa = huellas|bloques|embed|verdad|todo
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from triaje.chips import Bloque                                   # noqa: E402
from triaje.config import P, RAW                                  # noqa: E402

CIUDAD = "buenaventura"
POST = "https://mapas2.igac.gov.co/image2/rest/services/orto/ortoBuenaventura/ImageServer"
PRE = "https://mapas2.igac.gov.co/image2/rest/services/orto/orto76109buenaventura/ImageServer"
VERDAD = "https://sigi.igac.gov.co/geografia/rest/services/otros/afectacionbuenaventura_emergenciachoco/MapServer/0"
MS_URL = ("https://minedbuildings.z5.web.core.windows.net/global-buildings/2026-02-03/global-buildings.geojsonl/"
          "RegionName=Colombia/quadkey=032232030/part-00024-4feead82-d499-422b-94cb-c036c212127a.c000.csv.gz")
AOI = (4546563.6, 1984261.4, 4560134.7, 1989845.1)        # interseccion de las dos extensiones, EPSG:9377
GSD, BW, BH = 0.10, 1500.0, 410.0
D = RAW.parent / "ciudades" / CIUDAD
D.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "triaje-cali/0.1 (GeoAI LATAM)"}
LADO = P["extraccion"]["chip_px"] * GSD
BANDAS = {"post": "0,1,2", "pre": None}


def rejilla():
    out, x = [], AOI[0]
    while x < AOI[2]:
        y = AOI[1]
        while y < AOI[3]:
            x2, y2 = min(x + BW, AOI[2]), min(y + BH, AOI[3])
            out.append(((x, y, x2, y2), (int(round((x2 - x) / GSD)), int(round((y2 - y) / GSD)))))
            y = y2
        x = x2
    return out


def huellas() -> pd.DataFrame:
    f = D / "huellas.parquet"
    if f.exists():
        return pd.read_parquet(f)
    # Microsoft Global ML Buildings, publicacion 2026-02-03 (anterior al sismo).
    # La Overture 2026-07-22.0 ya no esta en S3 y las posteriores pueden traer
    # mapeo hecho despues del sismo.
    import gzip
    from pyproj import Transformer
    from shapely.geometry import shape
    from shapely.ops import transform
    gz = D / "ms_032232030.csv.gz"
    if not gz.exists():
        gz.write_bytes(requests.get(MS_URL, headers=UA, timeout=300).content)
    t = Transformer.from_crs(4326, 9377, always_xy=True)
    fil = []
    with gzip.open(gz, "rt", encoding="utf-8") as fh:
        for linea in fh:
            if not linea.startswith("{"):
                continue
            g = transform(lambda x, y, z=None: t.transform(x, y), shape(json.loads(linea)["geometry"]))
            c = g.centroid
            if AOI[0] < c.x < AOI[2] and AOI[1] < c.y < AOI[3]:
                fil.append(dict(cx=c.x, cy=c.y, area_m2=g.area, wkt=g.wkt, fuente="microsoft"))
    df = pd.DataFrame(fil)
    df.to_parquet(f)
    print(f"huellas Microsoft: {len(df):,}")
    return df


def bloques(clave: str, h: pd.DataFrame) -> list[Bloque]:
    url = POST if clave == "post" else PRE
    dest = D / "bloques" / clave
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    R = rejilla()
    for i, (bb, sz) in enumerate(R):
        m = ((h.cx > bb[0]) & (h.cx < bb[2]) & (h.cy > bb[1]) & (h.cy < bb[3])).sum()
        if m == 0:
            continue
        f = dest / f"b{i:04d}.jpg"
        if not f.exists() or f.stat().st_size < 1000:
            p = {"bbox": ",".join(f"{v:.3f}" for v in bb), "bboxSR": 9377, "imageSR": 9377,
                 "size": f"{sz[0]},{sz[1]}", "format": "jpg", "compressionQuality": 90, "f": "image"}
            if BANDAS[clave]:
                p["bandIds"] = BANDAS[clave]
            for k in range(4):
                try:
                    r = requests.get(f"{url}/exportImage", params=p, headers=UA, timeout=300)
                    r.raise_for_status()
                    if not r.content.startswith(b"\xff\xd8"):
                        raise RuntimeError(r.content[:200])
                    f.write_bytes(r.content)
                    break
                except Exception as e:                                # noqa: BLE001
                    print(f"   b{i} intento {k}: {e}", flush=True); time.sleep(3 * 2 ** k)
            print(f"   [{clave}] b{i:04d}  {m:5d} huellas  {f.stat().st_size/1e6:5.1f} MB", flush=True)
        out.append(Bloque(tuple(bb), tuple(sz), f))
    return out


def embed(h: pd.DataFrame, clave: str = "post"):
    fv, fi = D / f"emb_{clave}.npy", D / f"emb_{clave}_idx.npy"
    if fv.exists():
        return np.load(fv), np.load(fi)
    from triaje.embed import cargar, vectorizar
    pth = next((RAW / "dinov3").rglob("*sat493m*.pth"))
    hub = next(p for p in (RAW / "dinov3").rglob("dino-hub") if p.is_dir())
    modelo = cargar(pth, hub)
    vistos, buf, idx, out = set(), [], [], []
    t0 = time.time()
    for bq in bloques(clave, h):
        b = bq.bbox; mg = LADO / 2
        sel = h.index[(h.cx >= b[0] + mg) & (h.cx <= b[2] - mg) & (h.cy >= b[1] + mg) & (h.cy <= b[3] - mg)]
        for i in sel:
            if i in vistos:
                continue
            c = bq.chip(h.cx[i], h.cy[i], LADO)
            if c is None:
                continue
            vistos.add(i); buf.append(c); idx.append(i)
            if len(buf) == P["modelo"]["batch"]:
                out.append(vectorizar(modelo, np.stack(buf))); buf = []
        bq.liberar()
        print(f"   [{clave}] {len(idx):,}/{len(h):,}  {len(idx)/(time.time()-t0):.0f} ed/s", flush=True)
    if buf:
        out.append(vectorizar(modelo, np.stack(buf)))
    M = np.vstack(out).astype(np.float16)
    np.save(fv, M); np.save(fi, np.array(idx))
    return M, np.array(idx)


def verdad(h: pd.DataFrame) -> pd.DataFrame:
    f = D / "verdad.json"
    if not f.exists():
        r = requests.get(f"{VERDAD}/query", params={"where": "1=1", "outFields": "*", "outSR": 9377, "f": "json"},
                         headers=UA, timeout=120)
        f.write_text(r.text, encoding="utf-8")
    d = json.loads(f.read_text(encoding="utf-8"))
    from scipy.spatial import cKDTree
    fil = []
    for ft in d["features"]:
        rg = (ft.get("geometry") or {}).get("rings")
        if rg:
            a = np.array(rg[0]); fil.append((a[:, 0].mean(), a[:, 1].mean(), (ft["attributes"].get("Concepto") or "").strip()))
    E = pd.DataFrame(fil, columns=["cx", "cy", "clase"])
    dist, j = cKDTree(h[["cx", "cy"]].values).query(E[["cx", "cy"]].values)
    E["idx"], E["dist"] = h.index[j], dist
    print(E.clase.value_counts().to_string())
    ok = E.dist <= P["metrica"]["radio_acierto_m"]
    print(f"emparejadas a una huella (<= {P['metrica']['radio_acierto_m']} m): {ok.sum()}/{len(E)}")
    return E


def main() -> int:
    etapa = sys.argv[1] if len(sys.argv) > 1 else "todo"
    h = huellas()
    print(f"huellas: {len(h):,}  ·  rejilla {len(rejilla())} bloques")
    if etapa in ("bloques", "todo"):
        bloques("post", h)
    if etapa in ("embed", "todo"):
        M, ii = embed(h)
        print(f"embeddings post: {M.shape}")
    if etapa in ("pre",):
        bloques("pre", h)
    if etapa in ("verdad", "todo"):
        verdad(h)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
