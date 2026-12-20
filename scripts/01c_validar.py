"""
Compuerta 1 — Validar que lo extraido corresponde con la imagen.

Muestra ALEATORIA de las huellas finales, no sitios elegidos a mano. Para cada
una se pide el mismo chip en las dos fechas y se comprueba tres cosas:

  1. hay dato en ambas (no negro)          -> el recorte al solape real sirvio
  2. la huella cae sobre una construccion  -> el CRS y la reproyeccion cuadran
  3. las dos fechas encuadran lo mismo     -> la ventana geografica es comun

Si el CRS estuviera mal, las huellas caerian sistematicamente desplazadas o
sobre la calle. Si el recorte estuviera mal, aparecerian chips negros. Un
error de encuadre entre fechas se veria como dos escenas distintas.

    python scripts/01c_validar.py            # 60 edificios
    python scripts/01c_validar.py 120        # mas muestra
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shapely import wkt as swkt                                 # noqa: E402

from triaje.config import P, RAW                                # noqa: E402
from triaje.sources import Orto                                 # noqa: E402

SEMILLA = 20260905          # fijada de antemano: la muestra es reproducible
LADO_M = 25.6               # chip de 256 px a 10 cm
PX = 256


def chip(orto: Orto, cx: float, cy: float) -> Image.Image:
    b = (cx - LADO_M / 2, cy - LADO_M / 2, cx + LADO_M / 2, cy + LADO_M / 2)
    return Image.open(io.BytesIO(orto.export(b, (PX, PX)))).convert("RGB")


def dibujar(img: Image.Image, geom, cx: float, cy: float) -> Image.Image:
    d = ImageDraw.Draw(img)
    x0, y1 = cx - LADO_M / 2, cy + LADO_M / 2
    for poly in (geom.geoms if geom.geom_type == "MultiPolygon" else [geom]):
        xs, ys = poly.exterior.xy
        pts = [((x - x0) / LADO_M * PX, (y1 - y) / LADO_M * PX)
               for x, y in zip(xs, ys)]
        d.line(pts + [pts[0]], fill=(255, 60, 220), width=2)
    return img


def main() -> int:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    df = pd.read_parquet(RAW / "huellas_union.parquet")
    print(f"universo: {len(df):,} huellas en el solape real\n")

    m = df.sample(n=min(n, len(df)), random_state=SEMILLA).reset_index(drop=True)
    pre, post = Orto.cargar("pre"), Orto.cargar("post")

    filas, sheet = [], []
    for i, r in m.iterrows():
        try:
            a, b = chip(pre, r.cx, r.cy), chip(post, r.cx, r.cy)
        except Exception as e:                                   # noqa: BLE001
            print(f"  {i:>3}  FALLO  {type(e).__name__}")
            continue
        na, nb = np.asarray(a).astype(float), np.asarray(b).astype(float)
        filas.append(dict(i=i, cx=r.cx, cy=r.cy, ancho=r.ancho_m,
                          m_pre=na.mean(), m_post=nb.mean(),
                          s_pre=na.std(), s_post=nb.std()))
        if len(sheet) < 8:
            g = swkt.loads(r.wkt)
            sheet.append((dibujar(a.copy(), g, r.cx, r.cy),
                          dibujar(b.copy(), g, r.cx, r.cy)))
        if (i + 1) % 15 == 0:
            print(f"  {i+1}/{len(m)}")

    q = pd.DataFrame(filas)
    negro_pre = int(((q.m_pre < 12) & (q.s_pre < 8)).sum())
    negro_post = int(((q.m_post < 12) & (q.s_post < 8)).sum())
    plano = int(((q.s_pre < 5) | (q.s_post < 5)).sum())

    print(f"\n{'='*58}\nCOMPUERTA 1  ·  {len(q)} edificios al azar, semilla {SEMILLA}\n{'='*58}")
    print(f"  sin dato en 2022 (negro)     {negro_pre:>4}  ({100*negro_pre/len(q):5.1f} %)")
    print(f"  sin dato en 2026 (negro)     {negro_post:>4}  ({100*negro_post/len(q):5.1f} %)")
    print(f"  chip plano, sin estructura   {plano:>4}  ({100*plano/len(q):5.1f} %)")
    print(f"\n  brillo medio    2022 {q.m_pre.mean():6.1f}   2026 {q.m_post.mean():6.1f}")
    print(f"  desv. estandar  2022 {q.s_pre.mean():6.1f}   2026 {q.s_post.mean():6.1f}")
    print(f"  ancho mediano de la muestra  {q.ancho.median():.1f} m")

    out = RAW.parent / "qa"
    out.mkdir(exist_ok=True)
    if sheet:
        W = PX * 2 + 12
        H = len(sheet) * (PX + 12)
        hoja = Image.new("RGB", (W, H), (245, 246, 248))
        for k, (a, b) in enumerate(sheet):
            hoja.paste(a, (0, k * (PX + 12)))
            hoja.paste(b, (PX + 12, k * (PX + 12)))
        hoja.save(out / "compuerta1.jpg", quality=92)
        print(f"\n  hoja de contactos -> data/qa/compuerta1.jpg")
        print(f"  columna izquierda 2022  ·  derecha 2026  ·  huella en magenta")

    ok = negro_pre == 0 and negro_post == 0
    print(f"\n  {'PASA' if ok else 'NO PASA'}: "
          f"{'todos los chips tienen dato en ambas fechas' if ok else 'hay chips sin dato — revisar el recorte'}")
    print("  Falta el juicio visual: abrir la hoja y confirmar que las huellas")
    print("  caen sobre construcciones y que las dos fechas encuadran lo mismo.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
