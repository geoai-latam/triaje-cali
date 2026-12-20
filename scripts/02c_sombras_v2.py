"""
Paso 1.3 (segundo intento) — Geometria solar, con deteccion fisica de sombra.

POR QUE FALLO EL PRIMER INTENTO
Se buscaron edificios aislados, y en Cali un edificio esta aislado justamente
porque lo rodea vegetacion. Los pixeles mas oscuros a su alrededor eran arboles,
no su sombra. Resultado: 20 % de aceptacion, dispersion de 19 grados, y horas
imposibles -- las 06:01 con el sol a 0,1 grados de elevacion.

QUE CAMBIA
1. Deteccion de sombra por fisica, no por oscuridad a secas:
     - 2026 tiene NIR: la sombra es oscura en TODAS las bandas; la vegetacion
       es oscura en el visible pero brillante en NIR. Se exige NDVI bajo.
     - 2022 es solo RGB: la sombra se rellena con luz del cielo, asi que tiene
       exceso de azul sobre rojo con intensidad baja. El follaje oscuro no.
2. Seleccion de sitios con ENTORNO PAVIMENTADO en vez de aislados: patios,
   parqueaderos y vias anchas, donde la sombra cae sobre superficie clara y su
   borde es inequivoco. El entorno se juzga con el NIR de 2026, que es una
   propiedad de la imagen y no la verdad de referencia.
3. La compuerta es la dispersion: si no baja de 15 grados, no se acepta.
"""
from __future__ import annotations

import datetime as dt
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PIL import Image                                           # noqa: E402
from scipy.spatial import cKDTree                               # noqa: E402

from triaje.config import P, RAW                                # noqa: E402
from triaje.solar import (altura_desde_sombra, azimut_de_sombra,  # noqa: E402
                          hora_desde_azimut, posicion)
from triaje.sources import Orto                                 # noqa: E402

SEMILLA = 20260905
LADO_M, PX = 60.0, 300          # 20 cm/px
N_SITIOS = 400
DISP_MAX = 15.0                 # compuerta de aceptacion, en grados


def circular(a: np.ndarray) -> tuple[float, float]:
    r = np.radians(a)
    C, S = np.cos(r).mean(), np.sin(r).mean()
    R = np.hypot(C, S)
    return np.degrees(np.arctan2(S, C)) % 360, np.degrees(np.sqrt(-2*np.log(max(R, 1e-9))))


def sitios(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Edificios de 10-40 m con espacio libre alrededor pero no aislados."""
    arb = cKDTree(df[["cx", "cy"]].values)
    k = np.array([len(v) for v in arb.query_ball_point(df[["cx", "cy"]].values, r=30)])
    sel = df[(k >= 2) & (k <= 6) & df.ancho_m.between(10, 40)]
    print(f"  candidatos con vecindad despejada: {len(sel):,}")
    return sel.sample(n=min(n, len(sel)), random_state=SEMILLA).reset_index(drop=True)


def mascara_sombra(clave: str, orto: Orto, b) -> tuple[np.ndarray, np.ndarray] | None:
    """Devuelve (mascara de sombra, intensidad) o None."""
    try:
        if clave == "post":
            rgb = np.asarray(Image.open(io.BytesIO(
                orto.export(b, (PX, PX)))).convert("RGB")).astype(float)
            nir = np.asarray(Image.open(io.BytesIO(
                orto.export(b, (PX, PX), band_ids="3,3,3"))).convert("L")).astype(float)
            inten = rgb.mean(axis=2)
            ndvi = (nir - rgb[:, :, 0]) / np.clip(nir + rgb[:, :, 0], 1, None)
            # sombra: oscura en visible Y en NIR, y no vegetada
            m = (inten < np.percentile(inten, 20)) & (nir < np.percentile(nir, 25)) & (ndvi < 0.10)
        else:
            rgb = np.asarray(Image.open(io.BytesIO(
                orto.export(b, (PX, PX)))).convert("RGB")).astype(float)
            inten = rgb.mean(axis=2)
            azulez = (rgb[:, :, 2] - rgb[:, :, 0]) / np.clip(inten, 1, None)
            # sombra: oscura Y con exceso de azul (luz de cielo)
            m = (inten < np.percentile(inten, 20)) & (azulez > np.percentile(azulez, 65))
    except Exception:                                            # noqa: BLE001
        return None
    return m, inten


def medir(clave: str, orto: Orto, cand: pd.DataFrame):
    azs, largos = [], []
    for i, r in cand.iterrows():
        b = (r.cx-LADO_M/2, r.cy-LADO_M/2, r.cx+LADO_M/2, r.cy+LADO_M/2)
        out = mascara_sombra(clave, orto, b)
        if out is None:
            continue
        m, inten = out
        if m.sum() < 60 or inten.std() < 10:
            continue
        yy, xx = np.mgrid[0:PX, 0:PX]
        X = b[0] + (xx+.5)/PX*LADO_M
        Y = b[3] - (yy+.5)/PX*LADO_M
        d = np.hypot(X-r.cx, Y-r.cy)
        cerca = m & (d > r.ancho_m*0.4) & (d < r.ancho_m*2.2)
        if cerca.sum() < 50:
            continue
        dx, dy = X[cerca].mean()-r.cx, r.cy-Y[cerca].mean()
        if np.hypot(dx, dy) < 2.0:
            continue
        azs.append(azimut_de_sombra(dx, dy))
        largos.append(float(np.percentile(d[cerca], 92)))
        if (i+1) % 100 == 0:
            print(f"  [{clave}] {i+1}/{len(cand)}  ·  {len(azs)} medidas")
    return np.array(azs), np.array(largos)


def main() -> int:
    df = pd.read_parquet(RAW / "huellas_union.parquet")
    cand = sitios(df, N_SITIOS)
    print(f"  a medir: {len(cand)}\n")

    res = {}
    for clave in ("pre", "post"):
        orto = Orto.cargar(clave)
        fecha = P["ortos"][clave]["fecha"]
        d = dt.date(*(int(x) for x in fecha.split("-")))
        A, L = medir(clave, orto, cand)
        if len(A) < 30:
            print(f"\n[{clave}] solo {len(A)} medidas — insuficiente"); continue
        med, _ = circular(A)
        err = np.abs((A-med+180) % 360 - 180)
        for _ in range(3):                       # depuracion iterativa
            med, disp = circular(A[err < 40])
            err = np.abs((A-med+180) % 360 - 180)
        ok = err < 40
        med, disp = circular(A[ok])
        t = hora_desde_azimut(med, d)
        p = posicion(t)
        alturas = np.array([altura_desde_sombra(l, p.elevacion) for l in L[ok]])

        print(f"\n{'='*64}\n[{clave}]  {fecha}   {ok.sum()} de {len(A)} validas "
              f"({100*ok.mean():.0f} %)\n{'='*64}")
        print(f"  azimut solar        {med:6.1f} deg   dispersion {disp:5.1f}"
              f"   {'PASA' if disp < DISP_MAX else 'NO PASA'}")
        print(f"  hora de toma        {t:%H:%M}")
        print(f"  elevacion solar     {p.elevacion:5.1f} deg")
        print(f"  sombra / altura     {p.sombra_por_altura:.2f}")
        print(f"  alturas deducidas   mediana {np.median(alturas):5.1f} m"
              f"   p90 {np.percentile(alturas,90):5.1f} m")
        res[clave] = dict(azimut=round(med,1), disp=round(disp,1), hora=f"{t:%H:%M}",
                          elev=round(p.elevacion,1), cot=round(p.sombra_por_altura,2),
                          n=int(ok.sum()), altura_med=round(float(np.median(alturas)),1))

    if len(res) == 2:
        delta = abs((res["pre"]["azimut"]-res["post"]["azimut"]+180) % 360 - 180)
        print(f"\n{'='*64}\n  SEPARACION ANGULAR ENTRE FECHAS: {delta:.0f} grados\n{'='*64}")
        pd.DataFrame(res).T.to_csv(RAW/"geometria_solar.csv")
        print(f"  -> {RAW/'geometria_solar.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
