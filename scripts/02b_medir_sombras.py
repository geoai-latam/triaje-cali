"""
Paso 1.3 — Medir la geometria solar de cada vuelo desde las propias sombras.

No tenemos la hora de toma de ninguno de los dos. Se recupera midiendo hacia
donde cae la sombra de estructuras aisladas: la direccion da el azimut solar,
y con azimut + fecha + latitud queda determinada la hora, y con ella la
elevacion. Con la elevacion, la longitud de sombra de cualquier edificio da su
altura -- que es lo que vuelve calculable el desplazamiento por relieve.

En vez de elegir diez verticales a mano, se miden cientos de edificios
aislados y se usa la CONSISTENCIA entre ellos como validacion. Una medicion
suelta puede estar sesgada por un arbol o un techo oscuro; doscientas que
concuerdan no. Los atipicos se descartan por desviacion angular.

Criterio de aislamiento: sin ninguna otra huella a menos de 35 m, para que la
sombra caiga sobre suelo despejado y no sobre el vecino.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scipy.spatial import cKDTree                               # noqa: E402
from shapely import wkt as swkt                                 # noqa: E402
from shapely.geometry import Point                              # noqa: E402
from shapely.prepared import prep                               # noqa: E402
from PIL import Image                                           # noqa: E402

from triaje.config import P, RAW                                # noqa: E402
from triaje.solar import azimut_de_sombra, hora_desde_azimut, posicion  # noqa: E402
from triaje.sources import Orto                                 # noqa: E402

SEMILLA = 20260905
AISLAMIENTO_M = 35.0
LADO_M = 70.0          # ventana amplia: la sombra puede ser larga
PX = 350               # 20 cm/px, suficiente para un centroide
N = 250


def candidatos(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Huellas aisladas y de tamano medible."""
    arb = cKDTree(df[["cx", "cy"]].values)
    vecinos = arb.query_ball_point(df[["cx", "cy"]].values, r=AISLAMIENTO_M)
    solo = np.array([len(v) == 1 for v in vecinos])
    sel = df[solo & df.ancho_m.between(8, 30)]
    print(f"  aisladas a {AISLAMIENTO_M:.0f} m y de 8-30 m de ancho: {len(sel):,}")
    return sel.sample(n=min(n, len(sel)), random_state=SEMILLA).reset_index(drop=True)


def vector_sombra(orto: Orto, r, umbral_pct: float = 12.0):
    """
    Devuelve (azimut hacia el sol, largo de sombra en m, calidad) o None.

    La sombra es el conjunto de pixeles oscuros FUERA de la huella. Su centroide
    respecto al centroide del edificio da la direccion. El largo se estima con
    la distancia al percentil 90 de los pixeles de sombra, que es mas robusto
    que el maximo.
    """
    b = (r.cx - LADO_M / 2, r.cy - LADO_M / 2, r.cx + LADO_M / 2, r.cy + LADO_M / 2)
    try:
        im = Image.open(io.BytesIO(orto.export(b, (PX, PX)))).convert("L")
    except Exception:                                            # noqa: BLE001
        return None
    a = np.asarray(im).astype(float)
    if a.std() < 8:
        return None

    g = swkt.loads(r.wkt)
    pg = prep(g.buffer(1.5))          # margen: el techo no coincide con el suelo
    yy, xx = np.mgrid[0:PX, 0:PX]
    X = b[0] + (xx + .5) / PX * LADO_M
    Y = b[3] - (yy + .5) / PX * LADO_M
    dentro = np.array([[pg.contains(Point(X[j, k], Y[j, k])) for k in range(PX)]
                       for j in range(PX)])

    fuera = ~dentro
    if fuera.sum() < 100:
        return None
    umbral = np.percentile(a[fuera], umbral_pct)
    sombra = fuera & (a <= umbral)
    if sombra.sum() < 40:
        return None

    # solo lo cercano al edificio: la sombra nace de el
    d = np.hypot(X - r.cx, Y - r.cy)
    sombra &= d < 3.0 * r.ancho_m
    if sombra.sum() < 40:
        return None

    sx, sy = X[sombra].mean(), Y[sombra].mean()
    dx, dy = sx - r.cx, r.cy - sy          # dy positivo hacia el sur
    if np.hypot(dx, dy) < 1.5:
        return None
    az = azimut_de_sombra(dx, dy)
    largo = float(np.percentile(d[sombra], 90))
    calidad = float(sombra.sum() / max(fuera.sum(), 1))
    return az, largo, calidad


def circular_median(angulos: np.ndarray) -> tuple[float, float]:
    """Mediana y dispersion circular, en grados."""
    r = np.radians(angulos)
    C, S = np.cos(r).mean(), np.sin(r).mean()
    med = np.degrees(np.arctan2(S, C)) % 360
    R = np.hypot(C, S)
    disp = np.degrees(np.sqrt(-2 * np.log(max(R, 1e-9))))
    return med, disp


def main() -> int:
    df = pd.read_parquet(RAW / P["huellas"]["archivo"].split("/")[-1]
                         if False else RAW / "huellas_union.parquet")
    print(f"universo {len(df):,}")
    cand = candidatos(df, N)
    print(f"  medibles a probar: {len(cand)}\n")

    resultados = {}
    for clave in ("pre", "post"):
        orto = Orto.cargar(clave)
        fecha = P["ortos"][clave]["fecha"]
        d = __import__("datetime").date(*(int(x) for x in fecha.split("-")))
        azs, largos, anchos = [], [], []
        for i, r in cand.iterrows():
            v = vector_sombra(orto, r)
            if v is None:
                continue
            az, largo, cal = v
            if cal < 0.02:
                continue
            azs.append(az); largos.append(largo); anchos.append(r.ancho_m)
            if (i + 1) % 60 == 0:
                print(f"  [{clave}] {i+1}/{len(cand)}  medidas {len(azs)}")

        A = np.array(azs)
        med, disp = circular_median(A)
        # descarte de atipicos: mas de 35 grados de la mediana circular
        err = np.abs((A - med + 180) % 360 - 180)
        ok = err < 35
        med2, disp2 = circular_median(A[ok])
        t = hora_desde_azimut(med2, d)
        p = posicion(t)
        teo = posicion(t)

        print(f"\n{'='*62}\n[{clave}]  {fecha}   {ok.sum()} de {len(A)} mediciones validas\n{'='*62}")
        print(f"  azimut solar medido    {med2:6.1f} deg   (dispersion {disp2:.1f})")
        print(f"  HORA DE TOMA           {t:%H:%M}")
        print(f"  elevacion solar        {p.elevacion:5.1f} deg")
        print(f"  sombra / altura        {p.sombra_por_altura:.2f}")
        resultados[clave] = dict(azimut=med2, disp=disp2, hora=f"{t:%H:%M}",
                                 elev=p.elevacion, cot=p.sombra_por_altura,
                                 n=int(ok.sum()))

    a, b = resultados["pre"], resultados["post"]
    delta = abs((a["azimut"] - b["azimut"] + 180) % 360 - 180)
    print(f"\n{'='*62}\n  SEPARACION ANGULAR ENTRE LAS DOS FECHAS: {delta:.0f} grados\n{'='*62}")
    print("  Si supera los 90 grados, las sombras caen en lados distintos de")
    print("  cada edificio y el enmascaramiento cuesta el doble: un pixel sirve")
    print("  solo si esta sin sombra en AMBAS fechas.")
    pd.DataFrame(resultados).T.to_csv(RAW / "geometria_solar.csv")
    print(f"\n  -> {RAW/'geometria_solar.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
