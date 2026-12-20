"""
Paso 2.2 — El techo de lo visible. LA COMPUERTA QUE DECIDE EL PROYECTO.

Aqui se abre la verdad sellada por primera vez, y SOLO PARA MEDIR. Es el uso
legitimo declarado en el protocolo: caracterizar cuanto del dano es siquiera
observable antes de gastar la noche de GPU. No se ajusta ningun parametro con
lo que salga de aqui.

PREGUNTA UNICA
De los 39 destruidos, cuantos producen una senal detectable a 10 cm.

Se mide de dos formas independientes, sin juicio visual:

  1. DISTANCIA COSENO entre fechas en el edificio destruido, comparada con la
     distribucion de la zona de control. Si un colapso no se distingue del
     cambio urbano normal, no hay nada que rankear.

  2. RANGO PERCENTIL de esa distancia dentro de una muestra aleatoria grande.
     Es el numero que de verdad importa: si un destruido cae en el percentil
     99, el triaje lo encuentra; si cae en el 50, no.

CONTAMINACION
Ocho sitios fueron vistos durante la exploracion y quedan fuera de la metrica
principal: coper_a, coper_b, huv, imbanaco, mantis, twintowers, cantabria,
limonar. Se reportan por separado.

COMPUERTA
Si menos de la mitad de los destruidos limpios cae por encima del percentil 90,
la premisa se cae y hay que replantear antes del barrido.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pyproj import Transformer                                  # noqa: E402
from scipy.spatial import cKDTree                               # noqa: E402

from triaje.blob import coseno                                  # noqa: E402
from triaje.chips import recorrer                               # noqa: E402
from triaje.config import P, RAW, SELLADO, VECTORS              # noqa: E402

SEMILLA = 20260905
N_FONDO = 4000          # muestra aleatoria para el percentil


def cargar_destruidos() -> pd.DataFrame:
    """Los 39 destruidos, con la marca de contaminacion."""
    d = json.loads((SELLADO / "destruidos.json").read_text())
    t = Transformer.from_crs("EPSG:4326", "EPSG:9377", always_xy=True)
    filas = []
    for x, y, fuente, obs in d:
        cx, cy = t.transform(x, y)
        filas.append(dict(lon=x, lat=y, cx=cx, cy=cy, fuente=fuente, obs=obs))
    return pd.DataFrame(filas)


def emparejar(dest: pd.DataFrame, huellas: pd.DataFrame, radio: float):
    """Cada destruido con la huella mas cercana dentro del radio de acierto."""
    arb = cKDTree(huellas[["cx", "cy"]].values)
    d, j = arb.query(dest[["cx", "cy"]].values)
    ok = d <= radio
    return huellas.index[j[ok]].values, ok, d


def vectorizar(modelo, huellas, clave):
    from triaje.embed import vectorizar as vec
    lote = P["modelo"]["batch"]
    buf, idxs, out = [], [], []
    for i, chip in recorrer(clave, huellas):
        buf.append(chip); idxs.append(i)
        if len(buf) == lote:
            out.append(vec(modelo, np.stack(buf), pooling=P["modelo"]["pooling"]))
            buf = []
    if buf:
        out.append(vec(modelo, np.stack(buf), pooling=P["modelo"]["pooling"]))
    return np.vstack(out), np.array(idxs)


def main() -> int:
    radio = P["metrica"]["radio_acierto_m"]
    df = pd.read_parquet(RAW / "huellas_union.parquet")
    par = pd.read_parquet(RAW / "con_par.parquet")["con_par"].values
    hp = df[par]

    dest = cargar_destruidos()
    idx_dest, ok, dist = emparejar(dest, hp, radio)
    dest["emparejado"] = ok
    dest["dist_m"] = dist
    contam = set(P["verdad"]["contaminados"])
    dest["sucio"] = [any(c in (o or "").lower() for c in contam) or
                     (f.startswith("COPERNICUS") and i < 2)
                     for i, (f, o) in enumerate(zip(dest.fuente, dest.obs))]

    print(f"DESTRUIDOS  {len(dest)}   emparejados a <= {radio} m: {ok.sum()}")
    print(f"  sin huella cerca: {(~ok).sum()}"
          f"   (distancia mediana de esos: {np.median(dist[~ok]):.0f} m)")

    # muestra de fondo, aleatoria, para el percentil
    rng = np.random.default_rng(SEMILLA)
    fondo_idx = rng.choice(hp.index.values, size=min(N_FONDO, len(hp)),
                           replace=False)
    objetivo = hp.loc[np.union1d(idx_dest, fondo_idx)]
    print(f"\n  a vectorizar: {len(objetivo):,} edificios "
          f"({len(idx_dest)} destruidos + fondo)")

    from triaje.embed import cargar
    pth = next((RAW / "dinov3").rglob("*sat493m*.pth"))
    hub = next(p for p in (RAW / "dinov3").rglob("dino-hub") if p.is_dir())
    modelo = cargar(pth, hub)

    A, ia = vectorizar(modelo, objetivo, "pre")
    B, ib = vectorizar(modelo, objetivo, "post")
    comun = np.intersect1d(ia, ib)
    A = A[np.argsort(ia)][np.isin(np.sort(ia), comun)]
    B = B[np.argsort(ib)][np.isin(np.sort(ib), comun)]
    d = coseno(A, B)
    tabla = pd.DataFrame({"idx": comun, "dist": d}).set_index("idx")
    np.save(VECTORS / "techo_dist.npy", d)
    tabla.to_parquet(VECTORS / "techo_tabla.parquet")

    fondo = tabla.loc[tabla.index.isin(fondo_idx), "dist"].values
    print(f"\n  fondo: n={len(fondo):,}  mediana {np.median(fondo):.4f}"
          f"  p90 {np.percentile(fondo,90):.4f}  p99 {np.percentile(fondo,99):.4f}")

    filas = []
    for k, r in dest[dest.emparejado].iterrows():
        i = idx_dest[list(dest[dest.emparejado].index).index(k)]
        if i not in tabla.index:
            continue
        dd = float(tabla.loc[i, "dist"])
        pct = float((fondo < dd).mean() * 100)
        filas.append(dict(obs=(r.obs or "")[:44], fuente=r.fuente[:10],
                          sucio=bool(r.sucio), dist=round(dd, 4),
                          percentil=round(pct, 1)))
    R = pd.DataFrame(filas).sort_values("percentil", ascending=False)
    R.to_csv(VECTORS / "techo_destruidos.csv", index=False)

    print(f"\n{'='*72}\n  DESTRUIDOS, por percentil dentro del fondo\n{'='*72}")
    print(R.to_string(index=False))

    limpios = R[~R.sucio]
    if len(limpios):
        sobre90 = (limpios.percentil >= 90).mean()
        sobre99 = (limpios.percentil >= 99).mean()
        print(f"\n{'='*72}\n  COMPUERTA 2\n{'='*72}")
        print(f"  destruidos limpios evaluados   {len(limpios)}")
        print(f"  por encima del percentil 90    {(limpios.percentil>=90).sum()}"
              f"   ({100*sobre90:.0f} %)")
        print(f"  por encima del percentil 99    {(limpios.percentil>=99).sum()}"
              f"   ({100*sobre99:.0f} %)")
        print(f"  percentil mediano              {limpios.percentil.median():.1f}")
        print(f"\n  {'PASA' if sobre90 >= 0.5 else 'NO PASA'}: "
              f"{'mas de la mitad es detectable' if sobre90 >= 0.5 else 'la premisa se cae, hay que replantear'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
