"""
Paso 2.1 — Prueba de humo, y decision de las dos variantes de diseno.

Corre el pipeline completo sobre una muestra antes de comprometer el barrido:
chips desde los bloques locales, DINOv3 en PyTorch, vectores, y escritura del
BLOB en el formato de Esri.

Y resuelve MIDIENDO las dos unicas dudas que quedaban, en vez de por corazonada:

  POOLING     CLS contra media de parches.
              La herramienta de Esri descarta el CLS (return_class_token=False)
              y emite los 256 parches por separado. Nosotros podemos quedarnos
              con cualquiera de los dos. AnyLoc midio que el CLS global pierde
              22 puntos frente a agregar densos en recuperacion por coseno,
              pero eso fue en otra tarea y con otro modelo.

  RESOLUCION  nativa de 10 cm contra remuestreo a los 0,6 m del entrenamiento.
              Los pesos son SAT-493M, entrenados sobre imagen Maxar a 0,6 m.
              Estamos seis veces por debajo de su dominio y no se sabe si eso
              ayuda o estorba.

CRITERIO DE DECISION, fijado antes de ver los numeros: gana la variante cuyos
vectores SEPAREN MEJOR la fecha 2022 de la 2026 sobre los mismos edificios.
Es una senal que existe con certeza -- son dos vuelos distintos, con camaras y
estaciones distintas -- y que no depende de la verdad de referencia. Si una
variante no distingue ni eso, no va a distinguir dano.

    python scripts/05_humo.py            # 2.000 edificios
    python scripts/05_humo.py 500        # mas rapido
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from triaje.chips import recorrer                               # noqa: E402
from triaje.config import P, RAW, VECTORS                       # noqa: E402

SEMILLA = 20260905


def cargar_modelo():
    import torch
    from triaje.embed import cargar
    pth = next((RAW / "dinov3").rglob("*sat493m*.pth"))
    hub = next(p for p in (RAW / "dinov3").rglob("dino-hub") if p.is_dir())
    print(f"  pesos {pth.name}")
    m = cargar(pth, hub)
    n = sum(p.numel() for p in m.parameters())
    print(f"  {n/1e6:.0f} M parametros  ·  VRAM "
          f"{torch.cuda.memory_allocated()/1e9:.2f} GB")
    return m


def vectores(modelo, huellas, clave, pooling, px):
    """Chips -> matriz [N, 1024] y los indices de huella correspondientes."""
    from triaje.embed import vectorizar
    lote = P["modelo"]["batch"]
    buf, idxs, out = [], [], []
    t0 = time.time()
    n = 0
    for i, chip in recorrer(clave, huellas, px=px):
        buf.append(chip); idxs.append(i)
        if len(buf) == lote:
            out.append(vectorizar(modelo, np.stack(buf), pooling=pooling))
            n += len(buf); buf = []
    if buf:
        out.append(vectorizar(modelo, np.stack(buf), pooling=pooling))
        n += len(buf)
    dt = time.time() - t0
    return np.vstack(out), np.array(idxs), n / max(dt, 1e-9)


def separacion(A: np.ndarray, B: np.ndarray) -> float:
    """
    Que tan bien separan los vectores las dos fechas, de 0 a 1.

    Se mide con la distancia coseno entre el mismo edificio en las dos fechas,
    normalizada por la distancia tipica entre edificios distintos de la misma
    fecha. Si vale mucho mas que 1, el vector capta la diferencia de vuelo.
    """
    a = A / np.linalg.norm(A, axis=1, keepdims=True)
    b = B / np.linalg.norm(B, axis=1, keepdims=True)
    entre_fechas = 1.0 - np.sum(a * b, axis=1)
    rng = np.random.default_rng(SEMILLA)
    j = rng.permutation(len(a))
    dentro = 1.0 - np.sum(a * a[j], axis=1)
    return float(np.median(entre_fechas) / max(np.median(dentro), 1e-9))


def main() -> int:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    df = pd.read_parquet(RAW / "huellas_union.parquet")
    par = pd.read_parquet(RAW / "con_par.parquet")["con_par"].values
    df = df[par].sample(n=min(n, int(par.sum())), random_state=SEMILLA)
    print(f"muestra: {len(df):,} edificios con par\n")

    modelo = cargar_modelo()

    filas = []
    for pooling in ("cls", "mean_patches"):
        for px, etiqueta in ((256, "nativa 10 cm"), (43, "remuestreo 0,6 m")):
            A, ia, vps = vectores(modelo, df, "pre", pooling, px)
            B, ib, _ = vectores(modelo, df, "post", pooling, px)
            comun = np.intersect1d(ia, ib)
            A = A[np.isin(ia, comun)][np.argsort(ia[np.isin(ia, comun)])]
            B = B[np.isin(ib, comun)][np.argsort(ib[np.isin(ib, comun)])]
            s = separacion(A, B)
            filas.append(dict(pooling=pooling, px=px, resolucion=etiqueta,
                              n=len(comun), separacion=round(s, 3),
                              img_s=round(vps, 0)))
            print(f"  {pooling:<13} {etiqueta:<18} n={len(comun):>5}"
                  f"   separacion {s:5.2f}   {vps:5.0f} img/s", flush=True)

    r = pd.DataFrame(filas).sort_values("separacion", ascending=False)
    print(f"\n{'='*64}\n  RESULTADO\n{'='*64}")
    print(r.to_string(index=False))
    g = r.iloc[0]
    print(f"\n  GANA: pooling={g.pooling}  px={g.px}  ({g.resolucion})")
    print(f"  Se escribe en params.yaml y NO se vuelve a tocar.")
    r.to_csv(VECTORS / "humo.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
