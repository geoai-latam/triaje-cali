"""
Paso 2.2b — Lo que la compuerta 2 debio probar: el detector post-only.

La compuerta anterior midio la Via B -- coseno bitemporal -- y fallo: 0 de 17
destruidos limpios por encima del percentil 90, con percentil mediano 41,7.
Ese resultado es valido y publicable, pero probaba el EXPERIMENTO, no el
producto. La arquitectura dice desde el principio que el detector primario es
post-only. Error de diseno de la compuerta, no del proyecto.

QUE SE MIDE AQUI
Si los embeddings de la sola fecha 2026 separan los destruidos del fondo. Es
lo que hace HASTE, desplegado en 30+ respuestas reales, y lo que hace
Copernicus, que deriva su grading de la imagen posterior.

Con 21 positivos no cabe entrenar un clasificador serio. Se mide SEPARABILIDAD,
que es lo que decide si un clasificador con mas etiquetas seria viable:

  1. VECINO MAS CERCANO, dejando uno fuera. Para cada destruido, se mira si su
     vecino mas proximo en el espacio de embeddings es otro destruido o un
     edificio del fondo. Con 21 destruidos entre 4.000, el azar da ~0,5 %.

  2. AUC de la distancia al centroide de los destruidos. Cuanto se aleja de
     0,5 dice cuanta senal hay, sin depender de ningun umbral.

Ambas se calculan tambien sobre los vectores bitemporales, para comparar las
dos vias con la misma vara.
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

from triaje.chips import recorrer                               # noqa: E402
from triaje.config import P, RAW, SELLADO, VECTORS              # noqa: E402

SEMILLA = 20260905
N_FONDO = 4000


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """AUC por conteo de pares. 0,5 = sin senal."""
    todos = np.concatenate([pos, neg])
    r = pd.Series(todos).rank().values
    n1, n0 = len(pos), len(neg)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def vecino_mas_cercano(V: np.ndarray, es_pos: np.ndarray) -> tuple[float, float]:
    """Fraccion de positivos cuyo vecino mas cercano es otro positivo."""
    U = V / np.linalg.norm(V, axis=1, keepdims=True)
    S = U @ U.T
    np.fill_diagonal(S, -np.inf)
    vecino = S.argmax(axis=1)
    acierto = es_pos[vecino][es_pos].mean()
    azar = (es_pos.sum() - 1) / (len(es_pos) - 1)
    return float(acierto), float(azar)


def main() -> int:
    radio = P["metrica"]["radio_acierto_m"]
    df = pd.read_parquet(RAW / "huellas_union.parquet")
    par = pd.read_parquet(RAW / "con_par.parquet")["con_par"].values
    hp = df[par]

    d = json.loads((SELLADO / "destruidos.json").read_text())
    t = Transformer.from_crs("EPSG:4326", "EPSG:9377", always_xy=True)
    P9 = np.array([t.transform(x, y) for x, y, _, _ in d])
    arb = cKDTree(hp[["cx", "cy"]].values)
    dist, j = arb.query(P9)
    idx_dest = np.unique(hp.index[j[dist <= radio]].values)
    print(f"destruidos con huella a <= {radio} m: {len(idx_dest)} de {len(d)}")

    rng = np.random.default_rng(SEMILLA)
    fondo = rng.choice(np.setdiff1d(hp.index.values, idx_dest),
                       size=N_FONDO, replace=False)
    objetivo = hp.loc[np.concatenate([idx_dest, fondo])]
    print(f"a vectorizar: {len(objetivo):,}\n")

    from triaje.embed import cargar, vectorizar as vec
    pth = next((RAW / "dinov3").rglob("*sat493m*.pth"))
    hub = next(p for p in (RAW / "dinov3").rglob("dino-hub") if p.is_dir())
    modelo = cargar(pth, hub)

    V = {}
    for clave in ("pre", "post"):
        lote = P["modelo"]["batch"]
        buf, idxs, out = [], [], []
        for i, chip in recorrer(clave, objetivo):
            buf.append(chip); idxs.append(i)
            if len(buf) == lote:
                out.append(vec(modelo, np.stack(buf), pooling=P["modelo"]["pooling"]))
                buf = []
        if buf:
            out.append(vec(modelo, np.stack(buf), pooling=P["modelo"]["pooling"]))
        V[clave] = (np.vstack(out), np.array(idxs))
        print(f"  {clave}: {len(idxs):,} vectores")

    comun = np.intersect1d(V["pre"][1], V["post"][1])
    def alinear(clave):
        M, ii = V[clave]
        o = np.argsort(ii)
        return M[o][np.isin(np.sort(ii), comun)]
    A, B = alinear("pre"), alinear("post")
    es_dest = np.isin(comun, idx_dest)
    print(f"\n  alineados {len(comun):,}   destruidos {es_dest.sum()}")

    print(f"\n{'='*66}\n  SEPARABILIDAD  ·  destruidos contra fondo\n{'='*66}")
    print(f"  {'representacion':<28}{'vecino+cercano':>16}{'AUC':>10}")
    print("  " + "-" * 54)

    resultados = {}
    for nombre, M in (("post-only (solo 2026)", B),
                      ("pre-only (solo 2022)", A),
                      ("concatenado pre+post", np.hstack([A, B])),
                      ("diferencia post-pre", B - A)):
        ac, az = vecino_mas_cercano(M, es_dest)
        U = M / np.linalg.norm(M, axis=1, keepdims=True)
        centro = U[es_dest].mean(axis=0)
        s = U @ centro
        a = auc(s[es_dest], s[~es_dest])
        resultados[nombre] = (ac, a)
        print(f"  {nombre:<28}{100*ac:>13.1f} %{a:>10.3f}")
    print(f"  {'(azar)':<28}{100*az:>13.1f} %{0.5:>10.3f}")

    # la via B, con la misma vara
    from triaje.blob import coseno
    dc = coseno(A, B)
    a_bi = auc(dc[es_dest], dc[~es_dest])
    print(f"\n  {'coseno bitemporal (Via B)':<28}{'':>15}{a_bi:>10.3f}")

    mejor = max(resultados.items(), key=lambda kv: kv[1][1])
    print(f"\n{'='*66}")
    print(f"  MEJOR: {mejor[0]}   AUC {mejor[1][1]:.3f}")
    print(f"  El AUC de 0,5 es ausencia total de senal. Con 21 positivos el")
    print(f"  intervalo es ancho, asi que esto orienta, no concluye.")
    pd.DataFrame({k: dict(vecino=v[0], auc=v[1]) for k, v in resultados.items()}
                 ).T.to_csv(VECTORS / "postonly.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
