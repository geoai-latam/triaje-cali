"""
Paso 3b — Puntuar y congelar el ranking, desde los vectores ya guardados.

El barrido vectorizo las dos fechas (30 min cada una) y las guardo, pero murio
al apilarlas: acumular dos matrices de 575 MB y duplicarlas en el vstack son
2,3 GB de pico, y el sistema andaba escaso.

Aqui se lee por memoria mapeada y no se copia nada entero. Es barato -- la
parte cara ya esta hecha en disco.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pyproj import Transformer                                  # noqa: E402
from scipy.spatial import cKDTree                               # noqa: E402
from sklearn.linear_model import LogisticRegression             # noqa: E402

from triaje.config import OUTPUTS, P, RAW, SELLADO, VECTORS, hash_config  # noqa: E402


def etiquetas() -> pd.DataFrame:
    """Destruido + Afectado. Los 66 Por Confirmar quedan fuera: son la entrega."""
    t = Transformer.from_crs("EPSG:4326", "EPSG:9377", always_xy=True)
    filas = []
    d = json.loads((SELLADO / "afectaciones.json").read_text(encoding="utf-8"))
    for f in d["features"]:
        g = f.get("geometry") or {}
        if not g.get("rings"):
            continue
        c = (f["attributes"].get("Concepto") or "").strip()
        if c == "Por Confirmar":
            continue
        r = g["rings"][0]
        cx, cy = t.transform(np.mean([p[0] for p in r]), np.mean([p[1] for p in r]))
        filas.append(dict(cx=cx, cy=cy, clase=c,
                          obs=(f["attributes"].get("obs") or "")[:60]))
    d = json.loads((SELLADO / "copernicus_pts.json").read_text(encoding="utf-8"))
    mp = {"Destroyed": "Destruido", "Damaged": "Afectado",
          "Possibly damaged": "Afectado"}
    for f in d["features"]:
        cx, cy = t.transform(f["geometry"]["x"], f["geometry"]["y"])
        cl = mp.get((f["attributes"].get("damage_gra") or "").strip())
        if cl:
            filas.append(dict(cx=cx, cy=cy, clase=cl, obs="copernicus"))
    return pd.DataFrame(filas)


def por_confirmar() -> pd.DataFrame:
    """Los 66 que esperan verificacion. Son el producto, no datos."""
    t = Transformer.from_crs("EPSG:4326", "EPSG:9377", always_xy=True)
    d = json.loads((SELLADO / "afectaciones.json").read_text(encoding="utf-8"))
    filas = []
    for f in d["features"]:
        g = f.get("geometry") or {}
        if not g.get("rings"):
            continue
        if (f["attributes"].get("Concepto") or "").strip() != "Por Confirmar":
            continue
        r = g["rings"][0]
        cx, cy = t.transform(np.mean([p[0] for p in r]), np.mean([p[1] for p in r]))
        filas.append(dict(cx=cx, cy=cy, obs=(f["attributes"].get("obs") or "")[:60]))
    return pd.DataFrame(filas)


def main() -> int:
    # memoria mapeada: nunca se copia la matriz entera
    B = np.load(VECTORS / "barrido_post.npy", mmap_mode="r")
    ib = np.load(VECTORS / "barrido_post_idx.npy")
    print(f"vectores post: {B.shape}")

    df = pd.read_parquet(RAW / "huellas_union.parquet",
                         columns=["cx", "cy", "ancho_m", "area_m2", "fuente"])
    hp = df.loc[ib]

    E = etiquetas()
    arb = cKDTree(hp[["cx", "cy"]].values)
    dist, j = arb.query(E[["cx", "cy"]].values)
    R = P["metrica"]["radio_acierto_m"]
    ok = dist <= R
    lab = pd.DataFrame({"idx": ib[j[ok]], "clase": E.clase[ok].values,
                        "obs": E.obs[ok].values})
    lab["p"] = lab.clase.map({"Destruido": 2, "Afectado": 1}).fillna(0)
    lab = lab.sort_values("p", ascending=False).drop_duplicates("idx")
    print(f"etiquetas emparejadas a <= {R} m: {len(lab)}"
          f"  ({(lab.clase=='Destruido').sum()} destruidos,"
          f" {(lab.clase=='Afectado').sum()} afectados)")

    y = np.isin(ib, lab.idx.values).astype(np.int8)
    print(f"positivos para entrenar: {y.sum()}")

    # normalizar por bloques para no duplicar los 575 MB
    Bn = np.empty(B.shape, dtype=np.float32)
    paso = 20000
    for k in range(0, len(B), paso):
        blq = np.asarray(B[k:k + paso], dtype=np.float32)
        Bn[k:k + paso] = blq / np.linalg.norm(blq, axis=1, keepdims=True)
    del B

    lr = LogisticRegression(max_iter=4000, C=1.0, class_weight="balanced")
    lr.fit(Bn, y)
    s = np.empty(len(Bn), dtype=np.float32)
    for k in range(0, len(Bn), paso):
        s[k:k + paso] = lr.predict_proba(Bn[k:k + paso])[:, 1]
    del Bn

    out = hp.copy()
    out["score"] = s
    out["etiqueta"] = lab.set_index("idx").clase.reindex(ib).values
    out["obs"] = lab.set_index("idx").obs.reindex(ib).values
    out = out.sort_values("score", ascending=False)
    out.insert(0, "rango", np.arange(1, len(out) + 1))

    OUTPUTS.mkdir(exist_ok=True)
    out.to_parquet(OUTPUTS / "ranking.parquet")
    out.head(5000).to_csv(OUTPUTS / "ranking_top5000.csv", index=False)

    h = hashlib.sha256(np.ascontiguousarray(out.score.values)).hexdigest()
    (OUTPUTS / "ranking.sha256").write_text(
        f"ranking {h}\nparams  {hash_config()}\n", encoding="utf-8")

    print(f"\n{'='*66}\n  RANKING CONGELADO  ·  {len(out):,} edificios\n{'='*66}")
    print(f"  sha256 ranking {h[:16]}...   params {hash_config()[:16]}...")
    print(f"\n  {'lista':>8}{'destruidos':>12}{'afectados':>11}{'SIN REPORTAR':>14}")
    nd = int((out.etiqueta == "Destruido").sum())
    for n in (100, 200, 500, 1000, 1403, 5000):
        t = out.head(n)
        d = int((t.etiqueta == "Destruido").sum())
        a = int((t.etiqueta == "Afectado").sum())
        print(f"  {n:>8,}{d:>8} /{nd:<3}{a:>10}{n-d-a:>13,}")

    # los 66 Por Confirmar, con su posicion en el ranking
    PC = por_confirmar()
    dpc, jpc = arb.query(PC[["cx", "cy"]].values)
    PC["idx"] = ib[jpc]
    PC["dist_m"] = dpc.round(1)
    rango = out.set_index(out.index)["rango"]
    PC["rango"] = [int(rango.get(i, -1)) for i in PC.idx]
    PC = PC[dpc <= R].sort_values("rango")
    PC.to_csv(OUTPUTS / "por_confirmar_rankeados.csv", index=False)
    print(f"\n  LOS 66 POR CONFIRMAR: {len(PC)} emparejados a <= {R} m")
    print(f"    en el top 1.403: {(PC.rango <= 1403).sum()}"
          f"   ·  en el top 5.000: {(PC.rango <= 5000).sum()}")
    print(f"    mejor rango {PC.rango.min():,}   mediana {int(PC.rango.median()):,}")
    print(f"\n  -> {OUTPUTS/'ranking.parquet'}")
    print(f"  -> {OUTPUTS/'ranking_top5000.csv'}")
    print(f"  -> {OUTPUTS/'por_confirmar_rankeados.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
