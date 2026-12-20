"""
Paso 3 — EL BARRIDO. Rankear los 140.292 edificios del solape.

Esto produce el entregable. No es un experimento mas: es la lista.

QUE HACE
  1. Vectoriza los 140.292 edificios con par, en la fecha posterior (post-only,
     que es el detector decidido) y tambien en la previa, para poder reportar
     despues las comparaciones sin volver a correr.
  2. Entrena la sonda con TODAS las etiquetas disponibles (Destruido +
     Afectado, sin los 66 Por Confirmar).
  3. Puntua los 140.292 y ordena.
  4. Congela el ranking con hash de params.yaml y del propio resultado.

Tras esto: cruzar contra los 338 reportes, sacar los candidatos que nadie
reporto, y pasar los mejores por la lectura del modelo de lenguaje.

Tiempo estimado: ~25 min de GPU mas el coste de descomprimir 812 bloques.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pyproj import Transformer                                  # noqa: E402
from scipy.spatial import cKDTree                               # noqa: E402
from sklearn.linear_model import LogisticRegression             # noqa: E402

from triaje.chips import recorrer                               # noqa: E402
from triaje.config import (OUTPUTS, P, RAW, SELLADO, VECTORS,    # noqa: E402
                           hash_config)

SEM = 20260905


def etiquetas() -> pd.DataFrame:
    t = Transformer.from_crs("EPSG:4326", "EPSG:9377", always_xy=True)
    filas = []
    d = json.loads((SELLADO / "afectaciones.json").read_text(encoding="utf-8"))
    for f in d["features"]:
        g = f.get("geometry") or {}
        if not g.get("rings"):
            continue
        r = g["rings"][0]
        c = (f["attributes"].get("Concepto") or "").strip()
        if c == "Por Confirmar":
            continue
        cx, cy = t.transform(np.mean([p[0] for p in r]), np.mean([p[1] for p in r]))
        filas.append(dict(cx=cx, cy=cy, clase=c))
    d = json.loads((SELLADO / "copernicus_pts.json").read_text(encoding="utf-8"))
    mp = {"Destroyed": "Destruido", "Damaged": "Afectado",
          "Possibly damaged": "Afectado"}
    for f in d["features"]:
        cx, cy = t.transform(f["geometry"]["x"], f["geometry"]["y"])
        filas.append(dict(cx=cx, cy=cy,
                          clase=mp.get((f["attributes"].get("damage_gra") or "").strip())))
    return pd.DataFrame(filas).dropna(subset=["clase"])


def vectorizar_todo(modelo, huellas, clave: str):
    from triaje.embed import vectorizar as vec
    lote = P["modelo"]["batch"]
    buf, idxs, out = [], [], []
    t0 = time.time()
    for i, chip in recorrer(clave, huellas):
        buf.append(chip); idxs.append(i)
        if len(buf) == lote:
            out.append(vec(modelo, np.stack(buf), pooling=P["modelo"]["pooling"]))
            buf = []
            if len(idxs) % 10000 < lote:
                v = len(idxs) / (time.time() - t0)
                falta = (len(huellas) - len(idxs)) / max(v, 1e-9) / 60
                print(f"   [{clave}] {len(idxs):>7,}/{len(huellas):,}"
                      f"   {v:5.0f} ed/s   faltan ~{falta:.0f} min", flush=True)
    if buf:
        out.append(vec(modelo, np.stack(buf), pooling=P["modelo"]["pooling"]))
    M = np.vstack(out).astype(np.float32)
    print(f"   [{clave}] {len(idxs):,} en {(time.time()-t0)/60:.1f} min", flush=True)
    return M, np.array(idxs)


def main() -> int:
    df = pd.read_parquet(RAW / "huellas_union.parquet")
    par = pd.read_parquet(RAW / "con_par.parquet")["con_par"].values
    hp = df[par]
    print(f"BARRIDO  ·  {len(hp):,} edificios con par\n")

    from triaje.embed import cargar
    pth = next((RAW / "dinov3").rglob("*sat493m*.pth"))
    hub = next(p for p in (RAW / "dinov3").rglob("dino-hub") if p.is_dir())
    modelo = cargar(pth, hub)

    V = {}
    for clave in ("post", "pre"):
        M, ii = vectorizar_todo(modelo, hp, clave)
        np.save(VECTORS / f"barrido_{clave}.npy", M)
        np.save(VECTORS / f"barrido_{clave}_idx.npy", ii)
        V[clave] = (M, ii)

    com = np.intersect1d(V["post"][1], V["pre"][1])
    al = lambda k: (lambda M, i: M[np.argsort(i)][np.isin(np.sort(i), com)])(*V[k])
    B = al("post")
    print(f"\n  vectores alineados: {len(com):,}")

    # etiquetas -> indices
    E = etiquetas()
    arb = cKDTree(hp[["cx", "cy"]].values)
    dist, j = arb.query(E[["cx", "cy"]].values)
    R = P["metrica"]["radio_acierto_m"]
    ok = dist <= R
    lab = pd.DataFrame({"idx": hp.index[j[ok]].values, "clase": E.clase[ok].values})
    lab["p"] = lab.clase.map({"Destruido": 2, "Afectado": 1}).fillna(0)
    lab = lab.sort_values("p", ascending=False).drop_duplicates("idx")
    print(f"  etiquetas emparejadas: {len(lab)}"
          f"   ({(lab.clase=='Destruido').sum()} destruidos)")

    y = np.isin(com, lab.idx.values).astype(int)
    Bn = B / np.linalg.norm(B, axis=1, keepdims=True)
    lr = LogisticRegression(max_iter=4000, C=1.0, class_weight="balanced")
    lr.fit(Bn, y)
    s = lr.predict_proba(Bn)[:, 1]
    print(f"  sonda entrenada sobre {y.sum()} positivos")

    out = hp.loc[com].copy()
    out["score"] = s
    out["etiqueta"] = lab.set_index("idx").clase.reindex(com).values
    out = out.sort_values("score", ascending=False)
    out["rango"] = np.arange(1, len(out) + 1)

    cols = ["rango", "score", "etiqueta", "cx", "cy", "ancho_m", "area_m2", "fuente"]
    dest = OUTPUTS / "ranking.parquet"
    out[cols + ["wkt"]].to_parquet(dest)
    out[cols].head(5000).to_csv(OUTPUTS / "ranking_top5000.csv", index=False)

    h = hashlib.sha256(out.score.values.tobytes()).hexdigest()
    (OUTPUTS / "ranking.sha256").write_text(
        f"ranking {h}\nparams  {hash_config()}\n", encoding="utf-8")

    print(f"\n{'='*62}\n  RANKING CONGELADO\n{'='*62}")
    print(f"  {len(out):,} edificios ordenados")
    print(f"  sha256 ranking {h[:16]}...")
    print(f"  sha256 params  {hash_config()[:16]}...")
    for n in (100, 200, 500, 1000, 1403):
        top = out.head(n)
        d = (top.etiqueta == "Destruido").sum()
        a = (top.etiqueta == "Afectado").sum()
        print(f"  top {n:>5}:  {d:>3} destruidos  ·  {a:>3} afectados"
              f"  ·  {n-d-a:>5} sin etiqueta previa")
    print(f"\n  -> {dest}")
    print(f"  -> {OUTPUTS/'ranking_top5000.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
