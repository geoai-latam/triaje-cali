"""
Paso 2.2c — Entrenar con TODAS las etiquetas disponibles, no solo 20.

Hasta aqui la sonda se entreno con los 39 destruidos, de los que solo 20 tenian
huella dentro del radio congelado. Pero la verdad sellada trae mucho mas:

  capa Afectaciones   338 poligonos: 29 Destruido, 243 Afectado, 66 Por Confirmar
  capa Copernicus      21 puntos:    10 Destroyed, 6 Damaged, 5 Possibly damaged

Los 66 Por Confirmar NO entran: son la entrega del proyecto, no datos.

DISENO
Se entrena con Destruido + Afectado -- 272 etiquetas frente a 20, trece veces
mas -- pero se EVALUA sobre la clase que el analisis del techo dice que es la
unica observable desde vista cenital: los destruidos. Mas datos de
entrenamiento, misma vara de medida.

Se mide ademas si los Afectado son detectables por si mismos. El techo predice
que no -- son mayormente D1-D2, que no se ven desde arriba -- y conviene
comprobarlo en vez de suponerlo.

RADIO
Se reporta con el radio congelado de 18,1 m Y con 30 m como analisis de
sensibilidad, claramente etiquetado. No se cambia el parametro: se muestra
cuanto depende de el.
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
from sklearn.linear_model import LogisticRegression             # noqa: E402
from sklearn.metrics import roc_auc_score                       # noqa: E402
from sklearn.model_selection import StratifiedKFold             # noqa: E402

from triaje.chips import recorrer                               # noqa: E402
from triaje.config import P, RAW, SELLADO, VECTORS              # noqa: E402

SEM = 20260905
N_FONDO = 8000


def etiquetas() -> pd.DataFrame:
    """Todas las etiquetas utilizables, en EPSG:9377. Sin los Por Confirmar."""
    t = Transformer.from_crs("EPSG:4326", "EPSG:9377", always_xy=True)
    filas = []

    d = json.loads((SELLADO / "afectaciones.json").read_text(encoding="utf-8"))
    for f in d["features"]:
        g = f.get("geometry") or {}
        if not g.get("rings"):
            continue
        r = g["rings"][0]
        x, y = np.mean([p[0] for p in r]), np.mean([p[1] for p in r])
        c = (f["attributes"].get("Concepto") or "").strip()
        if c == "Por Confirmar":          # la entrega, no datos
            continue
        cx, cy = t.transform(x, y)
        filas.append(dict(cx=cx, cy=cy, clase=c, capa="afectaciones",
                          obs=(f["attributes"].get("obs") or "")[:40]))

    d = json.loads((SELLADO / "copernicus_pts.json").read_text(encoding="utf-8"))
    mapa = {"Destroyed": "Destruido", "Damaged": "Afectado",
            "Possibly damaged": "Afectado"}
    for f in d["features"]:
        g = f["geometry"]
        cx, cy = t.transform(g["x"], g["y"])
        gr = (f["attributes"].get("damage_gra") or "").strip()
        filas.append(dict(cx=cx, cy=cy, clase=mapa.get(gr, gr),
                          capa="copernicus", obs=gr))
    return pd.DataFrame(filas)


def probe(X, y, nombre, top_pct=0.01):
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEM)
    s = np.zeros(len(y))
    for tr, te in cv.split(X, y):
        lr = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced")
        lr.fit(X[tr], y[tr])
        s[te] = lr.predict_proba(X[te])[:, 1]
    return s, roc_auc_score(y, s)


def recall_en_top(s, mascara, pct=0.01):
    n = int(pct * len(s))
    top = np.argsort(-s)[:n]
    if mascara.sum() == 0:
        return np.nan, 0, 0
    hits = int(mascara[top].sum())
    return hits / mascara.sum(), hits, int(mascara.sum())


def main() -> int:
    E = etiquetas()
    print("ETIQUETAS DISPONIBLES (sin los 66 Por Confirmar)")
    print(E.groupby(["capa", "clase"]).size().to_string())

    df = pd.read_parquet(RAW / "huellas_union.parquet")
    par = pd.read_parquet(RAW / "con_par.parquet")["con_par"].values
    hp = df[par]
    arb = cKDTree(hp[["cx", "cy"]].values)
    dist, j = arb.query(E[["cx", "cy"]].values)

    for R in (P["metrica"]["radio_acierto_m"], 30.0):
        m = dist <= R
        etq = "congelado" if R < 20 else "SENSIBILIDAD"
        print(f"\n  radio {R:.1f} m ({etq}): {m.sum()} de {len(E)} emparejadas")
        print("   " + E[m].clase.value_counts().to_string().replace("\n", "\n   "))

    R = P["metrica"]["radio_acierto_m"]
    ok = dist <= R
    idx = hp.index[j[ok]].values
    clases = E.clase[ok].values
    # una huella puede recibir dos etiquetas: se queda la mas grave
    orden = {"Destruido": 2, "Afectado": 1}
    tabla = pd.DataFrame({"idx": idx, "clase": clases})
    tabla["p"] = tabla.clase.map(orden).fillna(0)
    tabla = tabla.sort_values("p", ascending=False).drop_duplicates("idx")
    print(f"\n  huellas etiquetadas unicas: {len(tabla)}")
    print("   " + tabla.clase.value_counts().to_string().replace("\n", "\n   "))

    rng = np.random.default_rng(SEM)
    fondo = rng.choice(np.setdiff1d(hp.index.values, tabla.idx.values),
                       size=N_FONDO, replace=False)
    obj = hp.loc[np.concatenate([tabla.idx.values, fondo])]
    print(f"\n  a vectorizar: {len(obj):,}")

    from triaje.embed import cargar, vectorizar as vec
    pth = next((RAW / "dinov3").rglob("*sat493m*.pth"))
    hub = next(p for p in (RAW / "dinov3").rglob("dino-hub") if p.is_dir())
    modelo = cargar(pth, hub)

    V = {}
    for clave in ("pre", "post"):
        buf, ii, out = [], [], []
        for i, c in recorrer(clave, obj):
            buf.append(c); ii.append(i)
            if len(buf) == P["modelo"]["batch"]:
                out.append(vec(modelo, np.stack(buf), pooling="cls")); buf = []
        if buf:
            out.append(vec(modelo, np.stack(buf), pooling="cls"))
        V[clave] = (np.vstack(out), np.array(ii))
        print(f"   {clave}: {len(ii):,}")

    com = np.intersect1d(V["pre"][1], V["post"][1])
    al = lambda k: (lambda M, i: M[np.argsort(i)][np.isin(np.sort(i), com)])(*V[k])
    A, B = al("pre"), al("post")

    cl = pd.Series(index=com, dtype=object)
    cl.loc[:] = "fondo"
    cl.loc[cl.index.isin(tabla.idx.values)] = \
        tabla.set_index("idx").clase.reindex(com).dropna()
    es_dest = (cl.values == "Destruido")
    es_afec = (cl.values == "Afectado")
    print(f"\n  alineados {len(com):,}   destruidos {es_dest.sum()}"
          f"   afectados {es_afec.sum()}")

    print(f"\n{'='*70}\n  ENTRENANDO CON TODAS LAS ETIQUETAS\n{'='*70}")
    print(f"  {'objetivo de entrenamiento':<32}{'AUC':>8}"
          f"{'rec@1% destruidos':>20}{'rec@1% afectados':>19}")
    print("  " + "-" * 78)

    for nombre, y in (("solo Destruido", es_dest.astype(int)),
                      ("Destruido + Afectado", (es_dest | es_afec).astype(int))):
        for rep, M in (("post-only", B), ("concatenado", np.hstack([A, B]))):
            s, auc = probe(M, y, nombre)
            rd, hd, nd = recall_en_top(s, es_dest)
            ra, ha, na = recall_en_top(s, es_afec)
            print(f"  {nombre + ' · ' + rep:<32}{auc:>8.3f}"
                  f"{100*rd:>16.0f} % ({hd}/{nd}){100*ra:>13.0f} % ({ha}/{na})")

    # son los Afectado detectables por si mismos?
    s, auc = probe(B, es_afec.astype(int), "afectados")
    print(f"\n  Afectado contra fondo, post-only:  AUC {auc:.3f}")
    print("  El techo predice que no deberian verse: son mayormente D1-D2.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
