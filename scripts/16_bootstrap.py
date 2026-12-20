"""
Paso 1' -- Sonda entrenada SIN etiquetas humanas: las semillas las pone el LLM.

Entrada: outputs/cuadricula/recuadros_semilla.csv (13_cuadricula.py sobre las celdas
elegidas por 15_semilla.py con el ShakeMap). Ninguna de esas decisiones usa los
171 reportes.

Etiquetas semilla, del recuadro al edificio (la rejilla 3x3 de 20 m dice donde):
  positivo  huella cuyo centroide cae en una casilla marcada de un recuadro con
            dano (COLLAPSE / PARTIAL_COLLAPSE / DEBRIS) y confianza segun variante
  negativo  huella en un recuadro NO_VISIBLE_DAMAGE
Se prueban variantes:
  A  positivos HIGH,           contra el resto de la ciudad (como la sonda original)
  B  positivos HIGH,           contra los negativos explicitos de la semilla
  C  positivos HIGH + MEDIUM,  contra el resto de la ciudad

Evaluacion (lo unico que mira los reportes): AUC y destruidos en el 1 % superior,
SOLO sobre edificios fuera de las celdas semilla; y la grilla de 250 m con
binomial + BH igual que 11_zonas.py. Se compara con la sonda supervisada (0,809).

uso: python scripts/16_bootstrap.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

RAIZ = Path(__file__).resolve().parents[1]
OUT = RAIZ / "outputs" / "semilla"
V = RAIZ / "data" / "vectors"
POS = ["TOP_LEFT", "TOP", "TOP_RIGHT", "LEFT", "CENTER", "RIGHT", "BOTTOM_LEFT", "BOTTOM", "BOTTOM_RIGHT"]
DANO = {"COLLAPSE", "PARTIAL_COLLAPSE", "DEBRIS"}


def norm_mmap(path):
    M = np.load(path, mmap_mode="r")
    out = np.empty(M.shape, np.float32)
    for k in range(0, len(M), 20000):
        b = np.asarray(M[k:k + 20000], np.float32)
        out[k:k + 20000] = b / np.linalg.norm(b, axis=1, keepdims=True)
    return out


def casillas(loc: str) -> set[int]:
    """'TOP, CENTER' -> {1, 4}. Fila 0 = arriba (norte)."""
    if not isinstance(loc, str):
        return set()
    return {POS.index(p.strip()) for p in loc.upper().replace(";", ",").split(",") if p.strip() in POS}


def etiquetas_semilla(r: pd.DataFrame, T: pd.DataFrame, confs: set[str]) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve (positivo, negativo_explicito) por edificio."""
    pos = np.zeros(len(r), bool)
    neg = np.zeros(len(r), bool)
    cx, cy = r.cx.values, r.cy.values
    for t in T.itertuples():
        x0, y1 = t.cx - 30, t.cy + 30                       # ventana de 60 m, origen arriba-izquierda
        dentro = (cx >= x0) & (cx < x0 + 60) & (cy > y1 - 60) & (cy <= y1)
        if not dentro.any():
            continue
        if t.cat in DANO and t.conf in confs:
            col = ((cx[dentro] - x0) // 20).astype(int).clip(0, 2)
            fil = ((y1 - cy[dentro]) // 20).astype(int).clip(0, 2)
            cas = casillas(t.location)
            idx = np.where(dentro)[0]
            pos[idx[np.isin(fil * 3 + col, list(cas))]] = True
        elif t.cat == "NO_VISIBLE_DAMAGE":
            nucleo = (cx >= t.cx - 25) & (cx < t.cx + 25) & (cy >= t.cy - 25) & (cy < t.cy + 25)
            neg |= nucleo
    return pos, neg & ~pos


def celdas_calientes(r: pd.DataFrame, s: np.ndarray) -> pd.DataFrame:
    top = s >= np.quantile(s, 0.99)
    g = (r.assign(top=top).groupby(["gx", "gy"])
          .agg(n=("cx", "size"), k=("top", "sum"),
               destr=("etiqueta", lambda e: (e == "Destruido").sum()),
               afect=("etiqueta", lambda e: e.notna().sum())).reset_index())
    g = g[g.n >= 10].copy()
    p = binom.sf(g.k - 1, g.n, 0.01)
    o = np.argsort(p)
    m = len(p)
    q = np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    g["q"] = np.empty(m)
    g.loc[g.index[o], "q"] = q
    return g


def main() -> int:
    ib = np.load(V / "barrido_post_idx.npy")
    r = pd.read_parquet(RAIZ / "outputs" / "ranking.parquet").loc[ib]
    r["gx"], r["gy"] = (r.cx // 250).astype(int), (r.cy // 250).astype(int)
    yd = (r.etiqueta == "Destruido").values                  # solo para evaluar
    ya = r.etiqueta.notna().values
    T = pd.read_csv(RAIZ / "outputs" / "cuadricula" / "recuadros_semilla.csv")
    T = T[T.cat.notna()]
    sem = set(zip(pd.read_csv(OUT / "celdas_semilla.csv").gx, pd.read_csv(OUT / "celdas_semilla.csv").gy))
    en_sem = np.array([(a, b) in sem for a, b in zip(r.gx, r.gy)])
    fuera = ~en_sem
    print(f"recuadros semilla leidos: {len(T)}  ·  edificios en celdas semilla: {en_sem.sum():,}")
    print(pd.crosstab(T.cat, T.conf, margins=True).to_string(), "\n")

    Po = norm_mmap(V / "barrido_post.npy")
    oof = pd.read_parquet(RAIZ / "outputs" / "zonas" / "edificios_oof.parquet").loc[ib, "s_oof"].values

    def medir(nombre, s):
        k = int(fuera.sum() * 0.01)
        top = np.argsort(-s[fuera])[:k]
        g = celdas_calientes(r, s)
        h = g[g.q < 0.05]
        print(f"{nombre:44s} AUC destr {roc_auc_score(yd[fuera], s[fuera]):.3f}  "
              f"AUC reportados {roc_auc_score(ya[fuera], s[fuera]):.3f}  "
              f"destr@1% {yd[fuera][top].sum()}/{yd[fuera].sum()}  "
              f"celdas {len(h):3d} ({len(h) * .0625:4.1f} km2) con {h.destr.sum()}/{g.destr.sum()} destr")
        return g

    res = {}
    for clave, confs, contra in (("A", {"HIGH"}, "resto"), ("B", {"HIGH"}, "negativos semilla"),
                                 ("C", {"HIGH", "MEDIUM"}, "resto")):
        pos, neg = etiquetas_semilla(r, T, confs)
        if pos.sum() < 3:
            print(f"variante {clave}: solo {pos.sum()} positivos, no se entrena")
            continue
        if contra == "resto":
            X, y = Po, pos.astype(np.int8)
        else:
            m = pos | neg
            X, y = Po[m], pos[m].astype(np.int8)
        lr = LogisticRegression(max_iter=4000, C=1.0, class_weight="balanced").fit(X, y)
        s = lr.predict_proba(Po)[:, 1]
        print(f"variante {clave}: {pos.sum()} positivos ({contra}: {(~pos).sum() if contra == 'resto' else neg.sum():,}); "
              f"de esos positivos, {yd[pos].sum()} destr y {ya[pos].sum()} reportados")
        res[clave] = (s, medir(f"  sonda semilla {clave} (sin etiquetas humanas)", s))
    print()
    medir("  referencia: sonda supervisada (CV espacial)", oof)

    if res:
        mejor = max(res, key=lambda k: roc_auc_score(yd[fuera], res[k][0][fuera]))
        s, g = res[mejor]
        pd.DataFrame({"s_semilla": s}, index=r.index).to_parquet(OUT / "score_semilla.parquet")
        g.to_csv(OUT / "celdas_semilla_score.csv", index=False)
        print(f"\n-> mejor variante {mejor}: {OUT / 'score_semilla.parquet'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
