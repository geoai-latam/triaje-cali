"""
Evalua la metodologia en la ciudad nueva (ver 20_ciudad.py). La verdad solo mide
o simula los primeros k colapsos reportados.

  A  transferencia: sonda entrenada en Cali, aplicada sin ninguna etiqueta local
  B  regla de arranque: k colapsos de una mitad de la ciudad (bloques de 1 km),
     evaluada en la otra mitad
  C  A + B: los k colapsos locales sumados a las etiquetas de Cali
  D  celdas de 250 m (binomial + BH) con la sonda de 5 colapsos

uso: python scripts/21_evaluar_ciudad.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

RAIZ = Path(__file__).resolve().parents[1]
sp = importlib.util.spec_from_file_location("c", RAIZ / "scripts" / "20_ciudad.py")
C = importlib.util.module_from_spec(sp); sp.loader.exec_module(C)
R_ACIERTO = C.P["metrica"]["radio_acierto_m"]
SEM = 20261014


def norm(M):
    M = np.asarray(M, np.float32)
    return M / np.linalg.norm(M, axis=1, keepdims=True)


def cali():
    ib = np.load(RAIZ / "data/vectors/barrido_post_idx.npy")
    r = pd.read_parquet(RAIZ / "outputs/ranking.parquet", columns=["etiqueta"]).loc[ib]
    M = np.load(RAIZ / "data/vectors/barrido_post.npy", mmap_mode="r")
    rng = np.random.default_rng(SEM)
    neg = rng.choice(np.where(r.etiqueta.isna())[0], 30000, replace=False)
    pos_t = np.where(r.etiqueta.notna())[0]; pos_d = np.where(r.etiqueta == "Destruido")[0]
    sel = np.r_[pos_t, neg]
    X = norm(M[np.sort(sel)]); orden = np.sort(sel)
    return X, np.isin(orden, pos_t), np.isin(orden, pos_d)


def metricas(s, yd, ya, ev):
    k1, k5 = int(ev.sum() * .01), int(ev.sum() * .05)
    o = np.argsort(-s[ev])
    return dict(auc_d=roc_auc_score(yd[ev], s[ev]), auc_a=roc_auc_score(ya[ev], s[ev]),
                d1=yd[ev][o[:k1]].sum(), d5=yd[ev][o[:k5]].sum(), nd=yd[ev].sum())


def main() -> int:
    h = C.huellas()
    M, ii = C.embed(h)
    X = norm(M); hh = h.loc[ii].reset_index()
    E = C.verdad(h)
    E = E[E.dist <= R_ACIERTO]
    pr = {"Destruido": 2, "Afectado": 1, "Por Confirmar": 0}
    E = E.assign(p=E.clase.map(pr)).sort_values("p", ascending=False).drop_duplicates("idx")
    lab = E.set_index("idx").clase.reindex(hh["index"]).values
    yd = lab == "Destruido"; ya = pd.notna(lab) & (lab != "Por Confirmar")
    print(f"\nBuenaventura: {len(hh):,} edificios con embedding · {yd.sum()} destruidos · {ya.sum()} con dano reportado\n")
    todos = np.ones(len(hh), bool)

    # A -- transferencia desde Cali
    Xc, yc_t, yc_d = cali()
    for nombre, y in (("todas las etiquetas", yc_t), ("solo destruidos", yc_d)):
        lr = LogisticRegression(max_iter=4000, class_weight="balanced").fit(Xc, y)
        m = metricas(X @ lr.coef_[0], yd, ya, todos)
        print(f"A  sonda de Cali ({nombre:20s})  AUC destr {m['auc_d']:.3f}  AUC reportados {m['auc_a']:.3f}  "
              f"destr en 1 % {m['d1']}/{m['nd']}  en 5 % {m['d5']}/{m['nd']}")
    lr_cali = LogisticRegression(max_iter=4000, class_weight="balanced").fit(Xc, yc_t)
    hh["s_cali"] = X @ lr_cali.coef_[0]                         # se guarda para el mapa (14_proyecto_pro.py)

    # B / C -- k colapsos de una mitad, evaluar en la otra
    blk = (hh.cx // 1000).astype(int).values * 10000 + (hh.cy // 1000).astype(int).values
    ub = np.unique(blk); rng = np.random.default_rng(SEM)
    print(f"\n   (azar: 1 % de los destruidos en el 1 % superior, 5 % en el 5 %)")
    for k in (3, 5, 8, 20, 50):
        rb, rc = [], []
        for it in range(10):
            A = np.isin(blk, rng.choice(ub, len(ub) // 2, replace=False))
            pool = np.where(yd & A)[0]
            if len(pool) < k:
                continue
            tr = rng.choice(pool, k, replace=False)
            y = np.zeros(len(hh), np.int8); y[tr] = 1
            lr = LogisticRegression(max_iter=3000, class_weight="balanced").fit(X, y)
            rb.append(metricas(X @ lr.coef_[0], yd, ya, ~A))
            Xm = np.vstack([Xc, X[tr]]); ym = np.r_[yc_t, np.ones(k, bool)]
            w = np.r_[np.ones(len(Xc)), np.full(k, 20.0)]           # lo local pesa mas
            lr2 = LogisticRegression(max_iter=3000, class_weight="balanced").fit(Xm, ym, sample_weight=w)
            rc.append(metricas(X @ lr2.coef_[0], yd, ya, ~A))
        for et, rr in (("B  k colapsos locales      ", rb), ("C  Cali + k colapsos locales", rc)):
            if not rr:
                continue
            d = pd.DataFrame(rr)
            print(f"{et} k={k:2d}  AUC destr {d.auc_d.mean():.3f} [{d.auc_d.min():.2f}-{d.auc_d.max():.2f}]  "
                  f"destr en 1 % {d.d1.sum()/d.nd.sum():.0%}  en 5 % {d.d5.sum()/d.nd.sum():.0%}  (n={len(d)})")

    # D -- celdas con la sonda de 5 colapsos (en toda la ciudad)
    tr = rng.choice(np.where(yd)[0], 5, replace=False)
    y = np.zeros(len(hh), np.int8); y[tr] = 1
    s = X @ LogisticRegression(max_iter=3000, class_weight="balanced").fit(X, y).coef_[0]
    hh["s"], hh["yd"], hh["ya"] = s, yd, ya
    hh["top"] = s >= np.quantile(s, .99)
    hh["gx"], hh["gy"] = (hh.cx // 250).astype(int), (hh.cy // 250).astype(int)
    g = hh.groupby(["gx", "gy"]).agg(n=("s", "size"), k=("top", "sum"), d=("yd", "sum"), a=("ya", "sum")).reset_index()
    g = g[g.n >= 10].reset_index(drop=True)
    p = binom.sf(g.k - 1, g.n, .01); o = np.argsort(p); m = len(p)
    q = np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    g.loc[o, "q"] = q
    hot = g[g.q < .05]
    print(f"\nD  celdas calientes (5 colapsos, BH 5 %): {len(hot)} de {len(g)} celdas ({len(hot)*.0625:.1f} km2, "
          f"{hot.n.sum():,} edificios = {hot.n.sum()/g.n.sum():.0%})  ->  {hot.d.sum()}/{g.d.sum()} destruidos "
          f"({hot.d.sum()/g.d.sum():.0%}), {hot.a.sum()}/{g.a.sum()} reportados")
    hh.to_parquet(C.D / "score_5colapsos.parquet"); g.to_csv(C.D / "celdas_5colapsos.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
