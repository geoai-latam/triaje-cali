"""
Paso 4 -- Zonas de trabajo: celdas de 250 m con exceso de candidatos.

Zonas para la lectura con LLM.

1. Score fuera de muestra con CV por bloques espaciales (2 km) -> el ranking
   congelado es in-sample para los 171 etiquetados; aqui nadie se puntua a si mismo.
   Se compara contra CV aleatoria para medir la inflacion (pendiente 4 de ESTADO).
2. Cambio coseno 1-cos(pre, post) por edificio.
3. Grilla de 250 m: conteo de top-1 % por celda contra lo esperado (binomial, BH).
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import binom, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "outputs/zonas"; OUT.mkdir(exist_ok=True)
V = ROOT / "data/vectors"
ib = np.load(V / "barrido_post_idx.npy")
r = pd.read_parquet(ROOT / "outputs/ranking.parquet").loc[ib]
y = r.etiqueta.notna().values.astype(np.int8)
yd = (r.etiqueta == "Destruido").values

def norm_mmap(path):
    M = np.load(path, mmap_mode="r"); out = np.empty(M.shape, np.float32)
    for k in range(0, len(M), 20000):
        b = np.asarray(M[k:k+20000], np.float32)
        out[k:k+20000] = b / np.linalg.norm(b, axis=1, keepdims=True)
    return out

Po = norm_mmap(V / "barrido_post.npy")
Pr = norm_mmap(V / "barrido_pre.npy")
cambio = 1 - np.einsum("ij,ij->i", Pr, Po)
del Pr

def oof(grupos):
    s = np.empty(len(y), np.float32)
    for g in np.unique(grupos):
        te = grupos == g
        lr = LogisticRegression(max_iter=4000, C=1.0, class_weight="balanced")
        t = time.time(); lr.fit(Po[~te], y[~te])
        s[te] = lr.predict_proba(Po[te])[:, 1]
        print(f"  pliegue {g}: {te.sum():,} edif, {y[te].sum()} pos, {time.time()-t:.0f}s", flush=True)
    return s

def metricas(s, nombre):
    k = int(len(s) * 0.01); top = np.argsort(-s)[:k]
    rec = y[top].sum() / y.sum(); recd = yd[top].sum() / yd.sum()
    print(f"{nombre:>22}: AUC {roc_auc_score(y, s):.3f} (destr {roc_auc_score(yd, s):.3f})"
          f"  recall@1% {rec:.0%}  destruidos@1% {yd[top].sum()}/{yd.sum()}")

# bloques espaciales de 2 km, asignados a 5 pliegues por bloque
bx = (r.cx.values // 2000).astype(int); by = (r.cy.values // 2000).astype(int)
bloque = pd.factorize(bx.astype(np.int64) * 100000 + by)[0]
rng = np.random.default_rng(20261013)
perm = rng.permutation(bloque.max() + 1)
g_esp = perm[bloque] % 5
g_ale = rng.integers(0, 5, len(y))

print("CV espacial (bloques 2 km):"); s_esp = oof(g_esp)
print("CV aleatoria:");               s_ale = oof(g_ale)
print()
metricas(s_ale, "CV aleatoria")
metricas(s_esp, "CV espacial")
metricas(cambio, "coseno 1-cos")
metricas(r.score.values, "ranking (in-sample)")

# ---- grilla 250 m ----
C = 250
r = r.assign(s_oof=s_esp, cambio=cambio,
             gx=(r.cx.values // C).astype(int), gy=(r.cy.values // C).astype(int))
thr_s = np.quantile(s_esp, 0.99); thr_c = np.quantile(cambio, 0.99)
r["top_s"] = r.s_oof >= thr_s; r["top_c"] = r.cambio >= thr_c
g = r.groupby(["gx", "gy"]).agg(n=("rango", "size"), k_s=("top_s", "sum"), k_c=("top_c", "sum"),
                                cambio_med=("cambio", "mean"), s_med=("s_oof", "mean"),
                                destr=("etiqueta", lambda e: (e == "Destruido").sum()),
                                afect=("etiqueta", lambda e: (e == "Afectado").sum())).reset_index()
g = g[g.n >= 10].copy()
for col in ("s", "c"):
    p = binom.sf(g[f"k_{col}"] - 1, g.n, 0.01)
    o = np.argsort(p); m = len(p)
    q = np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    qq = np.empty(m); qq[o] = q
    g[f"p_{col}"] = p; g[f"q_{col}"] = qq

print(f"\nGrilla {C} m: {len(g):,} celdas con >=10 edificios")
print(f"  rho Spearman score-oof vs coseno, por edificio: {spearmanr(s_esp, cambio)[0]:.3f}")
print(f"  rho por celda (densidad top-1%):                {spearmanr(g.k_s/g.n, g.k_c/g.n)[0]:.3f}")
for col, nom in (("s", "score post-only OOF"), ("c", "coseno")):
    h = g[g[f"q_{col}"] < 0.05]
    print(f"\n  Celdas calientes por {nom} (FDR 5 %): {len(h)}  "
          f"= {len(h)*C*C/1e6:.1f} km2, {h.n.sum():,} edificios")
    print(f"    contienen {h.destr.sum()}/{g.destr.sum()} destruidos, "
          f"{h.afect.sum()}/{g.afect.sum()} afectados, "
          f"{h[f'k_{col}'].sum()}/{g[f'k_{col}'].sum()} del top-1 %")
both = g[(g.q_s < 0.05) & (g.q_c < 0.05)]
print(f"\n  Calientes por AMBOS: {len(both)} celdas")

# ---- salidas para ArcGIS Pro (EPSG:9377) ----
g = g.sort_values("p_s")
g["prioridad"] = np.where(g.q_s < 0.05, np.where(g.q_c < 0.05, "A_ambos", "B_score"),
                          np.where(g.q_c < 0.05, "C_solo_coseno", "-"))
feats = []
for _, c in g[g.prioridad != "-"].iterrows():
    x0, y0 = c.gx * C, c.gy * C
    feats.append({"type": "Feature", "properties": {k: (v.item() if hasattr(v, "item") else v)
                  for k, v in c.items()},
                  "geometry": {"type": "Polygon", "coordinates": [[[x0, y0], [x0+C, y0], [x0+C, y0+C], [x0, y0+C], [x0, y0]]]}})
(OUT / "celdas_calientes.geojson").write_text(json.dumps(
    {"type": "FeatureCollection", "crs": {"type": "name", "properties": {"name": "EPSG:9377"}},
     "features": feats}), encoding="utf-8")
g.to_csv(OUT / "celdas_todas.csv", index=False)
r[["rango", "cx", "cy", "fuente", "score", "s_oof", "cambio", "etiqueta", "gx", "gy"]] \
    .sort_values("s_oof", ascending=False).to_parquet(OUT / "edificios_oof.parquet")
print(f"\n-> {OUT}")
print(g[g.prioridad != "-"].head(25)[["gx", "gy", "n", "k_s", "k_c", "q_s", "q_c", "destr", "afect", "prioridad"]].to_string(index=False))
