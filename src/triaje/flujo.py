"""
Motor de la caja de herramientas TriajeIA: una ortofoto, un perfil y unas pocas
areas marcadas por el analista -> mapa de la clase objetivo y su area con intervalo.

Pasos (cada uno lo llama una herramienta de TriajeIA.pyt):

  preparar   lee la imagen a la resolucion de trabajo del perfil, arma la
             cuadricula (o usa unidades propias, p. ej. huellas), calcula
             embeddings DINOv3 y el puntaje del modelo base ("donde mirar")
  revisar    chequea las muestras: cuantas, que tan repartidas y si cubren
             los tipos de cobertura que hay en la imagen
  mapear     entrena la sonda con las muestras (+ biblioteca del perfil), mide
             la calidad dejando fuera cada area marcada, mapea y saca una
             muestra estratificada para revisar
  calibrar   con esa muestra revisada: area con intervalo al 95 % y umbral
             recomendado

Resolucion (ver perfiles.json):
  cuadro    lado del recorte en metros, 2-3 veces el objeto
  trabajo   resolucion a la que se lee siempre la imagen (la del modelo base)
  maxima    la mas gruesa admisible: lo mas delgado del objeto >= 2-3 px
Imagen mas fina que 'trabajo' -> se promedia; entre 'trabajo' y 'maxima' ->
se usa nativa; mas gruesa que 'maxima' -> se detiene.

Todo se guarda en una carpeta de trabajo: trabajo.gpkg (capas), emb.npy y
estado.json. La herramienta de Pro convierte a geodatabase lo que se edita.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Callable

# el Python de Pro trae proj.db pero pyproj no lo encuentra solo
os.environ.setdefault("PROJ_DATA", str(Path(sys.prefix) / "Library" / "share" / "proj"))

import geopandas as gpd                                           # noqa: E402
import numpy as np                                                # noqa: E402
import pandas as pd                                               # noqa: E402
import rasterio                                                   # noqa: E402
from rasterio.enums import Resampling                             # noqa: E402
from rasterio.windows import Window                               # noqa: E402
from shapely.geometry import box                                  # noqa: E402

RAIZ = Path(__file__).resolve().parents[2]
PERFILES = RAIZ / "herramienta" / "perfiles.json"
BIBLIOTECA = RAIZ / "herramienta" / "biblioteca"
EDGES = (0.0, 0.1, 0.5, 0.8, 0.9, 1.0001)          # estratos de puntaje para revisar y calibrar
POR_ESTRATO = 10
Log = Callable[[str], None]


def perfiles() -> dict:
    return json.loads(PERFILES.read_text(encoding="utf-8"))


def perfil_generico(objeto_m: float) -> dict:
    cuadro = round(3 * objeto_m / 1.6) * 1.6 or 1.6
    return {"nombre": "Genérico", "cuadro": cuadro, "trabajo": round(cuadro / 128, 3),
            "maxima": round(objeto_m / 3, 3), "clases": ["Objetivo", "Otro"], "objetivo": "Objetivo",
            "umbral": 0.5, "biblioteca": None}


# ---------------------------------------------------------------- resolucion

def resolver_resolucion(gsd_nativa: float, p: dict) -> tuple[float, str]:
    """Devuelve (gsd de lectura, mensaje). Lanza ValueError si la imagen es demasiado gruesa."""
    if gsd_nativa > p["maxima"] * 1.05:
        raise ValueError(
            f"La imagen tiene {gsd_nativa * 100:.0f} cm por pixel y el perfil «{p['nombre']}» admite hasta "
            f"{p['maxima'] * 100:.0f} cm: a esta resolucion el objeto no se distingue. Use una imagen mas fina.")
    if gsd_nativa < p["trabajo"]:
        return p["trabajo"], (f"Imagen de {gsd_nativa * 100:.1f} cm: se promedia a {p['trabajo'] * 100:.0f} cm, "
                              "la resolucion del modelo base.")
    return gsd_nativa, (f"Imagen de {gsd_nativa * 100:.1f} cm: se usa nativa "
                        f"(entre {p['trabajo'] * 100:.0f} y {p['maxima'] * 100:.0f} cm).")


def _utm(crs, bounds) -> str:
    lon = (bounds.left + bounds.right) / 2
    lat = (bounds.bottom + bounds.top) / 2
    z = int((lon + 180) // 6) + 1
    return f"EPSG:{(32600 if lat >= 0 else 32700) + z}"


def imagen_proyectada(raster: str, carpeta: Path, gsd: float | None, log: Log) -> str:
    """Si la imagen esta en grados, la reproyecta a UTM con arcpy (rasterio.warp no carga en Pro)."""
    with rasterio.open(raster) as r:
        if r.crs and r.crs.is_projected:
            return raster
        destino = carpeta / "imagen_utm.tif"
        if destino.exists():
            return str(destino)
        epsg = int(_utm(r.crs, r.bounds).split(":")[1])
    import arcpy
    log(f"La imagen esta en grados: se reproyecta a EPSG:{epsg}.")
    celda = f"{gsd} {gsd}" if gsd else None
    arcpy.management.ProjectRaster(raster, str(destino), arcpy.SpatialReference(epsg), "BILINEAR", celda)
    return str(destino)


# ---------------------------------------------------------------- preparar

def _celdas(bounds, paso: float, aoi: gpd.GeoDataFrame | None, crs) -> gpd.GeoDataFrame:
    x0, y0, x1, y1 = bounds
    xs = np.arange(x0, x1 - paso, paso)
    ys = np.arange(y0, y1 - paso, paso)
    g = gpd.GeoDataFrame(geometry=[box(x, y, x + paso, y + paso) for y in ys for x in xs], crs=crs)
    if aoi is not None:
        a = aoi.to_crs(crs).union_all()
        g = g[g.centroid.within(a)].reset_index(drop=True)
    return g


def _recortes_por_franjas(img: str, centros: np.ndarray, lado: float, gsd: float, modelo, log: Log,
                          franja: int = 4000):
    """Lee la imagen por franjas horizontales y devuelve (embeddings, fraccion valida, nitidez)."""
    import torch
    from .embed import por_lotes
    n = len(centros)
    X = np.zeros((n, 1024), np.float32)
    val = np.zeros(n)
    nit = np.zeros(n)
    px = max(int(round(lado / gsd)), 8)
    orden = np.argsort(-centros[:, 1])                                    # de norte a sur
    with rasterio.open(img) as r:
        inv = ~r.transform
        esc = gsd / abs(r.res[0])                                         # pixeles fuente por pixel de lectura
        bandas = [1, 2, 3]
        for k in range(0, n, franja):
            idx = orden[k:k + franja]
            c = centros[idx]
            ytop, ybot = c[:, 1].max() + lado / 2, c[:, 1].min() - lado / 2
            xl, xr = c[:, 0].min() - lado / 2, c[:, 0].max() + lado / 2
            col0, fil0 = inv * (xl, ytop)
            col1, fil1 = inv * (xr, ybot)
            w = Window(int(col0), int(fil0), int(math.ceil(col1 - col0)), int(math.ceil(fil1 - fil0)))
            H, W = max(int(w.height / esc), 1), max(int(w.width / esc), 1)
            a = r.read(bandas, window=w, out_shape=(3, H, W), resampling=Resampling.average, boundless=True)
            m = r.read_masks(1, window=w, out_shape=(H, W), resampling=Resampling.nearest, boundless=True)
            ch = np.zeros((len(idx), 256, 256, 3), np.uint8)
            for i, (x, y) in enumerate(c):
                cc = int((x - lado / 2 - xl) / gsd)
                ff = int((ytop - (y + lado / 2)) / gsd)
                sub = a[:, ff:ff + px, cc:cc + px]
                mm = m[ff:ff + px, cc:cc + px]
                if sub.shape[1] < px * 0.9 or sub.shape[2] < px * 0.9:
                    continue
                val[idx[i]] = (mm > 0).mean()
                if val[idx[i]] < 0.8:
                    continue
                gris = sub.mean(axis=0)
                nit[idx[i]] = float(np.abs(np.diff(gris, axis=0)).mean() + np.abs(np.diff(gris, axis=1)).mean())
                t = torch.from_numpy(sub.astype(np.float32))[None]
                ch[i] = torch.nn.functional.interpolate(t, size=(256, 256), mode="bilinear", align_corners=False
                                                        )[0].permute(1, 2, 0).clamp(0, 255).byte().numpy()
            ok = val[idx] >= 0.8
            if ok.any():
                X[idx[ok]] = por_lotes(modelo, ch[ok])
            log(f"   {min(k + franja, n):,}/{n:,} cuadros")
    return X, val, nit


def cargar_modelo(log: Log):
    import torch
    from .config import RAW
    from .embed import cargar
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        log("AVISO: no hay GPU; los embeddings tardaran 10 a 50 veces mas.")
    pth = next((RAW / "dinov3").rglob("*sat493m*.pth"))
    hub = next(p for p in (RAW / "dinov3").rglob("dino-hub") if p.is_dir())
    return cargar(pth, hub, device=dev)


def _sonda():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=4000, class_weight="balanced", C=0.1))


def _biblioteca(p: dict):
    if not p.get("biblioteca"):
        return None
    f = BIBLIOTECA / p["biblioteca"]
    if not f.exists():
        return None
    z = np.load(f, allow_pickle=True)
    return z["X"], z["y"].astype(str)


def preparar(raster: str, carpeta: str, perfil: dict, aoi: str | None = None, unidades: str | None = None,
             paso_medio: bool = False, log: Log = print) -> dict:
    C = Path(carpeta)
    C.mkdir(parents=True, exist_ok=True)
    with rasterio.open(raster) as r:
        nativa = abs(r.res[0]) if r.crs and r.crs.is_projected else None
    if nativa is None:                     # en grados: se reproyecta directo a la resolucion de trabajo
        img = imagen_proyectada(raster, C, perfil["trabajo"], log)
        with rasterio.open(img) as r:
            nativa = abs(r.res[0])
    else:
        img = raster
    gsd, msg = resolver_resolucion(nativa, perfil)
    log(msg)
    with rasterio.open(img) as r:
        crs, b = r.crs, r.bounds
    lado = perfil["cuadro"]
    if unidades:
        u = gpd.read_file(unidades).to_crs(crs)
        g = gpd.GeoDataFrame({"unidad": np.arange(len(u))}, geometry=u.geometry.values, crs=crs)
        if aoi:
            g = g[g.centroid.within(gpd.read_file(aoi).to_crs(crs).union_all())].reset_index(drop=True)
        log(f"{len(g):,} unidades propias; recorte de {lado} m centrado en cada una.")
    else:
        paso = lado / 2 if paso_medio else lado
        g = _celdas((b.left, b.bottom, b.right, b.top), paso,
                    gpd.read_file(aoi) if aoi else None, crs)
        log(f"{len(g):,} celdas de {paso} m (recorte de {lado} m).")
    centros = np.c_[g.centroid.x, g.centroid.y]
    modelo = cargar_modelo(log)
    X, val, nit = _recortes_por_franjas(img, centros, lado, gsd, modelo, log)
    g["valido"] = val
    g["nitidez"] = nit
    q = np.nanpercentile(nit[val >= 0.8], 2) if (val >= 0.8).any() else 0
    g["calidad"] = np.where(val < 0.8, "sin dato", np.where(nit < q, "borrosa", "ok"))
    lib = _biblioteca(perfil)
    if lib is not None:
        s = _sonda().fit(*lib)
        k = list(s.classes_).index(perfil["objetivo"])
        g["p_base"] = np.where(val >= 0.8, s.predict_proba(X)[:, k], np.nan)
        log(f"Puntaje del modelo base ({perfil['biblioteca']}): {(g.p_base >= 0.5).sum():,} celdas para mirar primero.")
    else:
        g["p_base"] = np.nan
    np.save(C / "emb.npy", X)
    g.to_file(C / "trabajo.gpkg", layer="celdas", driver="GPKG")
    est = {"raster": raster, "imagen": img, "gsd_nativa": nativa, "gsd": gsd, "perfil": perfil,
           "crs": crs.to_wkt(), "n": len(g), "unidades": bool(unidades),
           "area_celda_ha": (g.geometry.area.median() / 1e4)}
    (C / "estado.json").write_text(json.dumps(est, indent=1, ensure_ascii=False), encoding="utf-8")
    ok = (g.calidad == "ok").sum()
    log(f"Listo: {ok:,} celdas utiles, {(g.calidad == 'sin dato').sum():,} sin dato, "
        f"{(g.calidad == 'borrosa').sum():,} borrosas.")
    return est


# ---------------------------------------------------------------- muestras

def _estado(carpeta) -> tuple[dict, gpd.GeoDataFrame, np.ndarray]:
    C = Path(carpeta)
    est = json.loads((C / "estado.json").read_text(encoding="utf-8"))
    g = gpd.read_file(C / "trabajo.gpkg", layer="celdas")
    return est, g, np.load(C / "emb.npy")


def _leer(capa) -> gpd.GeoDataFrame:
    return capa if isinstance(capa, gpd.GeoDataFrame) else gpd.read_file(capa)


def etiquetar(g: gpd.GeoDataFrame, muestras: gpd.GeoDataFrame, campo: str = "clase") -> tuple[pd.Series, pd.Series]:
    """Clase y poligono de origen de cada celda cuyo centro cae en una muestra."""
    m = muestras.to_crs(g.crs).reset_index(drop=True)
    m = m[m[campo].notna() & (m[campo].astype(str).str.strip() != "")]
    j = gpd.sjoin(g[["geometry"]].set_geometry(g.centroid), m[[campo, "geometry"]].assign(pol=m.index),
                  predicate="within")
    j = j[~j.index.duplicated()]
    return j[campo].astype(str).reindex(g.index), j["pol"].reindex(g.index)


def revisar(carpeta: str, muestras, campo: str = "clase", log: Log = print) -> dict:
    est, g, X = _estado(carpeta)
    p = est["perfil"]
    y, pol = etiquetar(g, _leer(muestras), campo)
    util = (g.calidad == "ok").values
    rep = {"clases": {}, "avisos": []}
    W = (g.total_bounds[2] - g.total_bounds[0])
    bloque = max(W / 8, 4 * p["cuadro"])                         # ~8 bloques de ancho
    bx = (g.centroid.x // bloque).astype(int).astype(str) + "_" + (g.centroid.y // bloque).astype(int).astype(str)
    for c in sorted(y.dropna().unique()):
        k = (y == c).values & util
        n_pol = pol[k].nunique()
        lug = bx[k].nunique()
        rep["clases"][c] = {"areas": int(n_pol), "celdas": int(k.sum()), "lugares": int(lug)}
        log(f"  {c}: {n_pol} areas, {k.sum()} celdas, en {lug} lugares distintos")
        if n_pol < 10:
            rep["avisos"].append(f"«{c}» tiene {n_pol} areas; el minimo recomendado es 10 (15-20 mejor).")
        if lug < min(8, n_pol):
            rep["avisos"].append(f"«{c}» esta concentrada en {lug} lugares: reparta las areas por la imagen.")
    faltan = [c for c in p["clases"] if c not in rep["clases"]]
    if faltan:
        rep["avisos"].append(f"No hay muestras de: {', '.join(faltan)}.")
    # variedad: tipos de cobertura (grupos de embeddings) que ninguna muestra toca
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.decomposition import PCA
    Xu = X[util]
    sel = np.random.default_rng(0).choice(len(Xu), min(len(Xu), 20000), replace=False)
    pca = PCA(32, random_state=0).fit(Xu[sel])
    km = MiniBatchKMeans(12, random_state=0, n_init=3).fit(pca.transform(Xu[sel]))
    grupo = np.full(len(g), -1)
    grupo[util] = km.predict(pca.transform(Xu))
    g["grupo"] = grupo
    tot = pd.Series(grupo[util]).value_counts(normalize=True)
    con = set(grupo[y.notna().values & util])
    sin = [k for k, f in tot.items() if f >= 0.04 and k not in con]
    g["sin_muestra"] = np.isin(grupo, sin)
    if sin:
        rep["avisos"].append(f"{len(sin)} tipos de cobertura ({tot[sin].sum():.0%} de la imagen) no tienen ninguna "
                             "muestra: vea la capa «Sin muestra» y marque algunas areas ahi, de la clase que sean.")
    g[["grupo", "sin_muestra", "geometry"]].to_file(Path(carpeta) / "trabajo.gpkg", layer="sin_muestra", driver="GPKG")
    for a in rep["avisos"]:
        log("AVISO: " + a)
    if not rep["avisos"]:
        log("Las muestras alcanzan: puede mapear.")
    return rep


# ---------------------------------------------------------------- mapear

def mapear(carpeta: str, muestras, campo: str = "clase", usar_base: bool = True,
           resumen_por=None, log: Log = print) -> dict:
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    est, g, X = _estado(carpeta)
    p = est["perfil"]
    obj = p["objetivo"]
    y, pol = etiquetar(g, _leer(muestras), campo)
    util = (g.calidad == "ok").values
    tr = y.notna().values & util
    if obj not in set(y[tr]):
        raise ValueError(f"No hay muestras de la clase objetivo «{obj}».")
    Xt, yt, grp = X[tr], y[tr].values, pol[tr].values
    lib = _biblioteca(p) if usar_base else None
    # calidad: cada area marcada se predice con un modelo que no la vio
    n_g = len(np.unique(grp))
    oof = np.zeros(len(yt))
    for a, b in GroupKFold(min(n_g, 10)).split(Xt, yt, grp):
        Xa, ya = Xt[a], yt[a]
        if lib is not None:
            Xa, ya = np.vstack([Xa, lib[0]]), np.r_[ya, lib[1]]
        s = _sonda().fit(Xa, ya)
        oof[b] = s.predict_proba(Xt[b])[:, list(s.classes_).index(obj)]
    auc = roc_auc_score(yt == obj, oof) if len(set(yt)) > 1 else float("nan")
    log(f"Calidad dejando fuera cada area marcada: AUC {auc:.3f} "
        f"({'buena' if auc >= 0.85 else 'aceptable' if auc >= 0.75 else 'baja: agregue o revise muestras'}).")
    if lib is not None:
        Xt, yt = np.vstack([Xt, lib[0]]), np.r_[yt, lib[1]]
    s = _sonda().fit(Xt, yt)
    P = s.predict_proba(X)
    for i, c in enumerate(s.classes_):
        g[f"p_{c}"] = np.where(util, P[:, i], np.nan)
    g["clase"] = np.where(util, s.classes_[P.argmax(1)], None)
    po = g[f"p_{obj}"].values
    g["objetivo"] = np.where(util, (po >= p["umbral"]).astype(int), 0)
    ha = est["area_celda_ha"]
    sup = g.objetivo.sum() * ha
    log(f"«{obj}» con umbral {p['umbral']}: {g.objetivo.sum():,} celdas = {sup:.1f} ha "
        f"de {util.sum() * ha:.0f} ha utiles. Ese valor depende del umbral: use Calibrar para el area con intervalo.")
    # muestra estratificada por puntaje, para revisar
    rng = np.random.default_rng(7)
    est_h = np.digitize(np.nan_to_num(po, nan=-1), EDGES) - 1
    g["estrato"] = np.where(util, est_h, -1)
    rev = []
    for h in range(len(EDGES) - 1):
        idx = np.where(g.estrato.values == h)[0]
        rev += list(rng.choice(idx, min(POR_ESTRATO, len(idx)), replace=False))
    R = g.loc[rev, ["estrato", f"p_{obj}", "geometry"]].rename(columns={f"p_{obj}": "puntaje"}).copy()
    R["verif"] = ""
    R = R.sample(frac=1, random_state=1)                       # sin orden por puntaje: no sesga al revisor
    G = Path(carpeta) / "trabajo.gpkg"
    g.to_file(G, layer="mapa", driver="GPKG")
    R.to_file(G, layer="revision", driver="GPKG")
    res = {"auc": auc, "ha_umbral": sup, "umbral": p["umbral"], "areas": int(n_g),
           "clases": list(map(str, s.classes_))}
    if resumen_por:
        U = _leer(resumen_por).to_crs(g.crs)
        j = gpd.sjoin(g[g.objetivo == 1][["geometry"]].set_geometry(g[g.objetivo == 1].centroid), U, predicate="within")
        U["ha_obj"] = j.groupby("index_right").size().reindex(U.index).fillna(0) * ha
        U.to_file(G, layer="resumen", driver="GPKG")
        res["resumen"] = True
    est["mapa"] = res
    (Path(carpeta) / "estado.json").write_text(json.dumps(est, indent=1, ensure_ascii=False, default=float),
                                               encoding="utf-8")
    log(f"Revise las {len(R)} celdas de la capa «Revisión» (Sí / No / Dudoso) y corra Calibrar.")
    return res


# ---------------------------------------------------------------- calibrar

def calibrar(carpeta: str, revision, precision_min: float = 0.7, log: Log = print) -> dict:
    """
    Estimador estratificado (Olofsson et al. 2014): el area se estima con la
    proporcion de "Si" en cada estrato de puntaje, no contando celdas sobre un
    umbral. El umbral recomendado es el mas bajo cuya precision >= precision_min.
    """
    est, _, _ = _estado(carpeta)
    G = Path(carpeta) / "trabajo.gpkg"
    g = gpd.read_file(G, layer="mapa")
    R = _leer(revision)
    v = R.verif.astype(str).str.strip().str.lower().str.replace("í", "i")
    R = R[v.isin(["si", "no"])].assign(s=(v[v.isin(["si", "no"])] == "si").astype(int))
    ha = est["area_celda_ha"]
    N = g[g.estrato >= 0].estrato.value_counts().sort_index()
    filas = []
    for h, Nh in N.items():
        r = R[R.estrato == h]
        n = len(r)
        ph = r.s.mean() if n else np.nan
        filas.append({"estrato": int(h), "desde": EDGES[h], "hasta": min(EDGES[h + 1], 1.0), "celdas": int(Nh),
                      "revisadas": n, "si": int(r.s.sum()), "prop_si": ph})
    T = pd.DataFrame(filas)
    if T.revisadas.min() < 2:
        log("AVISO: hay estratos con menos de 2 celdas revisadas; el intervalo no es confiable.")
    p = T.prop_si.fillna(0).values
    Nh = T.celdas.values
    n = T.revisadas.clip(lower=2).values
    area = (Nh * p).sum() * ha
    se = math.sqrt((Nh ** 2 * p * (1 - p) / (n - 1)).sum()) * ha
    total_si = (Nh * p).sum()
    rec = None
    for h in range(len(T)):
        arriba = T.iloc[h:]
        prec = (arriba.celdas * arriba.prop_si.fillna(0)).sum() / max(arriba.celdas.sum(), 1)
        cob = (arriba.celdas * arriba.prop_si.fillna(0)).sum() / max(total_si, 1e-9)
        T.loc[T.index[h], "precision_desde_aqui"] = prec
        T.loc[T.index[h], "cobertura_desde_aqui"] = cob
        if rec is None and prec >= precision_min:
            rec = T.iloc[h].desde
    rec = rec if rec is not None else EDGES[-2]
    obj = est["perfil"]["objetivo"]
    g["objetivo"] = (g[f"p_{obj}"].fillna(-1) >= rec).astype(int)
    g.to_file(G, layer="mapa", driver="GPKG")
    log(f"Area estimada de «{obj}»: {area:.1f} ha ± {1.96 * se:.1f} ha (95 %), con {int(T.revisadas.sum())} "
        f"celdas revisadas.")
    log(f"Umbral recomendado: {rec:.2f} (precision >= {precision_min:.0%}); el mapa queda con "
        f"{g.objetivo.sum() * ha:.1f} ha marcadas.")
    for _, t in T.iterrows():
        log(f"   puntaje {t.desde:.1f}-{t.hasta:.1f}: {t.si}/{t.revisadas} con «{obj}» · {t.celdas:,} celdas")
    res = {"area_ha": area, "ic95_ha": 1.96 * se, "umbral": float(rec), "tabla": T.to_dict("records")}
    est["calibracion"] = res
    (Path(carpeta) / "estado.json").write_text(json.dumps(est, indent=1, ensure_ascii=False, default=float),
                                               encoding="utf-8")
    return res
