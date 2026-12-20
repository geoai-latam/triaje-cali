"""
Paso 6 -- Carga todo el proceso en un proyecto de ArcGIS Pro, para verlo.

Escribe las capas en la gdb del proyecto y arma un mapa "Triaje Cali" con un
grupo por paso de la metodologia:

  1 Insumos         orto pre 2022 y post 2026 (ImageServer IGAC), solape real
  2 Priorizacion    huellas con el score post-only fuera de pliegue (CV espacial)
  3 Zonificacion    grilla de 250 m, celdas calientes (binomial + BH FDR 5 %)
  4 Lectura LLM     recuadros de 50 m leidos por analyze_image, con la imagen
                    antes|despues adjunta en los de prioridad alta y media
  5 Verificacion    los de prioridad alta, con campo 'verif' para la persona
  Referencia        huellas con etiqueta (destruido / afectado)

No toca SELLADO: las etiquetas salen de ranking.parquet, que ya las tiene.
El proyecto tiene que estar CERRADO en Pro (el .aprx se reescribe).

uso: python scripts/14_proyecto_pro.py [ruta.aprx] [buenaventura] [--solo-mapa]
     (sin ruta: variable TRIAJE_APRX, o Documentos/ArcGIS/Projects/TerremotoDRP)
     (con "buenaventura" escribe las capas bv_* y el mapa "Triaje Buenaventura")
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from triaje.config import DATA, OUTPUTS, P               # noqa: E402

import arcpy                                              # noqa: E402

# solo argumentos .aprx: desde un notebook, sys.argv trae los del kernel (-f ...)
_ARGS = [a for a in sys.argv[1:] if a.lower().endswith(".aprx")]
APRX = Path(_ARGS[0]) if _ARGS else Path(os.environ.get("TRIAJE_APRX") or
    Path.home() / "Documents" / "ArcGIS" / "Projects" / "TerremotoDRP" / "TerremotoDRP.aprx")
GDB = APRX.with_suffix(".gdb")
SR = arcpy.SpatialReference(9377)
REC = DATA / "cuadricula" / "v60" / "recuadros"
arcpy.env.overwriteOutput = True

# Revision a ojo de Claude (2026-10-13). NO es la verificacion humana: es control
# de calidad sobre una muestra; la persona llena 'verif'.
REV = {
    **{t: "dano real" for t in ("18423_7740_04", "18429_7752_04", "18423_7748_41", "18423_7741_13",
                                "18423_7747_04", "18422_7741_33", "18423_7747_14")},
    **{t: "falsa alarma: lote demolido / obra" for t in ("18429_7757_13", "18427_7750_13")},
    "18425_7759_14": "falsa alarma: estructura ya abierta en 2022",
    "18415_7761_02": "falsa alarma: techos cambiados",
    "18429_7753_43": "falsa alarma: techos cambiados",
    "18429_7752_34": "dudoso: escombro pequeno en via",
}
DESALOJO = "posible desalojo o demolicion de asentamiento (no patron sismico); revisar como un caso"


def t(msg: str, t0=[time.time()]) -> None:
    print(f"[{time.time() - t0[0]:6.0f} s] {msg}", flush=True)


def fc_nueva(nombre: str, geom: str, campos: list[tuple[str, str, int | None]]) -> str:
    fc = str(GDB / nombre)
    if arcpy.Exists(fc):
        arcpy.management.Delete(fc)
    arcpy.management.CreateFeatureclass(str(GDB), nombre, geom, spatial_reference=SR)
    for n, tipo, largo in campos:
        arcpy.management.AddField(fc, n, tipo, field_length=largo)
    return fc


def rect(x0, y0, x1, y1) -> str:
    return f"POLYGON (({x0} {y0}, {x0} {y1}, {x1} {y1}, {x1} {y0}, {x0} {y0}))"


def nulo(v):
    return None if (v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA) else v


# --------------------------------------------------------------------------- capas
def capas() -> None:
    if not arcpy.Exists(str(GDB)):
        arcpy.management.CreateFileGDB(str(GDB.parent), GDB.name)

    # 1 solape real
    fc = fc_nueva("p1_solape_real", "POLYGON", [("km2", "DOUBLE", None)])
    with arcpy.da.InsertCursor(fc, ["SHAPE@WKT", "km2"]) as cur:
        cur.insertRow([(DATA / "raw" / "solape_real.wkt").read_text().strip(), P["aoi"]["solape_real_km2"]])
    t("p1_solape_real")

    # 2 huellas con score
    r = pd.read_parquet(OUTPUTS / "ranking.parquet")
    o = pd.read_parquet(OUTPUTS / "zonas" / "edificios_oof.parquet")[["s_oof", "cambio", "gx", "gy"]]
    u = pd.read_parquet(DATA / "raw" / "huellas_union.parquet", columns=["wkt"])
    h = r.join(o).join(u)
    pct = h.s_oof.rank(ascending=False, pct=True)
    h["clase"] = np.select([pct <= .001, pct <= .01, pct <= .05], ["top 0,1 %", "top 1 %", "top 5 %"], "resto")
    cel = pd.read_csv(OUTPUTS / "zonas" / "celdas_todas.csv")
    hot = set(zip(cel.gx[cel.q_s < .05], cel.gy[cel.q_s < .05]))
    h["en_celda_cal"] = [int((a, b) in hot) for a, b in zip(h.gx, h.gy)]
    fc = fc_nueva("p2_huellas_score", "POLYGON", [
        ("idx", "LONG", None), ("rango", "LONG", None), ("fuente", "TEXT", 12),
        ("score", "DOUBLE", None), ("s_oof", "DOUBLE", None), ("clase", "TEXT", 12),
        ("cambio", "DOUBLE", None), ("area_m2", "DOUBLE", None), ("en_celda_cal", "SHORT", None),
        ("etiqueta", "TEXT", 16), ("obs", "TEXT", 200)])
    cols = ["SHAPE@WKT", "idx", "rango", "fuente", "score", "s_oof", "clase", "cambio", "area_m2",
            "en_celda_cal", "etiqueta", "obs"]
    with arcpy.da.InsertCursor(fc, cols) as cur:
        for i, x in zip(h.index, h.itertuples()):
            cur.insertRow([x.wkt, int(i), int(x.rango), x.fuente, float(x.score), float(x.s_oof), x.clase,
                           float(x.cambio), float(x.area_m2), x.en_celda_cal,
                           nulo(x.etiqueta), (nulo(x.obs) or None) and str(x.obs)[:200]])
    t(f"p2_huellas_score: {len(h):,}")

    # referencia: etiquetados como puntos
    e = h[h.etiqueta.notna()]
    fc = fc_nueva("ref_etiquetados", "POINT", [("idx", "LONG", None), ("etiqueta", "TEXT", 16),
                                               ("obs", "TEXT", 200), ("rango", "LONG", None),
                                               ("s_oof", "DOUBLE", None), ("en_celda_cal", "SHORT", None)])
    with arcpy.da.InsertCursor(fc, ["SHAPE@XY", "idx", "etiqueta", "obs", "rango", "s_oof", "en_celda_cal"]) as cur:
        for i, x in zip(e.index, e.itertuples()):
            cur.insertRow([(x.cx, x.cy), int(i), x.etiqueta, nulo(x.obs) and str(x.obs)[:200],
                           int(x.rango), float(x.s_oof), x.en_celda_cal])
    t(f"ref_etiquetados: {len(e)}")

    # 3 celdas 250 m
    cel["estado"] = np.select([(cel.q_s < .05) & (cel.q_c < .05), cel.q_s < .05, cel.q_c < .05],
                              ["caliente por ambos", "caliente por score", "caliente por coseno"], "normal")
    fc = fc_nueva("p3_celdas_250m", "POLYGON", [
        ("celda", "TEXT", 12), ("n_edif", "LONG", None), ("k_score", "LONG", None), ("k_coseno", "LONG", None),
        ("q_score", "DOUBLE", None), ("q_coseno", "DOUBLE", None), ("destr", "SHORT", None),
        ("afect", "SHORT", None), ("estado", "TEXT", 24)])
    with arcpy.da.InsertCursor(fc, ["SHAPE@WKT", "celda", "n_edif", "k_score", "k_coseno", "q_score",
                                    "q_coseno", "destr", "afect", "estado"]) as cur:
        for x in cel.itertuples():
            x0, y0 = x.gx * 250, x.gy * 250
            cur.insertRow([rect(x0, y0, x0 + 250, y0 + 250), f"{x.gx}_{x.gy}", x.n, x.k_s, x.k_c,
                           float(x.q_s), float(x.q_c), x.destr, x.afect, x.estado])
    t(f"p3_celdas_250m: {len(cel):,}")

    # 4 recuadros LLM (nucleo de 50 m) con la imagen adjunta en prioridad 1 y 2
    q = pd.read_csv(OUTPUTS / "cuadricula" / "recuadros.csv")
    q["rev_claude"] = [REV.get(x, DESALOJO if x.startswith("18454_7738_") and p == "1_alta" else None)
                       for x, p in zip(q.tid, q.prioridad)]
    fc = fc_nueva("p4_recuadros_llm", "POLYGON", [
        ("tid", "TEXT", 16), ("celda", "TEXT", 12), ("cat", "TEXT", 20), ("conf", "TEXT", 8),
        ("prioridad", "TEXT", 8), ("location", "TEXT", 120), ("evidence", "TEXT", 400),
        ("destr", "SHORT", None), ("afect", "SHORT", None), ("n_edif", "SHORT", None),
        ("imagen", "TEXT", 260), ("rev_claude", "TEXT", 120), ("verif", "TEXT", 40), ("verif_nota", "TEXT", 255)])
    with arcpy.da.InsertCursor(fc, ["SHAPE@WKT", "tid", "celda", "cat", "conf", "prioridad", "location",
                                    "evidence", "destr", "afect", "n_edif", "imagen", "rev_claude"]) as cur:
        for x in q.itertuples():
            cur.insertRow([rect(x.cx - 25, x.cy - 25, x.cx + 25, x.cy + 25), x.tid, f"{x.gx}_{x.gy}",
                           nulo(x.cat), nulo(x.conf), x.prioridad, nulo(x.location) and str(x.location)[:120],
                           nulo(x.evidence) and str(x.evidence)[:400], int(x.destr), int(x.afect), int(x.n_edif),
                           str(REC / f"{x.tid}.jpg"), x.rev_claude])
    adj = q[q.prioridad.isin(["1_alta", "2_media"])]
    tabla = GDB.parent / "adjuntos_recuadros.csv"
    pd.DataFrame({"tid": adj.tid, "ruta": [str(REC / f"{x}.jpg") for x in adj.tid]}).to_csv(tabla, index=False)
    arcpy.management.EnableAttachments(fc)
    arcpy.management.AddAttachments(fc, "tid", str(tabla), "tid", "ruta")
    tabla.unlink()
    t(f"p4_recuadros_llm: {len(q):,} ({len(adj)} con imagen adjunta)")


# --------------------------------------------------------------------------- mapa
def color(sym_item, rgb, outline=None, ancho=None):
    s = sym_item.symbol
    s.color = {"RGB": list(rgb)}
    if outline is not None:
        s.outlineColor = {"RGB": list(outline)}
    if ancho is not None:
        s.outlineWidth = ancho


def unico(lyr, campo, paleta: dict, defecto=None):
    sym = lyr.symbology
    sym.updateRenderer("UniqueValueRenderer")
    sym.renderer.fields = [campo]
    for g in sym.renderer.groups:
        for it in g.items:
            v = it.values[0][0]
            if v in paleta:
                color(it, *paleta[v])
            elif defecto:
                color(it, *defecto)
    lyr.symbology = sym


def _kit(m):
    """Herramientas de armado de mapa, comunes a todas las ciudades."""
    def grupo(nombre):
        return m.createGroupLayer(nombre)

    def a_grupo(g, ruta, nombre, estilo=None):
        """El estilo se aplica antes de mover al grupo: la copia no acepta cambio de renderer."""
        lyr = m.addDataFromPath(ruta)
        lyr.name = nombre
        if estilo:
            estilo(lyr)
        m.addLayerToGroup(g, lyr)
        m.removeLayer(lyr)
        return [x for x in g.listLayers() if x.name == nombre][-1]

    def hueco(rgb, ancho):
        def f(lyr):
            s = lyr.symbology
            s.renderer.symbol.color = {"RGB": [0, 0, 0, 0]}
            s.renderer.symbol.outlineColor = {"RGB": rgb}
            s.renderer.symbol.outlineWidth = ancho
            lyr.symbology = s
        return f

    def unico_grande(campo, paleta):
        """Con 140 mil huellas arcpy no deja fijar el campo del renderer: se estiliza una
        muestra con una huella por clase, se guarda como .lyrx y se aplica desde ahi."""
        def f(lyr):
            fc = lyr.dataSource
            una = {}
            with arcpy.da.SearchCursor(fc, ["OID@", campo]) as cur:
                for oid, v in cur:
                    una.setdefault(v, oid)
                    if len(una) == len(paleta):
                        break
            tmp, plantilla = str(GDB / "tmp_muestra"), GDB.parent / "tmp_plantilla.lyrx"
            arcpy.analysis.Select(fc, tmp, f"OBJECTID IN ({','.join(map(str, una.values()))})")
            mu = m.addDataFromPath(tmp)
            unico(mu, campo, paleta)
            mu.saveACopy(str(plantilla))
            m.removeLayer(mu)
            arcpy.management.ApplySymbologyFromLayer(lyr, str(plantilla))
            arcpy.management.Delete(tmp)
            plantilla.unlink()
        return f

    return grupo, a_grupo, hueco, unico_grande


def _verif(hueco):
    def f(lyr):
        lyr.definitionQuery = "prioridad = '1_alta'"
        hueco([255, 0, 0, 100], 2.5)(lyr)
        lc = lyr.listLabelClasses()[0]
        lc.expressionEngine = "Arcade"
        lc.expression = "$feature.tid"
        lyr.showLabels = True
    return f


def _mapa_nuevo(aprx, nombre):
    for m in aprx.listMaps(nombre):
        aprx.deleteItem(m)
    m = aprx.createMap(nombre)
    m.spatialReference = SR
    m.addBasemap("Imagery Hybrid")
    return m


def mapa() -> None:
    aprx = arcpy.mp.ArcGISProject(str(APRX))
    m = _mapa_nuevo(aprx, "Triaje Cali")
    grupo, a_grupo, hueco, unico_grande = _kit(m)

    # se crean de abajo hacia arriba: cada grupo nuevo queda encima
    g1 = grupo("1 Insumos")
    pre = a_grupo(g1, P["ortos"]["pre"]["url"], "Orto PRE 2022 (Alcaldia/IGAC)")
    post = a_grupo(g1, P["ortos"]["post"]["url"], "Orto POST 2026 (IGAC, 11 ago)")
    pre.visible = False
    a_grupo(g1, str(GDB / "p1_solape_real"), "Solape real 226 km2", hueco([255, 255, 0, 100], 2))

    g2 = grupo("2 Priorizacion: sonda post-only (score OOF)")
    hu = a_grupo(g2, str(GDB / "p2_huellas_score"), "Huellas por score OOF", unico_grande("clase", {"top 0,1 %": ([215, 25, 28, 100], [120, 0, 0, 100]),
                        "top 1 %": ([253, 141, 60, 100], [140, 60, 0, 100]),
                        "top 5 %": ([254, 217, 118, 80], [150, 120, 0, 100]),
                        "resto": ([200, 200, 200, 15], [160, 160, 160, 40])}))
    hu.visible = False

    g3 = grupo("3 Zonificacion: grilla 250 m (FDR 5 %)")
    a_grupo(g3, str(GDB / "p3_celdas_250m"), "Celdas 250 m", lambda l: unico(l, "estado", {"caliente por score": ([255, 85, 0, 8], [255, 85, 0, 100], 1.5),
                         "caliente por coseno": ([0, 112, 255, 8], [0, 112, 255, 100], 1.5),
                         "caliente por ambos": ([170, 0, 255, 10], [170, 0, 255, 100], 1.5),
                         "normal": ([0, 0, 0, 0], [255, 255, 255, 15], 0.4)}))

    g4 = grupo("4 Lectura LLM: cuadricula 50 m")
    a_grupo(g4, str(GDB / "p4_recuadros_llm"), "Recuadros leidos por el LLM", lambda l: unico(l, "prioridad", {"1_alta": ([230, 0, 0, 0], [230, 0, 0, 100], 2),
                            "2_media": ([255, 170, 0, 0], [255, 170, 0, 100], 1.2),
                            "3_sin": ([0, 0, 0, 0], [255, 255, 255, 20], 0.4)}))

    g5 = grupo("5 Verificacion humana (prioridad alta)")
    a_grupo(g5, str(GDB / "p4_recuadros_llm"), "A verificar: prioridad alta", _verif(hueco))

    gr = grupo("Referencia: reportes conocidos")
    a_grupo(gr, str(GDB / "ref_etiquetados"), "Edificios reportados", lambda l: unico(l, "etiqueta", {"Destruido": ([0, 0, 0, 100], [255, 255, 255, 100]),
                           "Afectado": ([255, 255, 255, 100], [0, 0, 0, 100])}))

    _bookmarks(m, [
        ("Nucleo de celdas calientes", 4605000, 1934500, 4609000, 1940500),
        ("18423_7740_04 colapso con rescate", None, None, None, None),
        ("18429_7752_04 colapso esquinero", None, None, None, None),
        ("18454_7738 asentamiento arrasado", None, None, None, None),
    ], OUTPUTS / "cuadricula" / "recuadros.csv", "triaje_cali.bkmx")
    aprx.save()
    t(f"mapa 'Triaje Cali' guardado en {APRX}")


def _bookmarks(m, sitios, csv_recuadros, archivo) -> None:
    q = pd.read_csv(csv_recuadros).set_index("tid")
    bk = []
    for nombre, *ext in sitios:
        if ext[0] is None:
            tid = nombre.split()[0]
            if tid in q.index:
                c = q.loc[tid]
                ext = [c.cx - 60, c.cy - 60, c.cx + 60, c.cy + 60]
            else:
                gx, gy = map(int, tid.split("_"))
                ext = [gx * 250 - 50, gy * 250 - 50, gx * 250 + 300, gy * 250 + 300]
        bk.append({"type": "CIMBookmark", "name": nombre, "location": {
            "xmin": ext[0], "ymin": ext[1], "xmax": ext[2], "ymax": ext[3],
            "spatialReference": {"wkid": 9377}}})
    f = GDB.parent / archivo
    f.write_text(json.dumps({"bookmarks": bk}), encoding="utf-8")
    try:
        m.importBookmarks(str(f))
        t(f"marcadores: {len(bk)}")
    except Exception as ex:                      # el formato .bkmx no es contrato publico
        t(f"marcadores no importados ({ex}); quedan en {f}")


# --------------------------------------------------------------------------- Buenaventura
# Replica en una ciudad que no se uso para disenar el metodo (20_ciudad.py,
# 21_evaluar_ciudad.py, 13_cuadricula.py con CIUDAD=buenaventura). Capas bv_* y
# mapa propio; el de Cali no se toca.
REV_BV = {
    "18211_7952_12": "dano real: colapso de media manzana, sin registro",
    "18214_7948_24": "dano plausible: palafitos de 2023 ausentes, escombro sobre el lodo",
    "18231_7950_20": "dudoso: laminas de zinc sueltas",
    "18234_7949_30": "falsa alarma: basura junto a un camion",
}


def _ciudad():
    import importlib.util
    sp = importlib.util.spec_from_file_location("c", Path(__file__).resolve().parent / "20_ciudad.py")
    c = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(c)
    return c


def _bh(p):
    o = np.argsort(p); m = len(p); q = np.empty(m)
    q[o] = np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    return q


def capas_bv() -> None:
    from scipy.stats import binom
    C = _ciudad()
    out = OUTPUTS / "cuadricula" / "buenaventura"
    rec = DATA / "cuadricula" / "v60_buenaventura" / "recuadros"

    # 2 huellas: puntuacion del modelo de Cali (sin etiquetas locales) y de 5 colapsos locales
    h = pd.read_parquet(C.D / "score_5colapsos.parquet")
    pct = h.s_cali.rank(ascending=False, pct=True)
    h["clase"] = np.select([pct <= .01, pct <= .05], ["top 1 %", "top 5 %"], "resto")
    h["etiqueta"] = np.select([h.yd, h.ya], ["Destruido", "Afectado"], "")
    fc = fc_nueva("bv_huellas_score", "POLYGON", [
        ("idx", "LONG", None), ("s_cali", "DOUBLE", None), ("s_5col", "DOUBLE", None),
        ("clase", "TEXT", 12), ("area_m2", "DOUBLE", None), ("etiqueta", "TEXT", 16), ("celda", "TEXT", 12)])
    with arcpy.da.InsertCursor(fc, ["SHAPE@WKT", "idx", "s_cali", "s_5col", "clase", "area_m2", "etiqueta", "celda"]) as cur:
        for x in h.itertuples():
            cur.insertRow([x.wkt, int(x.index), float(x.s_cali), float(x.s), x.clase, float(x.area_m2),
                           x.etiqueta or None, f"{x.gx}_{x.gy}"])
    t(f"bv_huellas_score: {len(h):,}")

    # 3 celdas 250 m: las dos zonificaciones, el grupo leido y el resumen de la lectura
    g = pd.read_csv(C.D / "celdas_5colapsos.csv").rename(columns={"q": "q_5col"})
    top = h.s_cali >= h.s_cali.quantile(.99)
    kc = top.groupby([h.gx, h.gy]).sum().rename("k_cali").reset_index()
    g = g.merge(kc, on=["gx", "gy"], how="left")
    g["q_cali"] = _bh(binom.sf(g.k_cali - 1, g.n, .01))
    sel = pd.read_csv(out / "celdas.csv")
    g = g.merge(sel, on=["gx", "gy"], how="left")
    g["grupo"] = g.grupo.fillna("no leida")
    q = pd.read_csv(out / "recuadros_bv.csv")
    q["alta"] = (q.conf == "HIGH") & (q.dano_llm == True)                       # noqa: E712
    q["col"] = q.cat.isin(["COLLAPSE", "PARTIAL_COLLAPSE"])
    r = q[q.cat.notna()].groupby(["gx", "gy"]).agg(n_rec=("tid", "size"), n_alta=("alta", "sum"),
                                                   n_colapso=("col", "sum")).reset_index()
    g = g.merge(r, on=["gx", "gy"], how="left").fillna({"n_rec": 0, "n_alta": 0, "n_colapso": 0})
    fc = fc_nueva("bv_celdas_250m", "POLYGON", [
        ("celda", "TEXT", 12), ("n_edif", "LONG", None), ("q_cali", "DOUBLE", None), ("q_5col", "DOUBLE", None),
        ("grupo", "TEXT", 24), ("destr", "SHORT", None), ("afect", "SHORT", None),
        ("n_rec", "SHORT", None), ("n_alta", "SHORT", None), ("n_colapso", "SHORT", None)])
    with arcpy.da.InsertCursor(fc, ["SHAPE@WKT", "celda", "n_edif", "q_cali", "q_5col", "grupo", "destr", "afect",
                                    "n_rec", "n_alta", "n_colapso"]) as cur:
        for x in g.itertuples():
            x0, y0 = x.gx * 250, x.gy * 250
            cur.insertRow([rect(x0, y0, x0 + 250, y0 + 250), f"{x.gx}_{x.gy}", int(x.n), float(x.q_cali),
                           float(x.q_5col), x.grupo, int(x.d), int(x.a), int(x.n_rec), int(x.n_alta), int(x.n_colapso)])
    t(f"bv_celdas_250m: {len(g)} ({(g.grupo != 'no leida').sum()} leidas)")

    # 4 recuadros LLM, nucleo de 50 m, imagen antes|despues adjunta en alta y media
    q = q.merge(sel, on=["gx", "gy"], how="left")
    fc = fc_nueva("bv_recuadros_llm", "POLYGON", [
        ("tid", "TEXT", 16), ("celda", "TEXT", 12), ("grupo", "TEXT", 24), ("cat", "TEXT", 20), ("conf", "TEXT", 8),
        ("prioridad", "TEXT", 8), ("location", "TEXT", 120), ("evidence", "TEXT", 400),
        ("destr", "SHORT", None), ("afect", "SHORT", None), ("n_edif", "SHORT", None),
        ("imagen", "TEXT", 260), ("rev_claude", "TEXT", 120), ("verif", "TEXT", 40), ("verif_nota", "TEXT", 255)])
    with arcpy.da.InsertCursor(fc, ["SHAPE@WKT", "tid", "celda", "grupo", "cat", "conf", "prioridad", "location",
                                    "evidence", "destr", "afect", "n_edif", "imagen", "rev_claude"]) as cur:
        for x in q.itertuples():
            cur.insertRow([rect(x.cx - 25, x.cy - 25, x.cx + 25, x.cy + 25), x.tid, f"{x.gx}_{x.gy}", x.grupo,
                           nulo(x.cat), nulo(x.conf), x.prioridad, nulo(x.location) and str(x.location)[:120],
                           nulo(x.evidence) and str(x.evidence)[:400], int(x.destr), int(x.afect), int(x.n_edif),
                           str(rec / f"{x.tid}.jpg"), REV_BV.get(x.tid)])
    adj = q[q.prioridad.isin(["1_alta", "2_media"])]
    tabla = GDB.parent / "adjuntos_bv.csv"
    pd.DataFrame({"tid": adj.tid, "ruta": [str(rec / f"{x}.jpg") for x in adj.tid]}).to_csv(tabla, index=False)
    arcpy.management.EnableAttachments(fc)
    arcpy.management.AddAttachments(fc, "tid", str(tabla), "tid", "ruta")
    tabla.unlink()
    t(f"bv_recuadros_llm: {len(q)} ({len(adj)} con imagen adjunta)")

    # referencia: registro de afectacion del IGAC, tal cual (centroide de cada poligono)
    d = json.loads((C.D / "verdad.json").read_text(encoding="utf-8"))
    fc = fc_nueva("bv_ref_afectacion", "POINT", [("concepto", "TEXT", 16), ("obs", "TEXT", 200)])
    n = 0
    with arcpy.da.InsertCursor(fc, ["SHAPE@XY", "concepto", "obs"]) as cur:
        for f in d["features"]:
            rg = (f.get("geometry") or {}).get("rings")
            if rg:
                a = np.array(rg[0]); at = f["attributes"]
                cur.insertRow([(a[:, 0].mean(), a[:, 1].mean()), (at.get("Concepto") or "").strip(),
                               (at.get("obs") or "")[:200] or None])
                n += 1
    t(f"bv_ref_afectacion: {n}")


def mapa_bv() -> None:
    C = _ciudad()
    aprx = arcpy.mp.ArcGISProject(str(APRX))
    m = _mapa_nuevo(aprx, "Triaje Buenaventura")
    grupo, a_grupo, hueco, unico_grande = _kit(m)

    g1 = grupo("1 Insumos")
    pre = a_grupo(g1, C.PRE, "Orto PRE 2023 (IGAC, 3 nov)")
    a_grupo(g1, C.POST, "Orto POST 2026 (IGAC, 13 ago)")
    pre.visible = False

    g2 = grupo("2 Priorizacion: modelo de Cali, sin etiquetas locales")
    hu = a_grupo(g2, str(GDB / "bv_huellas_score"), "Huellas por score (modelo Cali)", unico_grande("clase", {
        "top 1 %": ([215, 25, 28, 100], [120, 0, 0, 100]),
        "top 5 %": ([254, 217, 118, 80], [150, 120, 0, 100]),
        "resto": ([200, 200, 200, 15], [160, 160, 160, 40])}))
    hu.visible = False

    g3 = grupo("3 Zonificacion: celdas leidas (250 m)")
    a_grupo(g3, str(GDB / "bv_celdas_250m"), "Celdas 250 m por grupo", lambda l: unico(l, "grupo", {
        "caliente_cali": ([170, 0, 255, 10], [170, 0, 255, 100], 1.8),
        "caliente_5colapsos": ([255, 85, 0, 10], [255, 85, 0, 100], 1.8),
        "azar": ([0, 112, 255, 8], [0, 112, 255, 100], 1.5),
        "no leida": ([0, 0, 0, 0], [255, 255, 255, 15], 0.4)}))

    g4 = grupo("4 Lectura LLM: recuadros 50 m")
    a_grupo(g4, str(GDB / "bv_recuadros_llm"), "Recuadros leidos por el LLM", lambda l: unico(l, "prioridad", {
        "1_alta": ([230, 0, 0, 0], [230, 0, 0, 100], 2),
        "2_media": ([255, 170, 0, 0], [255, 170, 0, 100], 1.2),
        "3_sin": ([0, 0, 0, 0], [255, 255, 255, 20], 0.4)}))

    g5 = grupo("5 Verificacion humana (prioridad alta)")
    a_grupo(g5, str(GDB / "bv_recuadros_llm"), "A verificar: prioridad alta", _verif(hueco))

    gr = grupo("Referencia: registro de afectacion IGAC")
    a_grupo(gr, str(GDB / "bv_ref_afectacion"), "Afectacion registrada", lambda l: unico(l, "concepto", {
        "Destruido": ([0, 0, 0, 100], [255, 255, 255, 100]),
        "Afectado": ([255, 255, 255, 100], [0, 0, 0, 100]),
        "Por Confirmar": ([150, 150, 150, 100], [0, 0, 0, 100])}))

    _bookmarks(m, [("Buenaventura: zona leida", 4548000, 1986500, 4560000, 1989800),
                   *[(f"{k} {v.split(':')[0]}", None, None, None, None) for k, v in REV_BV.items()]],
               OUTPUTS / "cuadricula" / "buenaventura" / "recuadros_bv.csv", "triaje_buenaventura.bkmx")
    aprx.save()
    t(f"mapa 'Triaje Buenaventura' guardado en {APRX}")


if __name__ == "__main__":
    if "buenaventura" in sys.argv:
        if "--solo-mapa" not in sys.argv:
            capas_bv()
        mapa_bv()
    else:
        if "--solo-mapa" not in sys.argv:
            capas()
        mapa()
