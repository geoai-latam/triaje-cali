"""
Paso 5 -- Lectura por cuadricula dentro de las celdas calientes.

En vez de preguntar "este edificio colapso?" sobre un centroide de huella, se
parte cada celda de 250 m en recuadros y se pregunta si hay colapso o
escombros EN CUALQUIER PARTE del recuadro, y donde. No depende de la huella:
el 34 % que encierra un solo techo y el desplazamiento direccion-techo dejan
de importar. Es el esquema de barrido por celdas de GEO-CAN y Copernicus.

Piloto (2026-10-13, 7 celdas, recuadros de 50 m sin solape): confianza HIGH
fue dano real en 3 de 4 revisados, incluidos colapsos sin reportar; MEDIUM
casi siempre falsa alarma. Dos fallas corregidas aqui:
  - 22 % de recuadros perdidos en costuras de bloque -> mosaico desde todos
    los bloques que tocan el recuadro (los bloques teselan sin solape).
  - un colapso cortado en el borde no se vio -> ventana de 60 m cada 50 m:
    5 m de margen por lado, lo del borde sale completo en el vecino.

Recuadro: antes | despues, 60 m = 600 px por fecha (10 cm nativo), rejilla
tenue 3x3 para que la ubicacion sea legible.

Salidas:
  outputs/cuadricula/recuadros.csv      una fila por recuadro
  outputs/cuadricula/recuadros.geojson  EPSG:9377, con campo 'verif' vacio
                                        para la verificacion humana (paso 4)

uso: python scripts/13_cuadricula.py [hilos=4] [solo_celdas_con_destruido=0]

Con la variable de entorno CELDAS=<csv con gx,gy> lee esas celdas en vez de las
calientes, y SALIDA=<nombre> cambia el nombre de las salidas (recuadros_<nombre>).
La cache de imagenes y respuestas es la misma: un recuadro ya leido no se paga dos veces.

Con CIUDAD=<nombre> (ver 20_ciudad.py) lee en otra ciudad: sus bloques, su cache
(data/cuadricula/v60_<nombre>), su verdad y sus salidas (outputs/cuadricula/<nombre>/).
"""
from __future__ import annotations

import base64
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from triaje.chips import cargar_indice                 # noqa: E402
from triaje.config import DATA, OUTPUTS                # noqa: E402

HILOS = int(sys.argv[1]) if len(sys.argv) > 1 else 4
PILOTO = len(sys.argv) > 2 and sys.argv[2] == "1"
CEL, PASO, VENT, PX = 250, 50.0, 60.0, 600
RES = VENT / PX
NEGRO_MAX = 0.20                     # fraccion sin dato tolerada por fecha
CIUDAD = os.environ.get("CIUDAD")
DIR = DATA / "cuadricula" / ("v60" + (f"_{CIUDAD}" if CIUDAD else ""))
REC = DIR / "recuadros"
CACHE = DIR / "respuestas.jsonl"
OUT = OUTPUTS / "cuadricula" / (CIUDAD or "")
LUGAR, ANTES = ("Buenaventura, Colombia", "2023") if CIUDAD == "buenaventura" else ("Cali, Colombia", "2022")
CELDAS = os.environ.get("CELDAS")
NOMBRE = "recuadros" + (f"_{os.environ['SALIDA']}" if os.environ.get("SALIDA") else "")
for d in (REC, OUT):
    d.mkdir(parents=True, exist_ok=True)

POS = ["TOP_LEFT", "TOP", "TOP_RIGHT", "LEFT", "CENTER", "RIGHT", "BOTTOM_LEFT", "BOTTOM", "BOTTOM_RIGHT"]
PROMPT = [
    {"key": "category", "context":
     f"Two aerial orthophotos of the same 60 m x 60 m area in {LUGAR}, 10 cm resolution. "
     f"LEFT = before ({ANTES}), RIGHT = after a M7.4 earthquake (2026). Faint lines split each image into a 3x3 grid. "
     "Look at the whole AFTER image. Report the MOST SEVERE earthquake damage visible ANYWHERE in it, exactly one of: "
     "COLLAPSE (a building gone or pancaked), PARTIAL_COLLAPSE (part of a structure fallen, roof broken open), "
     "DEBRIS (rubble piles on the ground or roofs), NO_VISIBLE_DAMAGE. "
     "New construction, demolition with clean ground, renovation, lighting, color, shadows, vegetation or vehicles are NOT damage. "
     "Black areas are missing data, not damage. Answer with the single label only."},
    {"key": "location", "context":
     "Where in the AFTER image is that damage? Answer with the grid positions, comma separated, from: "
     + ", ".join(POS) + ". Answer NONE if there is no damage."},
    {"key": "confidence", "context": "How confident are you? Answer HIGH, MEDIUM or LOW only."},
    {"key": "evidence", "context": "In one short sentence, what visual evidence supports your answer?"},
]


def _ciudad():
    import importlib.util
    sp = importlib.util.spec_from_file_location("ciudad", Path(__file__).with_name("20_ciudad.py"))
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    return m


def _verdad_ciudad() -> pd.DataFrame:
    """Huellas de la ciudad con su etiqueta (cx, cy, etiqueta), como ranking.parquet en Cali."""
    C = _ciudad(); h = C.huellas(); E = C.verdad(h)
    E = E[E.dist <= C.P["metrica"]["radio_acierto_m"]]
    E = E.assign(p=E.clase.map({"Destruido": 2, "Afectado": 1}).fillna(0)).sort_values("p", ascending=False)
    E = E.drop_duplicates("idx")
    return h.assign(etiqueta=E.set_index("idx").clase.reindex(h.index).replace("Por Confirmar", None))


def recuadros() -> pd.DataFrame:
    if CELDAS:
        sel = pd.read_csv(CELDAS)[["gx", "gy"]]
    else:
        cel = pd.read_csv(OUTPUTS / "zonas" / "celdas_todas.csv")
        sel = cel[cel.q_s < 0.05]
    if PILOTO:
        sel = sel[sel.destr > 0]
    filas = []
    for c in sel.itertuples():
        for i in range(5):
            for j in range(5):
                cx, cy = c.gx * CEL + PASO * (i + .5), c.gy * CEL + PASO * (j + .5)
                filas.append(dict(tid=f"{c.gx}_{c.gy}_{i}{j}", gx=c.gx, gy=c.gy, cx=cx, cy=cy,
                                  x0=cx - VENT / 2, y0=cy - VENT / 2, x1=cx + VENT / 2, y1=cy + VENT / 2))
    return pd.DataFrame(filas)


def mosaico(T: pd.DataFrame, clave: str) -> None:
    """
    Compone cada recuadro desde todos los bloques que lo tocan.

    Recorre bloque a bloque y libera cada uno. Un recuadro que cruza una
    costura queda en memoria (1 MB) hasta recibir todas sus piezas.
    """
    bl = _ciudad().bloques(clave, _ciudad().huellas()) if CIUDAD else cargar_indice(clave)
    toca: dict[int, list[int]] = {}
    esperado = np.zeros(len(T), int)
    for k, bq in enumerate(bl):
        b = bq.bbox
        m = (T.x1.values > b[0]) & (T.x0.values < b[2]) & (T.y1.values > b[1]) & (T.y0.values < b[3])
        if m.any():
            toca[k] = np.where(m)[0].tolist()
            esperado[m] += 1
    lienzo: dict[int, np.ndarray] = {}
    recibido = np.zeros(len(T), int)
    tids = T.tid.values
    for k, filas in toca.items():
        bq = bl[k]
        img = bq.cargar()
        H, W = img.shape[:2]
        b = bq.bbox
        ex, ey = W / (b[2] - b[0]), H / (b[3] - b[1])
        for f in filas:
            t = T.iloc[f]
            xi0, xi1 = max(t.x0, b[0]), min(t.x1, b[2])
            yi0, yi1 = max(t.y0, b[1]), min(t.y1, b[3])
            i0, i1 = int(round((xi0 - b[0]) * ex)), int(round((xi1 - b[0]) * ex))
            j0, j1 = int(round((b[3] - yi1) * ey)), int(round((b[3] - yi0) * ey))
            ox, oy = int(round((xi0 - t.x0) / RES)), int(round((t.y1 - yi1) / RES))
            w, h = int(round((xi1 - xi0) / RES)), int(round((yi1 - yi0) / RES))
            if f not in lienzo:
                lienzo[f] = np.zeros((PX, PX, 3), np.uint8)
            if i1 > i0 and j1 > j0 and w > 0 and h > 0:
                pieza = np.asarray(Image.fromarray(img[j0:j1, i0:i1]).resize((w, h), Image.BILINEAR))
                w, h = min(w, PX - ox), min(h, PX - oy)
                lienzo[f][oy:oy + h, ox:ox + w] = pieza[:h, :w]
            recibido[f] += 1
            if recibido[f] == esperado[f]:
                Image.fromarray(lienzo.pop(f)).save(REC / f"{tids[f]}_{clave}.png")
        bq.liberar()


def componer(T: pd.DataFrame) -> pd.Series:
    """Antes | despues con rejilla 3x3. Devuelve la fraccion sin dato por recuadro."""
    negro = {}
    for t in T.tid:
        a, b = REC / f"{t}_pre.png", REC / f"{t}_post.png"
        if not (a.exists() and b.exists()):
            negro[t] = 1.0
            continue
        A, B = np.asarray(Image.open(a)), np.asarray(Image.open(b))
        negro[t] = max((A.sum(2) == 0).mean(), (B.sum(2) == 0).mean())
        L = Image.new("RGB", (2 * PX + 10, PX + 30), "white")
        L.paste(Image.fromarray(A), (0, 30))
        L.paste(Image.fromarray(B), (PX + 10, 30))
        dr = ImageDraw.Draw(L)
        dr.text((8, 8), f"BEFORE ({ANTES})", fill="black")
        dr.text((PX + 18, 8), "AFTER (2026)", fill="black")
        for x0 in (0, PX + 10):
            for k in (1, 2):
                dr.line([(x0 + k * PX // 3, 30), (x0 + k * PX // 3, 30 + PX)], fill=(255, 255, 0), width=1)
                dr.line([(x0, 30 + k * PX // 3), (x0 + PX, 30 + k * PX // 3)], fill=(255, 255, 0), width=1)
        L.save(REC / f"{t}.jpg", quality=92)
        a.unlink()
        b.unlink()
    return pd.Series(negro)


def main() -> int:
    T = recuadros()
    print(f"celdas: {T[['gx', 'gy']].drop_duplicates().shape[0]}  recuadros: {len(T)}", flush=True)
    neg_f = DIR / "sin_dato.json"
    neg = json.loads(neg_f.read_text()) if neg_f.exists() else {}
    falt = T[[not (REC / f"{t}.jpg").exists() and t not in neg for t in T.tid]]
    if len(falt):
        t0 = time.time()
        for clave in ("pre", "post"):
            mosaico(falt.reset_index(drop=True), clave)
            print(f"  mosaico {clave}: {time.time()-t0:.0f} s", flush=True)
        neg.update(componer(falt).to_dict())
        neg_f.write_text(json.dumps(neg))
    T["sin_dato"] = T.tid.map(neg).fillna(0.0)
    usable = (T.sin_dato <= NEGRO_MAX) & np.array([(REC / f"{t}.jpg").exists() for t in T.tid])
    print(f"recuadros usables: {usable.sum()} de {len(T)}  "
          f"(descartados por >{NEGRO_MAX:.0%} sin dato: {(~usable).sum()})", flush=True)

    # verdad: edificios etiquetados (ya emparejados a huella) dentro del nucleo de 50 m
    r = _verdad_ciudad() if CIUDAD else pd.read_parquet(OUTPUTS / "ranking.parquet")
    def cuenta(sub):
        return [int(((sub.cx >= t.cx - PASO / 2) & (sub.cx < t.cx + PASO / 2) &
                     (sub.cy >= t.cy - PASO / 2) & (sub.cy < t.cy + PASO / 2)).sum()) for t in T.itertuples()]
    T["destr"] = cuenta(r[r.etiqueta == "Destruido"])
    T["afect"] = cuenta(r[r.etiqueta == "Afectado"])
    T["n_edif"] = cuenta(r)

    from arcgis.ai import AIUtilsResponse, analyze_image
    from arcgis.gis import GIS
    gis = GIS("pro")
    me = gis.users.me
    print(f"organizacion: {gis.properties.get('name')} ({gis.properties.get('urlKey')})  usuario: {me.username}")
    cred0 = me.availableCredits
    print(f"creditos al iniciar: {cred0}", flush=True)

    hechos = set()
    if CACHE.exists():
        hechos = {json.loads(l)["tid"] for l in CACHE.read_text(encoding="utf-8").splitlines()
                  if l.strip() and "error" not in json.loads(l)}
    pend = [t for t, u in zip(T.tid, usable) if u and t not in hechos]
    print(f"llamadas pendientes: {len(pend)}", flush=True)
    lock = threading.Lock()
    cuenta_ = [0]
    t0 = time.time()

    def leer(tid):
        img = "data:image/jpeg;base64," + base64.b64encode((REC / f"{tid}.jpg").read_bytes()).decode()
        resp = None
        for intento in range(6):
            try:
                resp = analyze_image(image=img, prompt=PROMPT, gis=gis)
            except Exception as ex:          # 429 llega como excepcion, sin status preservado
                resp = ex
                time.sleep(2 ** intento * 5)
                continue
            if isinstance(resp, AIUtilsResponse):
                break
            time.sleep(2 ** intento * 5)
        out = {"tid": tid}
        if isinstance(resp, AIUtilsResponse):
            meta = resp.meta if isinstance(resp.meta, dict) else (resp.meta.model_dump() if resp.meta else {})
            out["modelo"] = meta.get("model")
            out["tokens"] = (meta.get("usage") or {}).get("totalTokens")
            for it in resp.results or []:
                it = it if isinstance(it, dict) else it.model_dump()
                out[it.get("key")] = it.get("value")
        else:
            out["error"] = str(getattr(resp, "value", resp))[:300]
        with lock:
            with CACHE.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(out, ensure_ascii=False, default=str) + "\n")
            cuenta_[0] += 1
            if cuenta_[0] % 100 == 0:
                v = cuenta_[0] / (time.time() - t0)
                print(f"  {cuenta_[0]}/{len(pend)}  {v*60:.0f}/min  faltan ~{(len(pend)-cuenta_[0])/v/60:.0f} min", flush=True)

    with ThreadPoolExecutor(HILOS) as ex:
        list(ex.map(leer, pend))

    # ---- resumen ----
    R = pd.DataFrame([json.loads(l) for l in CACHE.read_text(encoding="utf-8").splitlines() if l.strip()])
    if "error" in R:
        R = R.sort_values("error", na_position="first")         # una lectura buena (sin error) gana a un error
    R = R.drop_duplicates("tid", keep="first")
    R["cat"] = R.category.astype(str).str.upper().str.extract(
        r"(PARTIAL_COLLAPSE|COLLAPSE|DEBRIS|NO_VISIBLE_DAMAGE)")[0]
    R["conf"] = R.confidence.astype(str).str.upper().str.extract(r"(HIGH|MEDIUM|LOW)")[0]
    T = T.merge(R.drop(columns=["category", "confidence"]), on="tid", how="left")
    T["dano_llm"] = T.cat.isin(["COLLAPSE", "PARTIAL_COLLAPSE", "DEBRIS"])
    T["prioridad"] = np.select([T.dano_llm & (T.conf == "HIGH"), T.dano_llm], ["1_alta", "2_media"], "3_sin")
    T["verif"] = ""
    T.to_csv(OUT / f"{NOMBRE}.csv", index=False)

    campos = ["tid", "gx", "gy", "cat", "conf", "location", "evidence", "prioridad",
              "destr", "afect", "n_edif", "sin_dato", "verif"]
    feats = []
    for t in T.itertuples():
        x0, y0 = t.cx - PASO / 2, t.cy - PASO / 2        # se dibuja el nucleo de 50 m: teselan sin solape
        props = {c: (None if pd.isna(getattr(t, c)) else getattr(t, c)) for c in campos}
        props = {k: (v.item() if hasattr(v, "item") else v) for k, v in props.items()}
        feats.append({"type": "Feature", "properties": props, "geometry": {"type": "Polygon", "coordinates": [[
            [x0, y0], [x0 + PASO, y0], [x0 + PASO, y0 + PASO], [x0, y0 + PASO], [x0, y0]]]}})
    (OUT / f"{NOMBRE}.geojson").write_text(json.dumps(
        {"type": "FeatureCollection", "crs": {"type": "name", "properties": {"name": "EPSG:9377"}},
         "features": feats}, ensure_ascii=False), encoding="utf-8")

    time.sleep(5)
    cred1 = gis.users.get(me.username).availableCredits
    tok = pd.to_numeric(R.get("tokens"), errors="coerce")
    L = T[T.cat.notna()]
    print(f"\n{'='*66}\n  CUADRICULA  ·  {len(L)} recuadros leidos de {len(T)}  ·  modelo {list(R.modelo.dropna().unique())}")
    print(f"  errores sin resolver: {T.error.notna().sum() if 'error' in T else 0}")
    print(f"  creditos: {cred0} -> {cred1}  (gastados: {cred0 - cred1:.4f}; la facturacion va con retraso)")
    print(f"  tokens por llamada: mediana {tok.median():,.0f}   total {tok.sum():,.0f}")
    print(f"\n{pd.crosstab(L.cat, L.conf.fillna('?'), margins=True).to_string()}")
    for nom, sub in (("con destruido conocido", L[L.destr > 0]),
                     ("con solo afectado", L[(L.destr == 0) & (L.afect > 0)]),
                     ("sin etiqueta", L[(L.destr == 0) & (L.afect == 0)])):
        if len(sub):
            print(f"  {nom:>24}: {len(sub):>5}  marcados {sub.dano_llm.sum():>4} ({sub.dano_llm.mean():.0%})"
                  f"   alta {(sub.prioridad == '1_alta').sum():>4} ({(sub.prioridad == '1_alta').mean():.0%})")
    print(f"\n  a verificar (prioridad alta): {(T.prioridad == '1_alta').sum()} recuadros")
    print(f"  -> {OUT / (NOMBRE + '.geojson')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
