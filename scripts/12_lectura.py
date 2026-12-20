"""
Paso 5 -- Primera lectura con analyze_image sobre la cabeza del ranking.

El LLM no detecta: filtra. Lee el top N del ranking post-only y separa los
que muestran colapso de los falsos positivos tipicos del priorizador (techo
intacto, obra nueva). Lo que marca con dano pasa a verificacion humana.

Servicio: utilidades de IA de ArcGIS Online (aiutils.arcgis.com) de la
organizacion con sesion activa en Pro. Se registra organizacion, usuario,
modelo, tokens por llamada y el saldo de creditos antes y despues del lote.

Trampas verificadas (2026-10-13):
  - el base64 tiene que ir como data URI 'data:image/jpeg;base64,...'; sin el
    prefijo el servidor responde 400 y la libreria esconde el mensaje
    (AttributeError: 'HTTPError' object has no attribute 'json').
  - Bloque.cargar() cachea la imagen: hay que liberar bloque a bloque o se
    acumulan 180 MB por bloque.

Lienzo: antes | despues, ventana de 40 m, cruz en el centroide. Cuatro clases,
nunca EMS-98 de cinco grados. Respuestas en cache jsonl: re-correr no gasta.

uso: python scripts/12_lectura.py [N=2000] [hilos=4]
"""
from __future__ import annotations

import base64
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from triaje.chips import cargar_indice                 # noqa: E402
from triaje.config import DATA, OUTPUTS                # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
HILOS = int(sys.argv[2]) if len(sys.argv) > 2 else 4
VENT, PX = 40.0, 400

LIEN = DATA / "lectura" / "lienzos"
CACHE = DATA / "lectura" / "respuestas.jsonl"
OUT = OUTPUTS / "lectura"
for d in (LIEN, OUT):
    d.mkdir(parents=True, exist_ok=True)

PROMPT = [
    {"key": "category", "context":
     "Two aerial orthophotos of the same place in Cali, Colombia, 10 cm resolution, ~40 m wide. "
     "LEFT = before (2022), RIGHT = after a M7.4 earthquake (2026). The red cross marks the target building. "
     "Classify the TARGET building in the AFTER image into exactly one of: COLLAPSE (building gone or pancaked), "
     "PARTIAL_COLLAPSE (part of the structure fallen, roof broken), DEBRIS (rubble piles around or on it, roof intact), "
     "NO_VISIBLE_CHANGE. Differences in lighting, color, shadows, vegetation or vehicles are NOT damage. "
     "Answer with the single label only."},
    {"key": "confidence", "context": "How confident are you in that label? Answer HIGH, MEDIUM or LOW only."},
    {"key": "evidence", "context": "In one short sentence, what visual evidence supports the label for the target building?"},
]


def lienzos(sel: pd.DataFrame) -> None:
    """Corta antes y despues bloque a bloque, liberando cada uno; luego compone."""
    faltan = sel[[not (LIEN / f"{i}.jpg").exists() for i in sel.idx]]
    if faltan.empty:
        return
    print(f"lienzos por hacer: {len(faltan)}", flush=True)
    for clave in ("pre", "post"):
        bl = cargar_indice(clave)
        asig: dict[int, list] = {}
        for r in faltan.itertuples():
            for k, bq in enumerate(bl):
                if bq.contiene(r.cx, r.cy, VENT / 2):
                    asig.setdefault(k, []).append(r)
                    break
        for k, filas in asig.items():
            for r in filas:
                c = bl[k].chip(r.cx, r.cy, VENT, PX)
                if c is not None:
                    Image.fromarray(c).save(LIEN / f"{r.idx}_{clave}.png")
            bl[k].liberar()
        print(f"  {clave}: {sum(map(len, asig.values()))} cortados en {len(asig)} bloques", flush=True)
    for r in faltan.itertuples():
        a, b = LIEN / f"{r.idx}_pre.png", LIEN / f"{r.idx}_post.png"
        if not (a.exists() and b.exists()):
            continue
        L = Image.new("RGB", (2 * PX + 10, PX + 30), "white")
        L.paste(Image.open(a), (0, 30))
        L.paste(Image.open(b), (PX + 10, 30))
        dr = ImageDraw.Draw(L)
        dr.text((8, 8), "BEFORE (2022)", fill="black")
        dr.text((PX + 18, 8), "AFTER (2026)", fill="black")
        for x0 in (0, PX + 10):
            cx, cy = x0 + PX // 2, 30 + PX // 2
            for seg in (((cx - 12, cy), (cx - 4, cy)), ((cx + 4, cy), (cx + 12, cy)),
                        ((cx, cy - 12), (cx, cy - 4)), ((cx, cy + 4), (cx, cy + 12))):
                dr.line(seg, fill="red", width=2)
        L.save(LIEN / f"{r.idx}.jpg", quality=92)
        a.unlink()
        b.unlink()


def main() -> int:
    from arcgis.ai import AIUtilsResponse, analyze_image
    from arcgis.gis import GIS

    gis = GIS("pro")
    me = gis.users.me
    org = gis.properties.get("name")
    print(f"organizacion: {org} ({gis.properties.get('urlKey')})  usuario: {me.username}")
    cred0 = me.availableCredits
    print(f"creditos disponibles al iniciar: {cred0}")

    r = pd.read_parquet(OUTPUTS / "ranking.parquet")
    sel = r.head(N).copy()
    sel["idx"] = sel.index
    lienzos(sel)

    hechos = set()
    if CACHE.exists():
        hechos = {json.loads(l)["idx"] for l in CACHE.read_text(encoding="utf-8").splitlines() if l.strip()}
    pend = [x for x in sel.itertuples() if x.idx not in hechos and (LIEN / f"{x.idx}.jpg").exists()]
    print(f"llamadas pendientes: {len(pend)}  (en cache: {len(hechos)})", flush=True)

    lock = threading.Lock()
    cuenta = [0]
    t0 = time.time()

    def leer(x):
        img = "data:image/jpeg;base64," + base64.b64encode((LIEN / f"{x.idx}.jpg").read_bytes()).decode()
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
        out = {"idx": int(x.idx), "rango": int(x.rango), "t": datetime.now().isoformat(timespec="seconds")}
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
            cuenta[0] += 1
            if cuenta[0] % 50 == 0:
                v = cuenta[0] / (time.time() - t0)
                print(f"  {cuenta[0]}/{len(pend)}  {v*60:.0f}/min  faltan ~{(len(pend)-cuenta[0])/v/60:.0f} min", flush=True)

    with ThreadPoolExecutor(HILOS) as ex:
        list(ex.map(leer, pend))

    # ---- resumen ----
    R = pd.DataFrame([json.loads(l) for l in CACHE.read_text(encoding="utf-8").splitlines() if l.strip()])
    R = R.drop_duplicates("idx", keep="last")
    R["cat"] = R.category.astype(str).str.upper().str.extract(
        r"(PARTIAL_COLLAPSE|COLLAPSE|DEBRIS|NO_VISIBLE_CHANGE)")[0]
    T = sel.drop(columns=["rango"]).merge(R, on="idx")
    zonas = OUTPUTS / "zonas" / "celdas_todas.csv"
    if zonas.exists():
        cel = pd.read_csv(zonas)
        hot = set(zip(cel.gx[cel.q_s < 0.05], cel.gy[cel.q_s < 0.05]))
        T["celda_caliente"] = [(a, b) in hot for a, b in zip((T.cx // 250).astype(int), (T.cy // 250).astype(int))]
    T["dano_llm"] = T.cat.isin(["COLLAPSE", "PARTIAL_COLLAPSE", "DEBRIS"])
    T.to_csv(OUT / f"lectura_top{N}.csv", index=False)

    time.sleep(5)
    cred1 = gis.users.get(me.username).availableCredits
    tok = pd.to_numeric(R.tokens, errors="coerce").sum() if "tokens" in R else float("nan")
    print(f"\n{'='*66}\n  LECTURA  top {N:,}  ·  {org} / {me.username}  ·  modelo {R.modelo.dropna().unique()}")
    print(f"  errores: {R.error.notna().sum() if 'error' in R else 0}")
    print(f"  creditos: {cred0} -> {cred1}  (gastados en esta corrida: {cred0 - cred1:.4f}; la facturacion puede ir con retraso)")
    print(f"  tokens en cache: {tok:,.0f}")
    print(f"\n{T.cat.fillna('?').value_counts().to_string()}")
    print(f"\n  marcados con dano: {T.dano_llm.sum()} de {len(T)}  ({T.dano_llm.mean():.0%})")
    for a, b in ((1, 100), (101, 500), (501, 1000), (1001, 2000), (2001, 5000)):
        s = T[(T.rango >= a) & (T.rango <= b)]
        if len(s):
            print(f"    rango {a:>5}-{b:<5}: {s.dano_llm.mean():.0%}  ({s.dano_llm.sum()}/{len(s)})")
    print(f"\n  -> {OUT / f'lectura_top{N}.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
