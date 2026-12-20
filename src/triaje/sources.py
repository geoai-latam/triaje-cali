"""
Acceso a las fuentes. Todo publico, ningun token.

Verificado el 2026-09-04/05 contra los servicios en vivo.
"""
from __future__ import annotations

import io
import math
import time
from dataclasses import dataclass
from pathlib import Path

import requests

from .config import P

UA = {"User-Agent": "triaje-cali/0.1 (GeoAI LATAM)"}


# --------------------------------------------------------------------------
# Ortoimagen del IGAC
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Orto:
    clave: str          # "pre" | "post"
    url: str
    fecha: str
    bandas: int
    max_w: int
    max_h: int

    @classmethod
    def cargar(cls, clave: str) -> "Orto":
        c = P["ortos"][clave]
        return cls(clave, c["url"], c["fecha"], c["bandas"], c["max_w"], c["max_h"])

    def export_a_disco(self, bbox, size, destino, sr: int = 9377,
                       band_ids: str | None = None, fmt: str = "jpg") -> int:
        """
        Igual que export() pero escribe directo a disco en trozos.

        Nunca sostiene el bloque entero en memoria. Con bloques de 61 Mpx y
        13,7 MB comprimidos eso importa: la sesion tenia 4 GB libres de 32 y
        el harness mata procesos cuando el sistema anda escaso.
        """
        w, h = size
        params = {"bbox": ",".join(f"{v:.4f}" for v in bbox),
                  "bboxSR": sr, "imageSR": sr,
                  "size": f"{w},{h}", "format": fmt, "f": "image"}
        if band_ids:
            params["bandIds"] = band_ids
        ultimo = None
        for intento in range(P["extraccion"]["reintentos"]):
            try:
                with requests.get(f"{self.url}/exportImage", params=params,
                                  headers=UA, stream=True,
                                  timeout=P["extraccion"]["timeout_s"]) as r:
                    r.raise_for_status()
                    n = 0
                    with open(destino, "wb") as fh:
                        for trozo in r.iter_content(chunk_size=262144):
                            fh.write(trozo)
                            n += len(trozo)
                if n < 1000:
                    raise RuntimeError(f"respuesta de {n} bytes")
                return n
            except Exception as e:                              # noqa: BLE001
                ultimo = e
                time.sleep(2 ** intento)
        raise RuntimeError(f"exportImage fallo tras reintentos: {ultimo}")

    def export(self, bbox: tuple[float, float, float, float], size: tuple[int, int],
               sr: int = 9377, band_ids: str | None = None,
               fmt: str = "jpg") -> bytes:
        """
        Un bloque de pixeles. bbox = (xmin, ymin, xmax, ymax) en `sr`.

        El servicio post topa en 15000 x 4100 px por peticion; el pre no tiene
        tope practico. Pedir bloques grandes y teselar en local: una peticion
        por edificio seria inviable.
        """
        w, h = size
        if w > self.max_w or h > self.max_h:
            raise ValueError(
                f"{self.clave}: {w}x{h} excede el tope {self.max_w}x{self.max_h}")

        params = {
            "bbox": ",".join(f"{v:.4f}" for v in bbox),
            "bboxSR": sr, "imageSR": sr,
            "size": f"{w},{h}", "format": fmt, "f": "image",
        }
        if band_ids:
            params["bandIds"] = band_ids

        ultimo = None
        for intento in range(P["extraccion"]["reintentos"]):
            try:
                r = requests.get(f"{self.url}/exportImage", params=params,
                                 headers=UA, timeout=P["extraccion"]["timeout_s"])
                r.raise_for_status()
                if not r.content.startswith(b"\xff\xd8") and fmt == "jpg":
                    raise RuntimeError(f"respuesta no-JPEG: {r.content[:120]!r}")
                return r.content
            except Exception as e:                      # noqa: BLE001
                ultimo = e
                time.sleep(2 ** intento)
        raise RuntimeError(f"exportImage fallo tras reintentos: {ultimo}")

    def bloques(self, aoi: tuple[float, float, float, float] | None = None):
        """
        Trocea el AOI en bloques del tamano maximo que acepta el servicio.
        Rinde (bbox, (w_px, h_px)) listos para `export`.
        """
        a = aoi or (P["aoi"]["xmin"], P["aoi"]["ymin"], P["aoi"]["xmax"], P["aoi"]["ymax"])
        gsd = P["ortos"][self.clave]["gsd_m"]
        bw = min(P["extraccion"]["bloque_w_m"], self.max_w * gsd)
        bh = min(P["extraccion"]["bloque_h_m"], self.max_h * gsd)

        x = a[0]
        while x < a[2]:
            y = a[1]
            while y < a[3]:
                x2, y2 = min(x + bw, a[2]), min(y + bh, a[3])
                w = int(round((x2 - x) / gsd))
                h = int(round((y2 - y) / gsd))
                if w > 0 and h > 0:
                    yield (x, y, x2, y2), (w, h)
                y = y2
            x = x2

    def n_bloques(self, aoi=None) -> int:
        return sum(1 for _ in self.bloques(aoi))


# --------------------------------------------------------------------------
# Huellas de Overture -- version ANTERIOR al sismo
# --------------------------------------------------------------------------
def huellas(bbox_lonlat: tuple[float, float, float, float],
            release: str | None = None):
    """
    Edificios de Overture en un bbox geografico, via duckdb sobre S3.

    Se usa la version 2026-07-22.0, anterior al 10 de agosto. La del 19 de
    agosto trae 258 edificios mas en la zona danada y podria estar codificando
    la respuesta -- Overture ingiere OSM, y hubo mapeo post-evento.
    """
    import duckdb

    rel = release or P["huellas"]["release"]
    ruta = P["huellas"]["s3"].format(release=rel)
    w, s, e, n = bbox_lonlat

    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs; INSTALL spatial; LOAD spatial;")
    con.execute("SET s3_region='us-west-2';")
    return con.execute(f"""
        SELECT id, height, num_floors, class, subtype, roof_shape,
               ST_AsText(geometry) AS wkt,
               bbox.xmin AS xmin, bbox.ymin AS ymin,
               bbox.xmax AS xmax, bbox.ymax AS ymax
        FROM read_parquet('{ruta}', hive_partitioning=1)
        WHERE bbox.xmin BETWEEN {w} AND {e}
          AND bbox.ymin BETWEEN {s} AND {n}
    """).df()


# --------------------------------------------------------------------------
# Verdad de referencia -- NO SE ABRE hasta la Fase 5
# --------------------------------------------------------------------------
def verdad(capa: int = 1):
    """
    Capa 0 = 21 puntos Copernicus con grado. Capa 1 = 338 poligonos locales.

    Uso legitimo: Fase 1 (caracterizar el techo) y Fase 5 (puntuar, un solo
    disparo). Nunca para elegir el AOI, fijar umbrales o calibrar el prompt.
    """
    r = requests.get(f"{P['verdad']['url']}/{capa}/query", headers=UA, timeout=90,
                     params={"where": "1=1", "outFields": "*",
                             "outSR": 4326, "f": "json"})
    r.raise_for_status()
    return r.json()


# --------------------------------------------------------------------------
# Wayback -- epocas intermedias para el filtro temporal
# --------------------------------------------------------------------------
def wayback_releases() -> dict:
    """
    Las 196 versiones fechadas de Esri World Imagery Wayback.

    Sirven para preguntar si un edificio ya no estaba antes del sismo. Techo
    honesto sobre esta zona: z18, unos 60 cm.
    """
    r = requests.get(P["wayback"]["config"], headers=UA, timeout=60)
    r.raise_for_status()
    return r.json()
