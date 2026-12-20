"""
Corte de chips desde los bloques locales.

Los chips no se guardan en disco: se cortan en memoria de los bloques ya
descargados, cuando hacen falta. Materializarlos serian ~30 GB en un tercio
de millon de archivos, y la Fase 2 necesita poder probar variantes de
resolucion y de ventana sin volver a bajar nada.

La huella se usa como LOCALIZADOR -- el chip va centrado en su centroide --,
nunca como mascara. Medido sobre 120 poligonos, solo el 34 % encierra un
techo; el resto tienen forma de lote o cruzan varias cubiertas. Enmascarar
al poligono meteria patio y vecino en el vector.

Consecuencia a declarar: la unidad de analisis es la vecindad de un centroide,
no un edificio. En tejido denso es un pedazo de manzana. Encaja con la verdad
de referencia, que son predios con direccion y no cubiertas.
"""
from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .config import P, RAW

LADO_M = P["extraccion"]["chip_px"] * P["ortos"]["post"]["gsd_m"]   # 25,6 m


@dataclass
class Bloque:
    """Un bloque descargado, con su georreferencia."""
    bbox: tuple[float, float, float, float]
    size: tuple[int, int]
    archivo: Path

    _img: np.ndarray | None = None

    def cargar(self) -> np.ndarray:
        if self._img is None:
            self._img = np.asarray(Image.open(self.archivo).convert("RGB"))
        return self._img

    def liberar(self) -> None:
        self._img = None

    def contiene(self, x: float, y: float, margen: float = 0.0) -> bool:
        b = self.bbox
        return (b[0] + margen <= x <= b[2] - margen and
                b[1] + margen <= y <= b[3] - margen)

    def chip(self, cx: float, cy: float, lado_m: float = LADO_M,
             px: int | None = None) -> np.ndarray | None:
        """
        Recorta un chip centrado en (cx, cy). None si se sale del bloque.

        Devuelve uint8 [px, px, 3]. El remuestreo a `px` permite probar en la
        Fase 2 resolucion nativa contra los 0,6 m del entrenamiento del modelo.
        """
        px = px or P["modelo"]["entrada_px"]
        img = self.cargar()
        H, W = img.shape[:2]
        b = self.bbox
        esc_x = W / (b[2] - b[0])
        esc_y = H / (b[3] - b[1])

        i0 = int(round((cx - lado_m / 2 - b[0]) * esc_x))
        i1 = int(round((cx + lado_m / 2 - b[0]) * esc_x))
        j0 = int(round((b[3] - cy - lado_m / 2) * esc_y))
        j1 = int(round((b[3] - cy + lado_m / 2) * esc_y))
        if i0 < 0 or j0 < 0 or i1 > W or j1 > H or i1 <= i0 or j1 <= j0:
            return None

        recorte = img[j0:j1, i0:i1]
        if recorte.shape[0] != px or recorte.shape[1] != px:
            recorte = np.asarray(
                Image.fromarray(recorte).resize((px, px), Image.BILINEAR))
        return recorte


def cargar_indice(clave: str) -> list[Bloque]:
    """
    Los bloques descargados de una fecha, listos para cortar.

    El indice se DERIVA de lo que hay en disco, no se lee de un json guardado.
    La rejilla de bloques es determinista -- el bloque i siempre tiene el mismo
    bbox --, asi que basta el numero del archivo para reconstruir su geometria.

    Esto evita un fallo que ya ocurrio: el extractor escribia el indice solo al
    terminar las dos fechas, y como el proceso murio por memoria varias veces,
    152 bloques quedaron en disco pero invisibles para todo lo demas. Un estado
    derivado no puede quedar desincronizado.
    """
    from .config import aoi_9377
    from .sources import Orto

    rejilla = list(Orto.cargar(clave).bloques(aoi_9377()))
    dest = RAW / "bloques" / clave
    out = []
    for f in sorted(dest.glob("b*.jpg")):
        if f.stat().st_size < 1000:
            continue
        i = int(f.stem[1:])
        if i >= len(rejilla):
            continue
        bb, sz = rejilla[i]
        out.append(Bloque(tuple(bb), tuple(sz), f))
    return out


def recorrer(clave: str, huellas, lado_m: float = LADO_M, px: int | None = None,
             margen: float | None = None):
    """
    Genera (indice_de_huella, chip) recorriendo bloque a bloque.

    Va en streaming y libera cada bloque al terminarlo: nunca hay mas de una
    imagen de 61 Mpx en memoria. El aviso de memoria baja de la sesion anterior
    fue por cargar de mas, y aqui se evita por construccion.

    Las huellas a menos de medio chip del borde del bloque se saltan: su chip
    quedaria cortado. Se recuperan desde el bloque vecino.
    """
    margen = margen if margen is not None else lado_m / 2
    bloques = cargar_indice(clave)
    vistos: set[int] = set()
    for bq in bloques:
        b = bq.bbox
        m = ((huellas.cx >= b[0] + margen) & (huellas.cx <= b[2] - margen) &
             (huellas.cy >= b[1] + margen) & (huellas.cy <= b[3] - margen))
        idxs = huellas.index[m]
        idxs = [i for i in idxs if i not in vistos]
        if not idxs:
            continue
        for i in idxs:
            r = huellas.loc[i]
            c = bq.chip(r.cx, r.cy, lado_m, px)
            if c is not None:
                vistos.add(i)
                yield i, c
        bq.liberar()


def cobertura(clave: str, huellas) -> dict:
    """Cuantas huellas quedan cubiertas por algun bloque, y cuantas se pierden."""
    bloques = cargar_indice(clave)
    margen = LADO_M / 2
    cub = np.zeros(len(huellas), dtype=bool)
    cx = huellas.cx.values
    cy = huellas.cy.values
    for bq in bloques:
        b = bq.bbox
        cub |= ((cx >= b[0] + margen) & (cx <= b[2] - margen) &
                (cy >= b[1] + margen) & (cy <= b[3] - margen))
    return dict(bloques=len(bloques), cubiertas=int(cub.sum()),
                perdidas=int((~cub).sum()),
                pct=round(100 * cub.mean(), 1))
