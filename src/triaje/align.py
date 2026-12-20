"""
Diagnostico del campo de desplazamiento. MEDIR, no corregir.

Lo que medimos en la exploracion no es error de coregistro en el sentido en que
la literatura usa la palabra: es desplazamiento diferencial por relieve.

    zona                mediana   max     coherencia
    baja altura          0,76 m   9,1 m   alta        <- sesgo global, corregible
    denso 1-2 pisos      2,52 m   5,3 m   coherente   <- la correlacion engancha
                                                         en los techos
    centro con torres    4,80 m  14,8 m   INCOHERENTE <- alturas mezcladas,
                                                         picos en competencia

La incoherencia entre celdas vecinas no es ruido de medicion: es la firma
diagnostica de que el campo depende de la altura del objeto. Y eso lo vuelve
DISCONTINUO en el borde de cada edificio -- el suelo y el techo, a diez
centimetros, exigen corrimientos distintos.

Consecuencia: ninguna transformacion 2D lo corrige. Ni global, ni polinomica,
ni spline, ni rubber-sheeting, ni flujo optico denso. Cualquier warp suave
arregla el techo y estira la calle.

Por eso: se corrige SOLO el sesgo global de las celdas de baja altura, y el
resto se trata estratificando la ciudad en tres regimenes.

Y el offset por objeto tiene un premio: si el techo se colapso o se demolio,
no hay pico coherente que encontrar. **El fracaso de la correlacion es en si
mismo el indicador de cambio.**
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter

PICO_FIABLE = 0.010     # por debajo de esto el emparejamiento no es de fiar


@dataclass(frozen=True)
class Corrimiento:
    dy_px: float
    dx_px: float
    pico: float
    gsd_m: float

    @property
    def dy_m(self) -> float:
        return self.dy_px * self.gsd_m

    @property
    def dx_m(self) -> float:
        return self.dx_px * self.gsd_m

    @property
    def magnitud_m(self) -> float:
        return float(np.hypot(self.dy_px, self.dx_px) * self.gsd_m)

    @property
    def fiable(self) -> bool:
        return self.pico >= PICO_FIABLE


def _hp(a: np.ndarray, sigma: float = 6.0) -> np.ndarray:
    """Pasa-altos con ventana de Hann: quita radiometria, deja estructura."""
    h = a.astype(np.float64) - gaussian_filter(a.astype(np.float64), sigma)
    return h * np.hanning(h.shape[0])[:, None] * np.hanning(h.shape[1])[None, :]


def correlacion_fase(a: np.ndarray, b: np.ndarray, gsd_m: float = 0.10,
                     sigma: float = 6.0) -> Corrimiento:
    """Corrimiento de `a` respecto a `b`, en escala de grises."""
    A, B = np.fft.fft2(_hp(a, sigma)), np.fft.fft2(_hp(b, sigma))
    R = A * np.conj(B)
    R /= np.abs(R) + 1e-12
    r = np.fft.ifft2(R).real
    idx = np.unravel_index(np.argmax(r), r.shape)
    sh = [idx[0], idx[1]]
    for i, n in enumerate(r.shape):
        if sh[i] > n // 2:
            sh[i] -= n
    return Corrimiento(float(sh[0]), float(sh[1]), float(r.max()), gsd_m)


def malla(a: np.ndarray, b: np.ndarray, n: int = 4, gsd_m: float = 0.10):
    """
    Corrimiento local en malla n x n. Devuelve una matriz de Corrimiento.

    Coherente en direccion => sesgo sistematico, corregible con traslacion.
    Direcciones contradictorias entre celdas vecinas => paralaje: no hay warp
    que lo arregle, la zona sale del analisis automatico.
    """
    th, tw = a.shape[0] // n, a.shape[1] // n
    out = []
    for r in range(n):
        fila = []
        for c in range(n):
            sl = (slice(r * th, (r + 1) * th), slice(c * tw, (c + 1) * tw))
            fila.append(correlacion_fase(a[sl], b[sl], gsd_m))
        out.append(fila)
    return out


def coherencia(m) -> float:
    """
    Que tan alineados van los vectores fiables de la malla, de 0 a 1.

    Cerca de 1: un solo corrimiento explica todo -> traslacion global sirve.
    Cerca de 0: cada celda apunta a otro lado -> relieve, zona no tratable.
    """
    v = [(c.dy_m, c.dx_m) for fila in m for c in fila if c.fiable]
    if len(v) < 4:
        return 0.0
    a = np.array(v)
    norm = np.linalg.norm(a, axis=1, keepdims=True)
    u = a / np.where(norm < 1e-9, 1, norm)
    return float(np.linalg.norm(u.mean(axis=0)))


def regimen(m) -> str:
    """
    Clasifica la zona segun lo medido. Define como se trata cada parte.

      "A"  baja altura, residual < 1 m         -> analisis por edificio
      "B"  denso, coherente 1-3 m              -> offset estimado por objeto
      "C"  torres, incoherente                 -> fuera del automatico
    """
    mags = [c.magnitud_m for fila in m for c in fila if c.fiable]
    if len(mags) < 4:
        return "C"
    med, coh = float(np.median(mags)), coherencia(m)
    if med < 1.0 and coh > 0.6:
        return "A"
    if med < 3.5 and coh > 0.5:
        return "B"
    return "C"
