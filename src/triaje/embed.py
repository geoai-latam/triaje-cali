"""
DINOv3 en PyTorch directo, no por la herramienta de Pro.

Por que no la herramienta (todo verificado leyendo su codigo dentro del .dlpk):

  - emite un poligono por parche de 16x16 px, con su BLOB: 256 entidades por
    tesela. A nuestra resolucion serian ~169 millones de entidades.
  - descarta el CLS token (`return_class_token=False`)
  - corre en FP32 puro, sin AMP
  - fuerza modo determinista sin poder apagarlo: TF32 desactivado en matmul,
    cudnn.benchmark=False, sin autotuning. En una Ada, una ViT-L es casi todo
    matmul: es la penalizacion mas grande del pipeline.
  - batch_size por defecto 4, y recortado a cuadrado perfecto: pides 128, da 121
  - serializa cada parche a base64 + JSON, monohilo en CPU
  - ante falta de memoria falla; no cae a CPU

Haciendolo aqui: un vector por edificio en vez de 256 por tesela, AMP activable,
lote grande, y el BLOB escrito con el formato documentado por Esri.

Los pesos se sacan del propio .dlpk (descarga anonima, sin la verja de licencia
de HuggingFace). La licencia DINOv3 de Meta sigue aplicando igual.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import torch

from .config import P, RAW

_M = P["modelo"]
MEAN = torch.tensor(_M["mean"]).view(1, 3, 1, 1)
STD = torch.tensor(_M["std"]).view(1, 3, 1, 1)


def preparar_pesos(dlpk: Path | str) -> tuple[Path, Path]:
    """Extrae el .pth y el repo dino-hub del .dlpk. Devuelve (pth, hub)."""
    destino = RAW / "dinov3"
    destino.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dlpk) as z:
        z.extractall(destino)
    pth = next(destino.rglob("dinov3_vitl16_pretrain_sat493m-*.pth"))
    hub = next(p for p in destino.rglob("dino-hub") if p.is_dir())
    return pth, hub


def cargar(pth: Path | str, hub: Path | str, device: str = "cuda"):
    """
    ViT-L/16 con pesos SAT-493M.

    `untie_global_and_local_cls_norm=True` es obligatorio con pesos SAT: con
    LVD el flag es False y el state_dict no encaja.
    """
    import sys
    sys.path.insert(0, str(hub))
    from dinov3.hub.backbones import dinov3_vitl16     # type: ignore

    # NO se pasa untie_global_and_local_cls_norm: el wrapper de Meta lo deriva
    # solo. Extrae el hash del nombre del archivo con la regex -(.{8}).pth y
    # activa el flag si vale "eadcf0ff", que es la firma de los pesos SAT-493M.
    # Pasarlo explicito choca con el valor que la funcion ya calculo.
    m = dinov3_vitl16(weights=str(pth))
    m = m.to(device).eval()
    if _M["precision"] == "fp16":
        m = m.half()
    return m


@torch.no_grad()
def vectorizar(modelo, chips: np.ndarray, device: str = "cuda",
               pooling: str | None = None) -> np.ndarray:
    """
    chips: uint8 [N, 256, 256, 3] -> embeddings float32 [N, 1024].

    pooling:
      "cls"           token de clase -- el que la herramienta de Esri descarta
      "mean_patches"  media de los 256 parches
    Cual va mejor se decide midiendo en la Fase 2, no por corazonada.
    """
    pooling = pooling or _M["pooling"]
    x = torch.from_numpy(chips).permute(0, 3, 1, 2).float() / 255.0
    x = (x - MEAN) / STD
    x = x.to(device)
    if _M["precision"] == "fp16":
        x = x.half()

    salida = modelo.get_intermediate_layers(
        x, n=1, reshape=True, return_class_token=True,
        return_extra_tokens=False, norm=True)
    parches, cls = salida[0]              # (B,1024,16,16), (B,1024)

    if pooling == "cls":
        v = cls
    elif pooling == "mean_patches":
        v = parches.mean(dim=(2, 3))
    else:
        raise ValueError(f"pooling desconocido: {pooling}")
    return v.float().cpu().numpy()


def por_lotes(modelo, chips: np.ndarray, batch: int | None = None, **kw):
    """Recorre en lotes. La VRAM no es el limite: lote 128 usa ~1,2 GB de 6,9."""
    b = batch or _M["batch"]
    out = []
    for i in range(0, len(chips), b):
        out.append(vectorizar(modelo, chips[i:i + b], **kw))
        if (i // b) % 20 == 0:
            print(f"   {min(i + b, len(chips)):,}/{len(chips):,}", flush=True)
    return np.vstack(out)
