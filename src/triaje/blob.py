"""
Escritura y lectura del BLOB de embeddings en el formato de ArcGIS.

El contrato de Esri es de FORMATO, no de procedencia. Ninguna de las cuatro
herramientas del toolset tiene parametro de modelo, origen o linaje: no hay
donde comprobar quien genero los vectores. Un feature class escrito aqui es
indistinguible de uno producido por Generate Embeddings Using AI Models.

De la documentacion, literal:

    "Embeddings are stored as contiguous little-endian IEEE-754 32-bit
     floating-point (Float32) values with no headers, delimiters, or metadata.
     Each element occupies exactly 4 bytes."

Reglas de reconocimiento:
  - el campo debe llamarse exactamente `Embedding` y ser de tipo BLOB
  - file, mobile o enterprise geodatabase; shapefile y GeoPackage NO sirven
  - Merge Embeddings salta registros de dimension distinta y avisa
  - Extract Embedding To Fields falla y reporta el ObjectID si hay desajuste

Esto es lo que permite correr DINOv3 en PyTorch directo -- un vector por
edificio en vez de los 256 por tesela que emite la herramienta -- y aun asi
usar Merge, Find Similar y Extract de Pro aguas abajo.
"""
from __future__ import annotations

import numpy as np

DTYPE = "<f4"          # float32 little-endian, contiguo, sin cabecera
CAMPO = "Embedding"    # nombre obligatorio: Merge y Find Similar no lo exponen


def a_blob(v) -> bytes:
    """Vector -> bytes en el formato exacto que espera ArcGIS."""
    a = np.asarray(v, dtype=DTYPE, order="C").ravel()
    if a.ndim != 1 or a.size == 0:
        raise ValueError("el embedding debe ser un vector 1-D no vacio")
    if not np.isfinite(a).all():
        raise ValueError("hay NaN o inf en el embedding")
    return a.tobytes()


def de_blob(b: bytes, dim: int | None = None) -> np.ndarray:
    """bytes -> vector. Verifica que el tamano sea multiplo de 4."""
    if len(b) % 4:
        raise ValueError(f"payload de {len(b)} bytes: no es multiplo de 4")
    a = np.frombuffer(b, dtype=DTYPE)
    if dim is not None and a.size != dim:
        raise ValueError(f"dimension {a.size}, se esperaba {dim}")
    return a


def crear_fc(gdb: str, nombre: str, sr: int = 9377, geom: str = "POLYGON",
             campos_extra: list[tuple[str, str, int]] | None = None) -> str:
    """
    Crea el feature class con el campo BLOB. Requiere arcpy.

    campos_extra: lista de (nombre, tipo, longitud), p. ej. ("oid_src","TEXT",64)
    """
    import arcpy

    arcpy.env.overwriteOutput = True
    fc = arcpy.management.CreateFeatureclass(
        gdb, nombre, geom, spatial_reference=arcpy.SpatialReference(sr))[0]
    arcpy.management.AddField(fc, CAMPO, "BLOB")
    for nom, tipo, largo in (campos_extra or []):
        arcpy.management.AddField(fc, nom, tipo, field_length=largo)
    return fc


def escribir(fc: str, filas, campos_extra: list[str] | None = None,
             lote: int = 5000) -> int:
    """
    Inserta (geometria, vector, *extras) en el feature class.

    `filas` rinde tuplas (arcpy.Geometry, np.ndarray, *valores_extra).
    Devuelve el numero de registros escritos.
    """
    import arcpy

    campos = ["SHAPE@", CAMPO] + list(campos_extra or [])
    n = 0
    with arcpy.da.InsertCursor(fc, campos) as cur:
        for fila in filas:
            geom, vec, *extra = fila
            cur.insertRow([geom, a_blob(vec), *extra])
            n += 1
            if n % lote == 0:
                print(f"   {n:,} escritos", flush=True)
    return n


def leer(fc: str, dim: int | None = None, campos_extra: list[str] | None = None):
    """
    Saca la matriz de embeddings del feature class.

    Devuelve (matriz [N, D], lista de tuplas con los campos extra).
    La otra puerta a numpy sin pasar por aqui es np.frombuffer sobre el BLOB.
    """
    import arcpy

    campos = [CAMPO] + list(campos_extra or [])
    vecs, extras = [], []
    with arcpy.da.SearchCursor(fc, campos) as cur:
        for fila in cur:
            b = fila[0]
            if b is None:                 # Merge deja null si no hubo solape
                continue
            vecs.append(de_blob(b.tobytes() if hasattr(b, "tobytes") else bytes(b), dim))
            extras.append(tuple(fila[1:]))
    return np.vstack(vecs), extras


def coseno(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Distancia coseno fila a fila entre dos matrices alineadas.

    Antes de llamar a esto hay que VERIFICAR que los centroides coinciden
    entre fechas. Si no coinciden, todo lo que sigue es ruido bien formateado.
    """
    if A.shape != B.shape:
        raise ValueError(f"formas distintas: {A.shape} vs {B.shape}")
    a = A / np.linalg.norm(A, axis=1, keepdims=True)
    b = B / np.linalg.norm(B, axis=1, keepdims=True)
    return 1.0 - np.sum(a * b, axis=1)
