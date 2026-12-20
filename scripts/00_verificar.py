"""
Verificacion previa. Corre esto antes que nada.

Comprueba que las cuatro fuentes responden, que la GPU esta visible, que el
sello de la verdad de referencia sigue intacto, y que los parametros no se han
movido desde el ultimo hash registrado.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from triaje.config import P, RAIZ, hash_config, sello_intacto   # noqa: E402
from triaje.sources import Orto                                  # noqa: E402


def ok(cond: bool) -> str:
    return "OK   " if cond else "FALLA"


def main() -> int:
    fallos = 0
    print("=" * 66)
    print(f"  {P['proyecto']['nombre']}  ·  {P['proyecto']['evento']}")
    print("=" * 66)

    # --- parametros ---
    h = hash_config()
    print(f"\nparams.yaml  sha256 {h[:16]}...")
    reg = RAIZ / "outputs" / "params.sha256"
    if reg.exists():
        previo = reg.read_text(encoding="utf-8").strip()
        if previo != h:
            print("  !! LOS PARAMETROS CAMBIARON desde el ultimo registro.")
            print("     Si ya hubo barrido, la corrida ciega queda invalidada.")
            fallos += 1
        else:
            print("  sin cambios desde el registro")
    else:
        reg.write_text(h, encoding="utf-8")
        print("  registrado por primera vez")

    # --- sello ---
    intacto = sello_intacto()
    print(f"\nsello de la verdad          {ok(intacto)}")
    if not intacto:
        print("  !! los hashes no cuadran. NO continuar.")
        fallos += 1

    # --- ortos ---
    print("\nortoimagen")
    aoi = (P["aoi"]["xmin"], P["aoi"]["ymin"], P["aoi"]["xmax"], P["aoi"]["ymax"])
    cx = (aoi[0] + aoi[2]) / 2
    cy = (aoi[1] + aoi[3]) / 2
    prueba = (cx - 100, cy - 100, cx + 100, cy + 100)
    for clave in ("pre", "post"):
        o = Orto.cargar(clave)
        try:
            b = o.export(prueba, (500, 500))
            n = o.n_bloques()
            print(f"  {clave:<5} {o.fecha}  {len(b):>8,} B   {n:>5,} bloques   {ok(True)}")
        except Exception as e:                                   # noqa: BLE001
            print(f"  {clave:<5} {o.fecha}  {ok(False)}  {e}")
            fallos += 1

    # --- GPU ---
    print("\ncomputo")
    try:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            libre, total = torch.cuda.mem_get_info()
            print(f"  {p.name}")
            print(f"  VRAM {libre/1024**3:.1f} / {total/1024**3:.1f} GB libres"
                  f"   ·  torch {torch.__version__}   {ok(True)}")
        else:
            print(f"  CUDA no visible  {ok(False)}")
            fallos += 1
    except ImportError:
        print(f"  torch no instalado  {ok(False)}")
        fallos += 1

    # --- modulo de IA de ArcGIS (solo hace falta en el paso 6) ---
    print("\nmodulo de IA")
    try:
        from arcgis.gis import GIS
        gis = GIS("pro")
        tiene = "aiUtilityServices" in gis.properties.helperServices
        print(f"  aiUtilityServices presente   {ok(tiene)}")
        if not tiene:
            print("     faltan los dos interruptores: activar IA en la organizacion")
            print("     Y desactivar el bloqueo de funciones en beta")
    except Exception as e:                                       # noqa: BLE001
        print(f"  no verificable ahora ({type(e).__name__}) — solo hace falta en el paso 6")

    print("\n" + "=" * 66)
    print("  LISTO PARA ARRANCAR" if not fallos else f"  {fallos} FALLO(S) — resolver antes de seguir")
    print("=" * 66)
    return fallos


if __name__ == "__main__":
    raise SystemExit(main())
