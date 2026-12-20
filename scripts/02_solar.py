"""
Paso 1b — Geometria solar de los dos vuelos, recuperada del propio dato.

No tenemos la hora de toma de ninguno de los dos. Se mide.

Procedimiento: se eligen ~10 verticales limpias y aisladas repartidas por la
ciudad -- un tanque, una torre, un edificio exento -- y sobre cada orto se mide
el vector que va de la base a la punta de su sombra. La direccion da el azimut
solar; con azimut + fecha + latitud queda determinada la hora; con la hora, la
elevacion. Y con la elevacion, la longitud de sombra de cualquier edificio da
su altura.

Esa altura es exactamente lo que se le iba a pedir al catastro de Cali, y es
lo que convierte el desplazamiento por relieve de obstaculo en correccion:

    d = r * h / H_vuelo

Sin argumentos imprime la geometria teorica de referencia. Con un CSV de
mediciones, resuelve la hora real.

    python scripts/02_solar.py                     # referencia teorica
    python scripts/02_solar.py mediciones.csv      # resolver desde sombras

CSV esperado:  fecha,vertical,dx_px,dy_px,largo_px,gsd_m
donde dx crece al este y dy crece al SUR (convencion de imagen).
"""
from __future__ import annotations

import statistics
import sys
from datetime import date, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from triaje.config import P                                     # noqa: E402
from triaje.solar import (altura_desde_sombra, azimut_de_sombra,  # noqa: E402
                          desplazamiento_relieve, hora_desde_azimut,
                          posicion)

FECHAS = {
    "pre": date(*(int(x) for x in P["ortos"]["pre"]["fecha"].split("-"))),
    "post": date(*(int(x) for x in P["ortos"]["post"]["fecha"].split("-"))),
}


def referencia() -> None:
    print("GEOMETRIA SOLAR TEORICA — Cali, 3.4372 N\n")
    print(f"  {'vuelo':<6}{'hora':<7}{'elev':>7}{'azimut':>9}{'sombra/altura':>15}")
    print("  " + "-" * 44)
    for clave, d in FECHAS.items():
        for hh in (8, 10, 12, 14, 16):
            p = posicion(datetime(d.year, d.month, d.day, hh, 0))
            print(f"  {clave:<6}{hh:02d}:00  {p.elevacion:6.1f}  {p.azimut:8.1f}  "
                  f"{p.sombra_por_altura:13.2f}")
        print()
    print("  Al mediodia las sombras caen a ~170 grados una de otra: en lados")
    print("  OPUESTOS de cada edificio. No es un desfase radiometrico que se")
    print("  normalice, es un intercambio geometrico de oclusion. Un pixel sirve")
    print("  solo si esta sin sombra en AMBAS fechas, y como los dos conjuntos")
    print("  son casi disjuntos, el costo del enmascaramiento se duplica.")


def resolver(csv: Path) -> None:
    import csv as _csv

    por_fecha: dict[str, list[dict]] = {}
    with csv.open(encoding="utf-8") as fh:
        for fila in _csv.DictReader(fh):
            por_fecha.setdefault(fila["fecha"], []).append(fila)

    for clave, filas in sorted(por_fecha.items()):
        d = FECHAS.get(clave)
        if d is None:
            print(f"\n[{clave}] no corresponde a ninguno de los dos vuelos")
            continue

        azimuts = [azimut_de_sombra(float(f["dx_px"]), float(f["dy_px"])) for f in filas]
        az = statistics.median(azimuts)
        disp = max(azimuts) - min(azimuts)

        t = hora_desde_azimut(az, d)
        p = posicion(t)

        print(f"\n[{clave}]  {d}   {len(filas)} verticales medidas")
        print(f"  azimut medido      {az:.1f} deg   (dispersion {disp:.1f})")
        print(f"  HORA DE TOMA       {t:%H:%M}")
        print(f"  elevacion solar    {p.elevacion:.1f} deg")
        print(f"  sombra / altura    {p.sombra_por_altura:.2f}")
        if disp > 8:
            print("  !! dispersion alta: revisar las verticales, alguna no esta a plomo")

        print("  alturas deducidas:")
        for f in filas:
            L = float(f["largo_px"]) * float(f.get("gsd_m", 0.10))
            h = altura_desde_sombra(L, p.elevacion)
            d500 = desplazamiento_relieve(h, 500)
            print(f"    {f['vertical'][:26]:<28} L {L:6.1f} m -> H {h:6.1f} m"
                  f"   ·  desplazamiento a 500 m del nadir: {d500:5.2f} m")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        resolver(Path(sys.argv[1]))
    else:
        referencia()
