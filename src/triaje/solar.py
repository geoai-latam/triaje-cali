"""
Geometria solar de Cali, y su recuperacion desde el propio dato.

No tenemos la hora de toma de ninguno de los dos vuelos. Se recupera midiendo
el vector de sombra de una vertical limpia: la direccion da el azimut, y con
azimut + fecha + latitud queda determinada la hora, y con ella la elevacion.

Y una vez conocida la elevacion, la longitud de sombra de cualquier edificio
da su altura -- que es lo que vuelve calculable el desplazamiento por relieve.

Contexto medido para Cali (lat 3.4372 N, lon -76.5225, UTC-5):

    fecha         mediodia        azimut        sombra/altura
    2022-11-30    elev 64,8 deg   182,8 (sur)   0,47
    2026-08-11    elev 78,0 deg    13,2 (norte) 0,21

Las sombras caen a ~170 grados una de otra: en lados opuestos de cada edificio.
No es un desfase radiometrico, es un intercambio geometrico de oclusion.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta

LAT_CALI = 3.4372
LON_CALI = -76.5225
TZ_CALI = -5


@dataclass(frozen=True)
class PosicionSolar:
    elevacion: float          # grados sobre el horizonte
    azimut: float             # grados desde el norte, sentido horario
    sombra_por_altura: float  # cot(elevacion): longitud de sombra / altura


def posicion(cuando: datetime, lat: float = LAT_CALI, lon: float = LON_CALI,
             tz: int = TZ_CALI) -> PosicionSolar:
    """Posicion solar por el algoritmo NOAA simplificado."""
    dia = cuando.timetuple().tm_yday
    hora_dec = cuando.hour + cuando.minute / 60 + cuando.second / 3600

    gamma = 2 * math.pi / 365 * (dia - 1 + (hora_dec - 12) / 24)

    eqtime = 229.18 * (
        0.000075 + 0.001868 * math.cos(gamma) - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2 * gamma) - 0.040849 * math.sin(2 * gamma)
    )
    decl = (
        0.006918 - 0.399912 * math.cos(gamma) + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2 * gamma) + 0.000907 * math.sin(2 * gamma)
        - 0.002697 * math.cos(3 * gamma) + 0.00148 * math.sin(3 * gamma)
    )

    offset = eqtime + 4 * lon - 60 * tz
    tst = hora_dec * 60 + offset
    ha = math.radians(tst / 4 - 180)

    la = math.radians(lat)
    cos_z = math.sin(la) * math.sin(decl) + math.cos(la) * math.cos(decl) * math.cos(ha)
    cos_z = max(-1.0, min(1.0, cos_z))
    z = math.acos(cos_z)
    elev = 90 - math.degrees(z)

    den = math.sin(z) * math.cos(la)
    if abs(den) < 1e-9:
        az = 180.0
    else:
        cos_az = (math.sin(decl) - math.sin(la) * cos_z) / den
        cos_az = max(-1.0, min(1.0, cos_az))
        az = math.degrees(math.acos(cos_az))
        if ha > 0:
            az = 360 - az

    cot = math.inf if elev <= 0 else 1 / math.tan(math.radians(elev))
    return PosicionSolar(elevacion=elev, azimut=az, sombra_por_altura=cot)


def hora_desde_azimut(azimut_medido: float, dia: date, lat: float = LAT_CALI,
                      lon: float = LON_CALI, tz: int = TZ_CALI,
                      desde: str = "06:00", hasta: str = "18:00",
                      tolerancia: float = 12.0) -> datetime:
    """
    Invierte el azimut medido en la imagen para recuperar la hora de toma.

    `azimut_medido` es la direccion HACIA EL SOL, es decir la opuesta a la que
    apunta la sombra: si la sombra se proyecta hacia el norte (0 deg), el sol
    estaba al sur (180 deg).

    Barrido de un minuto sobre la ventana diurna; devuelve el instante cuyo
    azimut mas se acerca al medido.
    """
    h0, m0 = (int(x) for x in desde.split(":"))
    h1, m1 = (int(x) for x in hasta.split(":"))
    t = datetime(dia.year, dia.month, dia.day, h0, m0)
    fin = datetime(dia.year, dia.month, dia.day, h1, m1)

    mejor, mejor_err = t, 1e9
    while t <= fin:
        p = posicion(t, lat, lon, tz)
        if p.elevacion > 0:
            err = abs((p.azimut - azimut_medido + 180) % 360 - 180)
            if err < mejor_err:
                mejor, mejor_err = t, err
        t += timedelta(minutes=1)

    # Si ningun instante del dia produce ese azimut, el valor medido es
    # imposible y devolver el borde de la ventana seria disfrazar un fallo
    # de respuesta plausible. Paso exactamente eso en el primer intento de
    # medicion: devolvia 06:01 para azimuts que en esa fecha no existen.
    if mejor_err > tolerancia:
        raise AzimutImposible(
            f"azimut {azimut_medido:.1f} deg no es alcanzable el {dia}: "
            f"el mas cercano dista {mejor_err:.1f} deg. Rango del dia: "
            f"{rango_azimut(dia, lat, lon, tz)}")
    return mejor


class AzimutImposible(ValueError):
    """El azimut medido no ocurre en esa fecha y latitud."""


def rango_azimut(dia: date, lat: float = LAT_CALI, lon: float = LON_CALI,
                 tz: int = TZ_CALI, desde: str = "06:00", hasta: str = "18:00") -> str:
    """Azimuts alcanzables durante el dia. Acota lo que una medicion puede dar."""
    h0, m0 = (int(x) for x in desde.split(":"))
    h1, m1 = (int(x) for x in hasta.split(":"))
    t = datetime(dia.year, dia.month, dia.day, h0, m0)
    fin = datetime(dia.year, dia.month, dia.day, h1, m1)
    az = []
    while t <= fin:
        p = posicion(t, lat, lon, tz)
        if p.elevacion > 5:
            az.append(p.azimut)
        t += timedelta(minutes=10)
    if not az:
        return "(sin sol)"
    return f"{min(az):.0f}-{max(az):.0f} deg"


def azimut_de_sombra(dx: float, dy: float) -> float:
    """
    Azimut HACIA EL SOL a partir del vector de sombra medido en pixeles.

    dx crece al este, dy crece al SUR (convencion de imagen). El vector va de
    la base de la vertical a la punta de su sombra.
    """
    az_sombra = math.degrees(math.atan2(dx, -dy)) % 360
    return (az_sombra + 180) % 360


def altura_desde_sombra(longitud_sombra_m: float, elevacion_deg: float) -> float:
    """H = L * tan(elevacion). La medicion que sustituye al catastro."""
    return longitud_sombra_m * math.tan(math.radians(elevacion_deg))


def desplazamiento_relieve(altura_m: float, radial_m: float,
                           altura_vuelo_m: float = 2000.0) -> float:
    """
    d = r * h / H  -- desplazamiento aparente del techo respecto a su base.

    Con altura de vuelo ~2000 m (tipica para 10 cm con camara de gran formato),
    un edificio de 30 m a 500 m del nadir se desplaza 7,5 m. Esa es la razon
    de que la correlacion de fase saliera incoherente en el centro.
    """
    return radial_m * altura_m / altura_vuelo_m


def fraccion_valida_bitemporal(s1: float, s2: float) -> float:
    """
    Fraccion de pixeles utilizables cuando las sombras caen en lados opuestos.

    Un pixel sirve solo si esta sin sombra en AMBAS fechas. Como los dos
    conjuntos son casi disjuntos, la fraccion valida se aproxima por
    1 - s1 - s2, no por 1 - max(s1, s2): el costo del enmascaramiento
    practicamente se duplica.
    """
    return max(0.0, 1.0 - s1 - s2)


if __name__ == "__main__":
    for d, etiqueta in ((date(2022, 11, 30), "PRE "), (date(2026, 8, 11), "POST")):
        print(f"\n{etiqueta}  {d}")
        for hh in (9, 12, 14):
            p = posicion(datetime(d.year, d.month, d.day, hh, 0))
            print(f"   {hh:02d}:00  elev {p.elevacion:5.1f}  az {p.azimut:6.1f}  "
                  f"sombra/altura {p.sombra_por_altura:.2f}")
