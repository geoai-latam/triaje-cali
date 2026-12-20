"""
Rearma los mapas de los notebooks 10-15 con un grupo por paso, como "Triaje Cali".

  "Triaje Cali (flujo híbrido)"      capas h_* que deja 15_flujo_hibrido
  "Triaje Cali (herramientas Pro)"   capas de 10-14, con el 1 % superior de la sonda,
                                     GLR, MaxEnt y Forest para compararlos

Solo lee TriajePro.gdb, salvo dos capas de referencia (h_ref_etiquetados y
ref_etiquetados_pro) que escribe ahi mismo. TerremotoDRP.gdb no se toca.
El proyecto tiene que estar CERRADO en Pro (el .aprx se reescribe).

uso: python scripts/22_mapas_pro.py [ruta.aprx]
     (sin ruta: variable TRIAJE_APRX, o Documentos/ArcGIS/Projects/TerremotoDRP)
Los notebooks 14 y 15 llaman a herramientas() e hibrido() al final.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

import arcpy

_spec = importlib.util.spec_from_file_location("proyecto_pro", Path(__file__).with_name("14_proyecto_pro.py"))
pp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pp)

PRO = pp.APRX.parent / "TriajePro.gdb"
pp.GDB = PRO                                   # la muestra temporal de unico_grande va a TriajePro.gdb
t = pp.t

CLASES = {"top 0,1 %": ([215, 25, 28, 100], [120, 0, 0, 100]),
          "top 1 %": ([253, 141, 60, 100], [140, 60, 0, 100]),
          "top 5 %": ([254, 217, 118, 80], [150, 120, 0, 100]),
          "resto": ([200, 200, 200, 15], [160, 160, 160, 40])}
PRIORIDAD = {"1_alta": ([230, 0, 0, 0], [230, 0, 0, 100], 2),
             "2_media": ([255, 170, 0, 0], [255, 170, 0, 100], 1.2),
             "3_sin": ([0, 0, 0, 0], [255, 255, 255, 20], 0.4)}
REFERENCIA = {"Destruido": ([0, 0, 0, 100], [255, 255, 255, 100]),
              "Afectado": ([255, 255, 255, 100], [0, 0, 0, 100])}


def punto(rgb, tam):
    def f(lyr):
        s = lyr.symbology
        s.renderer.symbol.color = {"RGB": rgb}
        s.renderer.symbol.outlineColor = {"RGB": [0, 0, 0, 60]}
        s.renderer.symbol.size = tam
        lyr.symbology = s
    return f


def relleno(rgb, borde, ancho):
    def f(lyr):
        s = lyr.symbology
        s.renderer.symbol.color = {"RGB": rgb}
        s.renderer.symbol.outlineColor = {"RGB": borde}
        s.renderer.symbol.outlineWidth = ancho
        lyr.symbology = s
    return f


def con(consulta, estilo=None):
    def f(lyr):
        lyr.definitionQuery = consulta
        if estilo:
            estilo(lyr)
    return f


def referencia(origen, campo, destino):
    """Los 171 edificios etiquetados, como capa aparte (con 140 mil puntos arcpy no fija el campo)."""
    arcpy.analysis.Select(str(PRO / origen), str(PRO / destino), f"{campo} IN ('Destruido', 'Afectado')")
    if campo != "etiqueta":                   # huellas_pts trae tambien la etiqueta del flujo original
        arcpy.management.DeleteField(str(PRO / destino), "etiqueta")
        arcpy.management.AlterField(str(PRO / destino), campo, "etiqueta", "etiqueta")
    return str(PRO / destino)


def insumos(m, grupo, a_grupo, hueco):
    g = grupo("1 Imagen y huellas (Pro)")
    pre = a_grupo(g, pp.P["ortos"]["pre"]["url"], "Orto PRE 2022 (Alcaldia/IGAC)")
    a_grupo(g, pp.P["ortos"]["post"]["url"], "Orto POST 2026 (IGAC, 11 ago)")
    pre.visible = False


def comunes(m, grupo, a_grupo, hueco, celdas, calientes, recuadros, ref):
    """Pasos 6 a 9 y referencia, iguales en los dos mapas (se crean de abajo hacia arriba)."""
    g = grupo("6 Celdas calientes 250 m (Pro: Create Fishnet + binomial)")
    a_grupo(g, str(PRO / celdas), "Celdas evaluadas (10+ edificios)", hueco([255, 255, 255, 15], 0.4))
    a_grupo(g, str(PRO / calientes), "Celdas calientes (q < 0,05)", relleno([255, 85, 0, 8], [255, 85, 0, 100], 1.5))

    g = grupo("7-8 Recuadros 50 m y lectura LLM (Pro + ArcGIS Online)")
    a_grupo(g, str(PRO / recuadros), "Recuadros leidos por el LLM", lambda l: pp.unico(l, "prioridad", PRIORIDAD))

    g = grupo("9 Verificacion humana (Pro)")
    a_grupo(g, str(PRO / recuadros), "A verificar: prioridad alta", pp._verif(hueco))

    g = grupo("Referencia: reportes conocidos")
    a_grupo(g, ref, "Edificios reportados (Near, 18,1 m)", lambda l: pp.unico(l, "etiqueta", REFERENCIA))


def hibrido(aprx):
    m = pp._mapa_nuevo(aprx, "Triaje Cali (flujo híbrido)")
    grupo, a_grupo, hueco, unico_grande = pp._kit(m)
    ref = referencia("h_pts", "etiqueta", "h_ref_etiquetados")

    insumos(m, grupo, a_grupo, hueco)
    g = grupo("2-5 Puntaje de la sonda (Python de Pro)")
    hu = a_grupo(g, str(PRO / "h_huellas"), "Huellas por puntaje (fuera de pliegue)", unico_grande("clase", CLASES))
    hu.visible = False
    a_grupo(g, str(PRO / "h_pts"), "1 % superior: 1.403 edificios", con("top1 = 1", punto([253, 141, 60, 100], 5)))
    comunes(m, grupo, a_grupo, hueco, "h_celdas", "h_celdas_calientes", "h_recuadros_llm", ref)
    m.importBookmarks(str(pp.APRX.parent / "triaje_cali.bkmx"))
    t("mapa 'Triaje Cali (flujo híbrido)'")


def herramientas(aprx):
    m = pp._mapa_nuevo(aprx, "Triaje Cali (herramientas Pro)")
    grupo, a_grupo, hueco, unico_grande = pp._kit(m)
    ref = referencia("huellas_pts", "etq_pro", "ref_etiquetados_pro")

    insumos(m, grupo, a_grupo, hueco)
    s = arcpy.da.TableToNumPyArray(str(PRO / "huellas_pts"), ["s_oof", "s_glr", "s_maxent", "s_forest"])
    g = grupo("5 Puntaje: 1 % superior de cada modelo (validacion por bloques de 2 km)")
    modelos = [("s_forest", "Forest-based (Pro): AUC 0,672", [120, 120, 120, 100]),
               ("s_glr", "GLR binaria (Pro): AUC 0,800", [0, 112, 255, 100]),
               ("s_maxent", "MaxEnt (Pro): AUC 0,800", [170, 0, 255, 100]),
               ("s_oof", "Sonda (Python de Pro): AUC 0,809", [253, 141, 60, 100])]
    for campo, nombre, rgb in modelos:
        corte = float(np.percentile(s[campo], 99))
        lyr = a_grupo(g, str(PRO / "huellas_pts"), nombre, con(f"{campo} >= {corte!r}", punto(rgb, 5)))
        lyr.visible = campo == "s_oof"
    comunes(m, grupo, a_grupo, hueco, "celdas", "celdas_calientes", "recuadros_llm", ref)
    m.importBookmarks(str(pp.APRX.parent / "triaje_cali.bkmx"))
    t("mapa 'Triaje Cali (herramientas Pro)'")


if __name__ == "__main__":
    aprx = arcpy.mp.ArcGISProject(str(pp.APRX))
    hibrido(aprx)
    herramientas(aprx)
    aprx.save()
    t(f"guardado en {pp.APRX}")
