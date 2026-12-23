# Triaje de Cali: dónde mirar primero después de un sismo

El 10 de agosto de 2026 un sismo de magnitud 7,4 con epicentro en San José del Palmar (Chocó) sacudió
Santiago de Cali y Buenaventura. Un día después, el IGAC voló la ciudad a 10 cm por píxel y publicó la imagen.
Este repositorio toma esa imagen y responde una pregunta práctica: **¿a qué manzanas y a qué edificios mando
primero a alguien a mirar?**

**[Lee la historia](https://geoai-latam.github.io/triaje-cali/demo/historia.html)**: diez pasos sobre las ortofotos del IGAC, de los 140.292 techos al recuadro que una persona revisa, con lo que el método no ve.

**[Abre el visor](https://geoai-latam.github.io/triaje-cali/demo/)**: la imagen de antes y la de después lado a lado, las celdas calientes y los recuadros
que el modelo marcó, y un recorrido para verificar uno por uno los de prioridad alta y descargar lo que marcaste.

![El visor: a la izquierda la imagen de 2022, a la derecha la del 11 de agosto, con un recuadro de prioridad alta sobre un edificio colapsado](docs/visor.png)

## Qué hace

1. **Lee cada techo** de la imagen posterior con DINOv3 (ViT-L, pesos satelitales) y una sonda lineal: 140.292
   edificios en Cali.
2. **Zonifica** en celdas de 250 m y marca las que tienen más edificios con puntaje alto de lo que daría el azar
   (binomial con corrección de Benjamini-Hochberg al 5 %): 91 celdas, 5,7 km².
3. **Mira de cerca** dentro de esas celdas con un modelo de lenguaje, en recuadros de 50 m, y separa colapso,
   colapso parcial y escombros: 46 recuadros de prioridad alta en Cali.
4. **Deja la decisión a una persona**: cada recuadro se verifica y lo verificado reentrena el modelo.

Medido contra la verdad de referencia (sellada antes de mirar, ver `data/SELLADO/LEEME.txt` tras descargarla):

| | Cali | Buenaventura |
|---|---|---|
| Edificios leídos | 140.292 | 19.474 |
| AUC para destruidos, validación por bloques de 2 km | **0,809** | **0,685** con el modelo de Cali, sin etiquetas locales |
| Destruidos en el 1 % de puntaje más alto | 7 de 20 | 11 de 164 (7 veces el azar) |
| Recuadros de prioridad alta | 46 | 242 |
| Acierto de la prioridad alta | ~50 % (7 de 15 en una revisión de control hecha por una IA; sin medir por personas) | sin medir: **ayúdanos a medirlo con el visor** |

## Lo que no promete

A la intensidad que vivió Cali, el 93-94 % del daño son grados EMS-98 D1-D2 (fisuras, muros agrietados) que la
vista cenital no resuelve. Un conteo basado en imagen ve más o menos **uno de cada 120 a 170** edificios
realmente dañados. Eso no es un defecto del método: es la física del problema. Lo que sí hace, en 226 km² y en
media hora de GPU, es encontrar los que se cayeron y decir con precisión qué se está perdiendo.

Las cifras, las decisiones con su porqué, las trampas y los errores que cometimos en el camino están en
**[METODO.md](METODO.md)**. Es lo más útil del repositorio si lo quieres repetir en otra ciudad.

## Cómo correrlo

**Requisitos:** ArcGIS Pro 3.x con las [bibliotecas de aprendizaje profundo](https://github.com/Esri/deep-learning-frameworks)
instaladas (así su Python trae torch con CUDA, además de numpy, duckdb, geopandas, arcpy y arcgis), una GPU NVIDIA
con 8 GB y unos 20 GB de disco. `scripts/00_verificar.py` dice qué falta. Sin Pro funciona todo menos los pasos que escriben a geodatabase
y la lectura con `arcgis.ai`; para eso está `requirements.txt`.

```bash
git clone https://github.com/geoai-latam/triaje-cali
cd triaje-cali
PY="C:/Program Files/ArcGIS/Pro/bin/Python/envs/arcgispro-py3/python.exe"

"$PY" scripts/00b_referencia.py   # baja la verdad de referencia del IGAC y la sella
"$PY" scripts/00_verificar.py     # fuentes vivas, GPU, sello y parámetros
"$PY" scripts/01_huellas.py       # huellas de Overture sobre el área
"$PY" scripts/03_extraer.py       # bloques y un recorte por edificio
"$PY" scripts/09_barrido.py       # embeddings de las dos fechas (~30 min de GPU cada una)
"$PY" scripts/10_ranking.py       # puntaje por edificio
"$PY" scripts/11_zonas.py         # celdas calientes
"$PY" scripts/13_cuadricula.py    # lectura con modelo de lenguaje en recuadros de 50 m
```

Los notebooks de `notebooks/` cuentan el mismo flujo paso a paso: del 00 al 07 en Python, del 10 al 15 con las
herramientas nativas de Pro (el 15 encadena todo y reproduce las cifras). Para otra ciudad: cambia URL, área y
huellas al inicio de `scripts/20_ciudad.py` y sigue `METODO.md`, «Cómo retomar».

Para ver el visor en tu computador: `cd demo && python -m http.server` y abre `http://localhost:8000`.

## Cómo ayudar

- **Verifica recuadros** en el visor y comparte el GeoJSON que descargas (abre un issue y adjúntalo). Con unas
  decenas de verificaciones en Buenaventura medimos por primera vez qué tan buena es su prioridad alta.
- **Pruébalo en otro sismo** u otro tipo de imagen (satélite comercial de 30-50 cm). Es lo que más falta.
- Las mejoras con evidencia que no alcanzamos a probar están en `METODO.md`, «Mejoras con evidencia».

## Datos y licencias

Código: **Apache-2.0** (`LICENSE`). Resultados que vienen en el repositorio: **ODbL 1.0**, porque se calculan sobre
huellas de Overture y de Microsoft (`LICENSE-DATA.md`). Las ortofotos son del **IGAC** y se piden en vivo a sus
servicios; no viajan con el código. El detalle de cada insumo está en **[DATOS.md](DATOS.md)**.

Un proyecto de [GeoAI LATAM](https://geoailatam.terrnova.com).
