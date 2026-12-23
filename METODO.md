# Método, cifras y trampas

Este es el cuaderno de bitácora del proyecto: las cifras medidas, las decisiones con su porqué, las trampas que costaron horas y los errores propios. Se publica tal cual porque es lo que más le sirve a quien quiera repetirlo en otra ciudad.

Última actualización: **18 de octubre de 2026**

---

## Dónde quedó

**La metodología completa corre en Cali y se replicó en Buenaventura.** Flujo:
priorizar (sonda post-only) → zonificar (celdas 250 m, binomial + BH 5 %) →
leer con LLM en cuadrícula de 50 m → verificación humana → reentrenar. Todo
cargado en el proyecto de Pro `TerremotoDRP`: mapas «Triaje Cali» y «Triaje
Buenaventura» (`scripts/14_proyecto_pro.py`), «Triaje Cali (flujo híbrido)» y
«Triaje Cali (herramientas Pro)» (`scripts/22_mapas_pro.py`).

**Flujo recomendado: híbrido** (decidido el 15 oct tras rehacer cada paso con
herramientas nativas de Pro, notebooks 10–14; el 15 lo encadena y reproduce
todas las cifras). Pro para lo geográfico (imagen, *Near*, *Create Fishnet*,
verificación); Python de Pro para embeddings, sonda y lienzos en lote.
Los 14 notebooks están en `notebooks/` (copia; los originales viven en
`TerremotoDRP/notebooks/` y se corren desde ahí).

| | Cali | Buenaventura |
|---|---|---|
| Edificios con embedding | 140.292 | 19.474 |
| Destruidos de referencia sobre huella | 20 | 164 |
| AUC destruidos, CV espacial | **0,809** (bloques 2 km) | **0,685** con el modelo de Cali, cero etiquetas locales |
| Destruidos en el 1 % superior | 7/20 | 11/164 (7× el azar) |
| Celdas calientes | 91 (5,7 km², 8/20 destruidos) | 11 con 5 colapsos (3 % edif., 17 % destruidos) |
| Recuadros leídos por el LLM | 2.275 | 728 |
| Prioridad alta a verificar | 46 | 242 |
| Precisión de la prioridad alta | ~50 % (7 de 15 revisados a ojo por una IA, Claude) | sin medir |

**Pendiente inmediato:** verificar a mano los 242 recuadros de prioridad alta
de Buenaventura; el LLM solo no filtra (marca el 66 % de los recuadros sin
etiqueta).

---

## Los números que hay que citar

### Del propio dato

| Medición | Valor |
|---|---|
| Separación entre fechas (embeddings) | 1,78 |
| **Coseno bitemporal, AUC** | **0,410 — peor que el azar** |
| Post-only, sonda lineal con CV | AUC 0,855 · recall@1 % 40 % |
| Pre-only, recall@1 % | 5 % (contra 30 % de post-only) |
| Afectado, recall@1 % | 6–10 % — no se ven desde arriba |
| Sombra: 2022 / 2026 / unión | 19,8 % / 8,4 % / 26,3 % |
| Huellas que encierran un solo techo | 34 % |
| Huellas sin techo en 2026 (NDVI) | 8 % |
| CV aleatoria → CV por bloques de 2 km, AUC destruidos | 0,881 → 0,809 (inflación moderada) |
| LLM por edificio, top-30 sin reportar del ranking | 6/30 con colapso (**~20 %**, no el 50–60 % estimado a ojo) |
| LLM por edificio, destruidos conocidos marcados | 9/20 — la etiqueta es una dirección, el escombro está a ~20 m |
| LLM en cuadrícula 50 m, Cali | marca 3,5–5× más los recuadros con daño reportado |
| Prioridad alta (daño + HIGH), revisión de control | ~50 % daño real |

### Replicabilidad (sesiones 13–14 oct)

| Medición | Valor |
|---|---|
| ShakeMap v1–v6 (24 min–24 h): destruidos en el 25 % con más PSA | 1–2/20 — **no ubica daño dentro de la ciudad** |
| ShakeMap v9+ (28 días) | 15/20, pero llega tarde |
| DYFI celdas 1 km | cubre 1/20 destruidos |
| Curva de aprendizaje Cali: 5 colapsos | AUC 0,80, 17 % destr. en el 1 % |
| 8 colapsos / 10 reportes cualesquiera / 40 reportes | 0,82 / 0,69 / 0,86 |
| Semilla solo-LLM (40 celdas) | 5/20 fuera de semilla, AUC 0,795, frágil (depende de 3 recuadros) |
| Buenaventura, modelo de Cali sin etiquetas locales | AUC 0,685 · 11/164 en el 1 % |
| Buenaventura, 5 / 20 / 50 colapsos locales | 0,653 / 0,725 / 0,762 — hacen falta ~20 para superar a Cali |
| Buenaventura, daño HIGH en celdas calientes vs azar | 45 % vs 12 % (3,7×) |
| Buenaventura, recuadros HIGH sin ningún registro | 187 |

### Herramientas nativas de Pro frente al flujo original (notebooks 10–14, 15 oct)

| Paso | Herramienta de Pro | Resultado |
|---|---|---|
| Etiquetas | *Near* desde el promedio de vértices | 171/171 iguales; desde el centroide solo 9/20 destruidos coinciden |
| Celdas | *Create Fishnet* + binomial en *Calculate Field* | 91/91 iguales; *Generate Tessellation* corre la rejilla 125 m |
| Celdas, alternativas | Gi* y Optimized Hot Spot | marcan mucha más área que la binomial |
| Embeddings | herramienta de Pro | recorre toda la imagen, sin máscara ni CLS: 70–200 h para Cali |
| Puntaje (5 pliegues, bloques 2 km) | sonda 1.024 / sonda PCA 128 | 0,809 · 7/20 (< 1 min) / 0,782 · 7/20 |
| | GLR / MaxEnt / Forest (PCA 128) | 0,800 · 7/20 (67 min) / 0,800 · 8/20 (17 min) / 0,672 · 1/20 |
| Lienzos | layout de dos marcos | ~2 s por lienzo (~1 h) frente a ~9 min en Python |

Si se quiere todo en Pro, la alternativa a la sonda es MaxEnt.

**Regla operativa:** aplicar el modelo traído (otra ciudad / sismo anterior)
desde la primera imagen post; reentrenar con cada lote verificado; el modelo
local supera al traído con ~5 colapsos en Cali y ~20 en daño difuso.

### Del contexto, para enmarcar

- **40 % de recall es el número humano.** Haití 2010 con analistas del Banco
  Mundial sobre 15 cm: 30–47 %. Turquía 2023, interpretación experta contra
  1,71 M de edificios inspeccionados: 38–43 %.
- **Copernicus declara 60 % de exactitud temática** en sus propios mapas, y
  solo resuelve 2 de los 5 grados EMS-98.
- Los 36 productos de Copernicus para Turquía llevan
  `det_method = "Photo-interpretation"`. Cero componente automático.
- **93 % del daño es D1–D2**, invisible desde vista cenital. Física, no método.
- La precisión es donde falla todo el campo: en Gölcük, con LiDAR y catastro,
  61 de 203 edificios intactos fueron marcados como colapsados.

### Sobre la verdad de referencia

**Los 338 registros NO son fotointerpretación ni un censo.** Son una red de
reportes transcrita a mano: 95 % con dirección postal, cinco grafías distintas
de "Vivienda Familiar", 288 barrios con uno o dos registros cada uno. Cubren
cerca del **4 % del daño real** (análogo de Iquique: ~8.000 dañados).

Medir contra ellos responde *"¿el detector encuentra lo que alguien reportó?"*,
no *"¿encuentra el daño?"*. Hay que decirlo.

---

## Lo que queda pendiente

### Hecho desde la versión anterior

- Lectura con `analyze_image`: por edificio (`12_lectura.py`) y en cuadrícula
  de 50 m sobre celdas calientes (`13_cuadricula.py`, versión v60).
- Validación cruzada con bloques espaciales (`11_zonas.py`): 0,881 → 0,809.
- Proyecto de Pro con un grupo por paso (`14_proyecto_pro.py`).
- Semilla sin reportes y curva de aprendizaje (`15_semilla.py`, `16_bootstrap.py`).
- Réplica en Buenaventura (`20_ciudad.py`, `21_evaluar_ciudad.py`).

### Inmediato — cierra el entregable

1. **Verificación humana** de la prioridad alta: 46 recuadros en Cali, 242 en
   Buenaventura (campo `verif` en Pro). Sustituye la revisión a ojo por un
   conteo defendible de precisión.
2. **Reentrenar** con lo verificado más negativas difíciles (obra nueva, techo
   rehecho, demolición) y recalcular celdas.
3. **Visor de swipe** con la capa de candidatos encima. Ruta de cero créditos:
   pirámide XYZ en almacenamiento estático, añadida a un web map como *Tile
   layer* por URL.

### Importante — puede cambiar la cifra que se reporta

4. **Otro sismo y otro tipo de imagen.** Buenaventura es del mismo evento y
   productor (IGAC, 10 cm). Falta probar satélite comercial (30–50 cm).

### Mejoras con evidencia, estimadas en 3–8 puntos de AUC

5. **Agrupar por máscara de huella** con mín/máx/media/desviación en vez del
   CLS del chip cuadrado. Es la receta literal de HASTE.
6. **Concatenar las últimas cuatro capas** (Head2Toe: +9,3 pts sobre sonda
   lineal, +2,2 sobre afinado completo).
7. **Probar el backbone web LVD-1689M** en vez del satelital SAT-493M. A 10 cm
   un montón de escombros se parece más a una foto natural que a una escena de
   satélite, y DINOv3 web supera a los fundacionales de teledetección en 5 de
   6 tareas de GEO-Bench.
8. **Realinear huellas contra la ortoimagen.** Desplazamiento medio publicado
   75 px, IoU 0,65, no uniforme. Alineado vs no alineado: 0,554 vs 0,524.
9. **Añadir los cinco rasgos de textura fuertes** de Liu 2023 — homogeneidad,
   energía, entropía local, desviación estándar local, gradiente Sobel. Son
   ortogonales a los embeddings y, a diferencia de un vector de 1.024
   dimensiones, **explicables ante una institución**.

### Lo que NO hay que hacer, y por qué

- **No afinar el backbone.** HASTE mide congelado 0,84 vs afinado 0,77 con el
  mismo presupuesto de etiquetas. La ficha de DINOv3 dice que afinar es
  *"último recurso"*. Serían 304 M de parámetros con 171 etiquetas.
- **No segmentar.** BRIGHT con 384.596 edificios etiquetados deja la clase
  intermedia en IoU 40 %; entre eventos, el mejor de 46 equipos sacó 0,182 mAP
  contra 0,513 en dominio.
- **No usar SAM con prompts de escombros como detector.** No existe ni un
  trabajo publicado con cifras, y SAM segmenta regiones pero no las etiqueta.
  Sí sirve para realinear huellas.
- **No perseguir el recall.** El problema del campo entero es la precisión.
- **No prometer grado por edificio.** Ninguna técnica publicada lo entrega con
  precisión aceptable, ni con LiDAR.
- **No creer los titulares del 86–92 %** de la literatura clásica: vienen de
  dos escenas escogidas a mano, exigen huellas SIG previas y ajustan el umbral
  sobre el propio conjunto de prueba.

---

## Decisiones abiertas

**El radio de acierto.** Congelado en 18,1 m, derivado de la semidiagonal del
chip. Pero la mediana de distancia entre punto de verdad y huella es 17,5 m,
así que captura la mitad de los destruidos; a 30 m serían 29 de 39. La causa es
que la verdad marca **direcciones**, no centros de cubierta. No se ha tocado:
cambiarlo sabiendo que mejora el resultado sería ajustar el método a la
respuesta. Requiere decisión explícita y documentada.

**Los 8,1 % de huellas perdidas en costuras de bloque.** Se aceptó: la pérdida
sigue una rejilla regular, luego es arbitraria respecto al daño. Recuperarla
exige una segunda rejilla desplazada, 87 min y 8 GB.

**Los documentos publicados están desactualizados.** Tanto el metodológico como
el plan de arranque son anteriores a los resultados de la Fase 2 y 3. Hay que
rehacerlos con los números finales.

---

## Trampas verificadas — no volver a tropezar

- `arcpy.ai` **no existe**, es `arcgis.ai`. La ficha del ejemplo de Esri está
  equivocada; su propio código hace lo contrario de lo que dice.
- Leer `response.results[i].value`. El `response.value` de la documentación no
  existe en la clase.
- `analyze_image` exige la imagen como data URI
  (`data:image/jpeg;base64,...`); el base64 pelado da 400.
- Con 140 mil huellas arcpy no deja fijar `renderer.fields`: se aplica desde
  una `.lyrx` plantilla. Pro debe estar cerrado al correr `14_proyecto_pro.py`.
- El módulo de Python **no trae reintento**: backoff propio, detectando el 429
  por texto porque el status no se preserva.
- Nunca `Find Similar` entre fechas: acepta la segunda capa y usa **solo su
  geometría**. Corre sin error y compara una fecha contra sí misma.
- `Merge Embeddings` **promedia**. Aplicado a dos fechas destruye la señal.
- El campo BLOB debe llamarse `Embedding`, en file/mobile/enterprise GDB.
- `untie_global_and_local_cls_norm` **no se pasa**: el wrapper de Meta lo
  deriva del hash en el nombre del `.pth`.
- `rasterio._warp` no carga su DLL en el entorno de Pro. Usar `pyproj`.
- *Near* desde el **centroide** del registro cambia la asignación (9/20
  destruidos); el método usa el promedio de vértices.
- GLR de Pro con los 1.024 campos no termina: hace falta PCA (128). En Forest,
  el campo de la clase 1 es el de alias «Probability: 1».
- **`git add -A` sin gitignore de temporales**: duckdb dejó 21,6 GB en `.tmp/`
  dentro del repo y cada commit intentaba indexarlos. Eso, y no otra cosa,
  causaba las muertes por memoria.

---

## Errores propios cometidos en el camino

Anotados porque cada uno costó horas y el patrón se repite.

1. **Afirmé que Overture traza techos** mirando seis edificios institucionales.
   Medido: solo el 34 % encierra un techo.
2. **Afirmé que Overture apenas cubría en baja densidad**, por un render donde
   una capa tapaba a la otra. Artefacto de orden de dibujo.
3. **Dije que ningún dato público permitía el análisis.** El par vive en el
   ImageServer del IGAC; solo había mirado OpenAerialMap.
4. **Dije que no había daño evidente** tras mirar seis sitios equivocados.
5. **Probé la representación con distancia al centroide** en vez de un
   clasificador entrenado. Con la sonda correcta, 0,739 → 0,855.
6. **Usé AUC en un problema de triaje** y concluí que casi todo era
   vulnerabilidad. Por recall@1 % la diferencia es de seis veces.
7. **Cité Yang 2021 como prueba de que faltaba método.** Su test son 45
   edificios; el "84 vs 89 %" es un edificio de diferencia.
8. **Proyecté 4–10 % de precisión** en la cabeza de la lista, y luego 50–60 %
   a ojo sobre 11 candidatos. Leído con el LLM sobre 30: ~20 %.
9. **Usé el ShakeMap final para acotar la búsqueda** (15/20). Ese ShakeMap
   aparece a los 28 días; las versiones de las primeras 24 h dan 1–2/20.

El patrón: **lo que no falla ruidosamente, falla en silencio y sigue
pareciendo correcto.** Vale para el código y para las conclusiones.

---

## Cómo retomar

```bash
PY="C:/Program Files/ArcGIS/Pro/bin/Python/envs/arcgispro-py3/python.exe"
cd triaje-cali

"$PY" scripts/00_verificar.py     # fuentes, GPU, sello
"$PY" scripts/10_ranking.py       # rehace el ranking desde los vectores
```

Los vectores de las dos fechas están en `data/vectors/barrido_*.npy` — 30
minutos de GPU cada una que no hay que repetir. Los bloques, en
`data/raw/bloques/`, 7,9 GB.

Para otra ciudad: cambiar URL, AOI y huellas al inicio de `20_ciudad.py` y correr

```bash
"$PY" scripts/20_ciudad.py todo && "$PY" scripts/20_ciudad.py pre
"$PY" scripts/21_evaluar_ciudad.py
CIUDAD=<ciudad> "$PY" scripts/13_cuadricula.py
"$PY" scripts/14_proyecto_pro.py <ciudad>      # con Pro cerrado
```

Los mapas de los notebooks 10–15 se rehacen con `"$PY" scripts/22_mapas_pro.py`
(con Pro cerrado; lee `TriajePro.gdb`).
