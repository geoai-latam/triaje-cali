# Datos: de dónde sale cada cosa y con qué licencia

Nada de esto viaja en el repositorio salvo lo que dice «en el repo». Lo demás se descarga con los scripts.

| Insumo | Qué es | Fuente | Licencia | Cómo se obtiene |
|---|---|---|---|---|
| Ortofoto después, Cali | vuelo de emergencia del 11-ago-2026, 10 cm, RGB + NIR | IGAC, ImageServer `image2/.../orto/ortoCali` | datos abiertos del IGAC (CC BY 4.0, Res. 616 de 2020); cita al IGAC | `scripts/03_extraer.py` la pide por `exportImage` |
| Ortofoto antes, Cali | vuelo de nov-2022 de la Alcaldía de Cali | IGAC, ImageServer `image/.../orto76001santiagodecali` | igual | igual |
| Ortofoto después, Buenaventura | 13-ago-2026, 10 cm | IGAC, `image2/.../ortoBuenaventura` | igual | `scripts/20_ciudad.py` |
| Ortofoto antes, Buenaventura | 3-nov-2023, 8 cm (se pide a 10 cm) | IGAC, `image2/.../orto76109buenaventura` | igual | igual |
| Huellas de edificios, Cali | Overture Maps, tema buildings | S3 de Overture | **ODbL 1.0** | `scripts/01_huellas.py` |
| Huellas de edificios, Buenaventura | Microsoft Global ML Building Footprints | Azure de Microsoft | **ODbL 1.0** | `scripts/20_ciudad.py` |
| Verdad de referencia | 338 polígonos de la red local y 21 puntos de Copernicus EMS | IGAC, MapServer `puntosafectacioncali_emergenciachoco_copernicus` | la que publique el IGAC | `scripts/00b_referencia.py` |
| Modelo de visión | DINOv3 ViT-L, backbone SAT-493M | Meta | licencia de DINOv3 (se acepta al descargar los pesos) | ver `notebooks/02_embeddings_dinov3.ipynb` |
| Lectura con modelo de lenguaje | `analyze_image` de `arcgis.ai` | Esri | requiere cuenta de ArcGIS con créditos | `scripts/13_cuadricula.py` |
| Resultados del visor (en el repo) | celdas calientes y recuadros, `demo/datos/*.geojson` | este proyecto | **ODbL 1.0** (se derivan de las huellas) | ya están |
| Láminas de control (en el repo) | `data/qa/*.jpg` | recortes de las ortofotos del IGAC | CC BY 4.0, cita al IGAC | ya están |

## Por qué la verdad de referencia no viene en el repo

Son registros de una red de reportes transcritos a mano, casi todos con dirección postal y nombre del edificio.
El IGAC los publica en su servicio y de ahí se bajan; copiarlos aquí sería redistribuir direcciones de viviendas
dañadas sin necesidad. El script los descarga y comprueba el hash contra la corrida original: si no coincide, el IGAC
cambió la capa y las cifras pueden moverse. El 20-dic-2026 ese servicio respondía error 500 y luego se quedaba sin
responder: si te pasa, el script se detiene sin escribir nada, y hay que volver a intentarlo.

## Lo que ya no se puede reproducir igual

- La versión de Overture usada (`2026-07-22.0`) ya no está en S3. Con una versión posterior las huellas cambian un poco
  y las cifras de Cali pueden moverse en el segundo decimal. `config/params.yaml` deja la versión como parámetro.
- La lectura con modelo de lenguaje depende del modelo que `arcgis.ai` sirva el día que se corre.
