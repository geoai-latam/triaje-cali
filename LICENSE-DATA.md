# Licencia de los datos

El **código** de este repositorio está bajo Apache-2.0 (`LICENSE`).

Los **datos derivados** que trae el repositorio tienen otra licencia, porque heredan la de sus insumos:

- `demo/datos/*.geojson` (celdas calientes y recuadros a verificar): **Open Database License (ODbL) 1.0**,
  https://opendatacommons.org/licenses/odbl/1-0/ . Se calculan sobre huellas de Overture Maps y de Microsoft
  Global ML Building Footprints, que son ODbL, y la ODbL pide que lo derivado se comparta igual.
  Atribución: «Triaje de Cali, GeoAI LATAM; huellas © Overture Maps Foundation y Microsoft (ODbL);
  ortofotos © IGAC».
- `data/qa/*.jpg` (recortes de ortofoto): **CC BY 4.0**, con atribución al IGAC como productor de la imagen.

Lo que tú generes al correr los scripts sigue la misma regla: lo que use huellas, ODbL; lo que sea solo imagen,
CC BY 4.0 con atribución al IGAC.
