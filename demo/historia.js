"use strict";
// Scrollytelling del triaje: un solo mapa fijo; cada paso decide qué imagen del IGAC,
// qué capas de resultados y qué encuadre. Las ortofotos se piden en vivo (exportImage).
const IGAC = "https://mapas2.igac.gov.co";
const SRV = {
  caliAntes: { url: IGAC + "/image/rest/services/orto/orto76001santiagodecali/ImageServer", bandas: null, rotulo: "Cali · antes · nov-2022" },
  caliDespues: { url: IGAC + "/image2/rest/services/orto/ortoCali/ImageServer", bandas: "0,1,2", rotulo: "Cali · después · 11-ago-2026" },
  bvAntes: { url: IGAC + "/image2/rest/services/orto/orto76109buenaventura/ImageServer", bandas: null, rotulo: "Buenaventura · antes · nov-2023" },
  bvDespues: { url: IGAC + "/image2/rest/services/orto/ortoBuenaventura/ImageServer", bandas: "0,1,2", rotulo: "Buenaventura · después · 13-ago-2026" },
};
function fuente(s) {
  const b = s.bandas ? "&bandIds=" + s.bandas : "";
  return { type: "raster", tileSize: 512, minzoom: 11, maxzoom: 21,
    tiles: [s.url + "/exportImage?bbox={bbox-epsg-3857}&bboxSR=3857&imageSR=3857&size=512,512&format=jpgpng&transparent=true&f=image" + b],
    attribution: 'Ortofoto &copy; <a href="https://www.igac.gov.co/">IGAC</a>' };
}
const quieto = matchMedia("(prefers-reduced-motion: reduce)").matches;
const movil = matchMedia("(max-width: 700px)").matches;
const vacio = { type: "FeatureCollection", features: [] };
const sources = { fondo: { type: "raster", tileSize: 256, maxzoom: 19, tiles: ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"], attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>' } };
for (const k in SRV) sources[k] = fuente(SRV[k]);
const ORTOS = Object.keys(SRV);
const mapa = new maplibregl.Map({
  container: "mapa", center: [-76.53, 3.43], zoom: 11.2, interactive: true, scrollZoom: false, attributionControl: { compact: true },
  style: { version: 8, sources, layers: [
    { id: "fondo", type: "raster", source: "fondo", paint: { "raster-saturation": -0.85, "raster-opacity": 0.7 } },
    ...ORTOS.map((k) => ({ id: k, type: "raster", source: k, layout: { visibility: "none" }, paint: { "raster-opacity": 0, "raster-opacity-transition": { duration: quieto ? 0 : 700 } } })),
  ] },
});
mapa.addControl(new maplibregl.NavigationControl({ showCompass: false }), "bottom-right");
mapa.addControl(new maplibregl.ScaleControl({ unit: "metric" }), "bottom-left");

const datos = {};
async function cargar(u) { if (!datos[u]) datos[u] = await (await fetch(u)).json(); return datos[u]; }
const centro = (f) => { const c = f.geometry.coordinates[0]; return [(c[0][0] + c[2][0]) / 2, (c[0][1] + c[2][1]) / 2]; };

function capasResultados() {
  for (const id of ["celdas", "recuadros", "foco"]) mapa.addSource(id, { type: "geojson", data: vacio });
  mapa.addLayer({ id: "celdas-f", type: "fill", source: "celdas", paint: { "fill-color": "#ffb000", "fill-opacity": 0 , "fill-opacity-transition": { duration: quieto ? 0 : 600 } } });
  mapa.addLayer({ id: "celdas-l", type: "line", source: "celdas", paint: { "line-color": "#ffb000", "line-width": 1.6, "line-dasharray": [3, 2], "line-opacity": 0, "line-opacity-transition": { duration: quieto ? 0 : 600 } } });
  mapa.addLayer({ id: "rec-l", type: "line", source: "recuadros", paint: { "line-color": ["match", ["get", "prioridad"], "alta", "#ff5a36", "#ffd23f"], "line-width": ["interpolate", ["linear"], ["zoom"], 12, 1, 17, 2.5], "line-opacity": 0, "line-opacity-transition": { duration: quieto ? 0 : 600 } } });
  mapa.addLayer({ id: "foco-l", type: "line", source: "foco", paint: { "line-color": "#f4f2ea", "line-width": 4 } });
  mapa.addLayer({ id: "foco-l2", type: "line", source: "foco", paint: { "line-color": "#ff5a36", "line-width": 2 } });
}

// --- qué muestra cada paso ---
let ciudadCargada = null;
async function ciudad(c) {
  if (ciudadCargada === c) return datos["datos/" + c + "_recuadros.geojson"];
  ciudadCargada = c;
  const [celdas, rec] = await Promise.all([cargar("datos/" + c + "_celdas.geojson"), cargar("datos/" + c + "_recuadros.geojson")]);
  mapa.getSource("celdas").setData(celdas);
  mapa.getSource("recuadros").setData(rec);
  return rec;
}
function ortos(visible) {
  // visible: {capa: opacidad}; lo que no está se apaga y deja de pedir teselas
  for (const k of ORTOS) {
    const o = visible[k];
    if (o === undefined) { mapa.setPaintProperty(k, "raster-opacity", 0); setTimeout(() => { if (!(k in actual)) mapa.setLayoutProperty(k, "visibility", "none"); }, 800); }
    else { mapa.setLayoutProperty(k, "visibility", "visible"); mapa.setPaintProperty(k, "raster-opacity", o); }
  }
  actual = visible;
  const arriba = Object.keys(visible).filter((k) => visible[k] > 0.5).pop();
  document.getElementById("h-capa").textContent = arriba ? SRV[arriba].rotulo : "OpenStreetMap";
}
let actual = {};
function resultados(celdas, rec, filtroRec) {
  mapa.setPaintProperty("celdas-f", "fill-opacity", celdas ? 0.22 : 0);
  mapa.setPaintProperty("celdas-l", "line-opacity", celdas ? 1 : 0);
  mapa.setPaintProperty("rec-l", "line-opacity", rec ? 1 : 0);
  mapa.setFilter("rec-l", filtroRec || ["has", "prioridad"]);
}
function ir(c, z, extra) {
  const o = { center: c, zoom: movil ? z - 0.8 : z, padding: movil ? { bottom: innerHeight * 0.55 } : { left: 480 }, ...extra };
  if (quieto) mapa.jumpTo(o); else mapa.flyTo({ ...o, speed: 0.9, curve: 1.4, essential: false });
}
let alternador = null;
const PASOS = {
  inicio: () => { ortos({ caliDespues: 0.9 }); resultados(false, false); ir([-76.53, 3.43], 11.3); },
  antes: () => { ortos({ caliAntes: 1 }); resultados(false, false); ir([-76.53, 3.43], 12.2); },
  despues: () => { ortos({ caliAntes: 1, caliDespues: 1 }); resultados(false, false); ir([-76.536, 3.43], 12.6); },
  techos: () => { ortos({ caliDespues: 1 }); resultados(false, false); ir([-76.5474, 3.4226], 16.6); },
  celdas: async () => { await ciudad("cali"); ortos({ caliDespues: 1 }); resultados(true, false); ir([-76.52, 3.43], 12.4); },
  recuadros: async () => { await ciudad("cali"); ortos({ caliDespues: 1 }); resultados(true, true); ir([-76.5473, 3.4232], 15.6); },
  colapso: async () => {
    const rec = await ciudad("cali"); ortos({ caliAntes: 1, caliDespues: Number(document.getElementById("h-mezcla").value) / 100 }); resultados(false, false);
    const f = rec.features.find((x) => x.properties.id === "18423_7748_00");
    mapa.getSource("foco").setData({ type: "FeatureCollection", features: [f] });
    document.getElementById("h-lectura").textContent = "Lo que vio el modelo: " + f.properties.lectura + ", confianza " + f.properties.confianza + ", " + f.properties.edificios + " edificios en el recuadro.";
    ir(centro(f), 18.3);
  },
  mitad: async () => { await ciudad("cali"); ortos({ caliDespues: 1 }); resultados(true, true, ["==", ["get", "prioridad"], "alta"]); ir([-76.535, 3.425], 13.4); },
  limite: async () => { await ciudad("cali"); ortos({ caliDespues: 1 }); resultados(false, false); ir([-76.5355, 3.4375], 17.2, { pitch: 0 }); },
  buenaventura: async () => { await ciudad("buenaventura"); ortos({ bvDespues: 1 }); resultados(true, false); ir([-77.03, 3.883], 13.2); },
  ayuda: async () => { await ciudad("buenaventura"); ortos({ bvDespues: 1 }); resultados(true, true, ["==", ["get", "prioridad"], "alta"]); ir([-77.03, 3.883], 14.2); },
};
let pasoActual = null;
function activar(nombre) {
  if (nombre === pasoActual) return;
  pasoActual = nombre;
  if (nombre !== "colapso") { mapa.getSource("foco")?.setData(vacio); if (alternador) { clearInterval(alternador); alternador = null; } }
  document.querySelectorAll(".h-paso").forEach((s) => s.classList.toggle("activo", s.dataset.paso === nombre));
  PASOS[nombre]();
}
mapa.on("load", () => {
  capasResultados();
  const io = new IntersectionObserver((es) => { for (const e of es) if (e.isIntersecting) activar(e.target.dataset.paso); }, { rootMargin: "-45% 0px -45% 0px" });
  document.querySelectorAll(".h-paso").forEach((s) => io.observe(s));
  activar("inicio");
});
const mezcla = document.getElementById("h-mezcla");
function rotuloMezcla() { document.getElementById("h-capa").textContent = mezcla.value > 50 ? SRV.caliDespues.rotulo : SRV.caliAntes.rotulo; }
mezcla.addEventListener("input", () => { mapa.setPaintProperty("caliDespues", "raster-opacity", mezcla.value / 100); rotuloMezcla(); });
document.getElementById("h-alternar").addEventListener("click", () => {
  const v = mezcla.value > 50 ? 0 : 100; mezcla.value = v; mapa.setPaintProperty("caliDespues", "raster-opacity", v / 100); rotuloMezcla();
});
