"use strict";
const IGAC = "https://mapas2.igac.gov.co";
const CIUDADES = {
  cali: {
    nombre: "Cali",
    antes: { url: IGAC + "/image/rest/services/orto/orto76001santiagodecali/ImageServer", bandas: null, rotulo: "antes · nov-2022" },
    despues: { url: IGAC + "/image2/rest/services/orto/ortoCali/ImageServer", bandas: "0,1,2", rotulo: "después · 11-ago-2026" },
    celdas: "datos/cali_celdas.geojson",
    recuadros: "datos/cali_recuadros.geojson",
    cifras: [
      ["140.292", "edificios leídos por el modelo"],
      ["91", "celdas calientes de 250 m (5,7 km²)"],
      ["46", "recuadros de prioridad alta para verificar"],
      ["0,809", "AUC con validación por bloques de 2 km"],
    ],
  },
  buenaventura: {
    nombre: "Buenaventura",
    antes: { url: IGAC + "/image2/rest/services/orto/orto76109buenaventura/ImageServer", bandas: null, rotulo: "antes · nov-2023" },
    despues: { url: IGAC + "/image2/rest/services/orto/ortoBuenaventura/ImageServer", bandas: "0,1,2", rotulo: "después · 13-ago-2026" },
    celdas: "datos/buenaventura_celdas.geojson",
    recuadros: "datos/buenaventura_recuadros.geojson",
    cifras: [
      ["19.474", "edificios leídos por el modelo"],
      ["0,685", "AUC con el modelo de Cali, sin una sola etiqueta local"],
      ["242", "recuadros de prioridad alta para verificar"],
      ["3,7×", "más daño visible en celdas calientes que al azar"],
    ],
  },
};

function fuenteIGAC(srv) {
  const b = srv.bandas ? "&bandIds=" + srv.bandas : "";
  return {
    type: "raster", tileSize: 512, minzoom: 12, maxzoom: 21,
    tiles: [srv.url + "/exportImage?bbox={bbox-epsg-3857}&bboxSR=3857&imageSR=3857&size=512,512&format=jpgpng&transparent=true&f=image" + b],
    attribution: "Ortofoto &copy; <a href=\"https://www.igac.gov.co/\">IGAC</a>",
  };
}
const FONDO = {
  type: "raster", tileSize: 256, maxzoom: 19,
  tiles: ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"],
  attribution: "&copy; colaboradores de <a href=\"https://www.openstreetmap.org/copyright\">OpenStreetMap</a>",
};

function estilo(srv) {
  return { version: 8, sources: { fondo: FONDO, orto: fuenteIGAC(srv) },
    layers: [
      { id: "fondo", type: "raster", source: "fondo", paint: { "raster-saturation": -0.8, "raster-opacity": 0.6 } },
      { id: "orto", type: "raster", source: "orto" },
    ] };
}

const antes = new maplibregl.Map({ container: "mapa-antes", style: estilo(CIUDADES.cali.antes), center: [-76.53, 3.42], zoom: 13, attributionControl: false });
const despues = new maplibregl.Map({ container: "mapa-despues", style: estilo(CIUDADES.cali.despues), center: [-76.53, 3.42], zoom: 13, attributionControl: { compact: true } });
despues.addControl(new maplibregl.NavigationControl({ showCompass: false }), "bottom-right");
despues.addControl(new maplibregl.ScaleControl({ unit: "metric" }), "bottom-left");

// --- los dos mapas se mueven juntos ---
let moviendo = false;
function espejo(a, b) {
  a.on("move", () => { if (moviendo) return; moviendo = true; b.jumpTo({ center: a.getCenter(), zoom: a.getZoom(), bearing: a.getBearing(), pitch: a.getPitch() }); moviendo = false; });
}
espejo(antes, despues); espejo(despues, antes);

// --- cortina ---
const cont = document.getElementById("mapas");
const corte = document.getElementById("corte");
function fijarCorte(pct) { cont.style.setProperty("--x", pct + "%"); }
corte.addEventListener("input", () => fijarCorte(corte.value));
let arrastre = false;
cont.addEventListener("pointerdown", (e) => {
  const r = cont.getBoundingClientRect(); const x = (parseFloat(corte.value) / 100) * r.width;
  if (Math.abs(e.clientX - r.left - x) < 24) { arrastre = true; cont.setPointerCapture(e.pointerId); e.preventDefault(); e.stopPropagation(); }
}, true);
cont.addEventListener("pointermove", (e) => {
  if (!arrastre) return; const r = cont.getBoundingClientRect();
  const pct = Math.max(0, Math.min(100, ((e.clientX - r.left) / r.width) * 100)); corte.value = pct; fijarCorte(pct);
}, true);
cont.addEventListener("pointerup", () => { arrastre = false; }, true);

// --- capas de resultados ---
const datos = {};
async function cargar(url) { if (!datos[url]) datos[url] = await (await fetch(url)).json(); return datos[url]; }
function encuadre(fc) {
  let w = 180, s = 90, e = -180, n = -90;
  for (const f of fc.features) for (const [x, y] of f.geometry.coordinates[0]) { w = Math.min(w, x); e = Math.max(e, x); s = Math.min(s, y); n = Math.max(n, y); }
  return [[w, s], [e, n]];
}
function ponerCapas(m, celdas, recuadros) {
  for (const id of ["celdas-f", "celdas-l", "rec-f", "rec-l", "rec-sel"]) if (m.getLayer(id)) m.removeLayer(id);
  for (const id of ["celdas", "recuadros"]) if (m.getSource(id)) m.removeSource(id);
  m.addSource("celdas", { type: "geojson", data: celdas });
  m.addSource("recuadros", { type: "geojson", data: recuadros, promoteId: "id" });
  m.addLayer({ id: "celdas-f", type: "fill", source: "celdas", paint: { "fill-color": "#ffb000", "fill-opacity": ["interpolate", ["linear"], ["zoom"], 12, 0.28, 16, 0.06] } });
  m.addLayer({ id: "celdas-l", type: "line", source: "celdas", paint: { "line-color": "#ffb000", "line-width": 1.6, "line-dasharray": [3, 2] } });
  m.addLayer({ id: "rec-f", type: "fill", source: "recuadros", minzoom: 14, filter: filtroRec(), paint: { "fill-color": ["match", ["get", "prioridad"], "alta", "#ff5a36", "#ffd23f"], "fill-opacity": ["interpolate", ["linear"], ["zoom"], 14, 0.2, 18, 0.04] } });
  m.addLayer({ id: "rec-l", type: "line", source: "recuadros", minzoom: 14, filter: filtroRec(), paint: { "line-color": ["match", ["get", "prioridad"], "alta", "#ff5a36", "#ffd23f"], "line-width": ["interpolate", ["linear"], ["zoom"], 12, 1, 17, 2.5] } });
  m.addLayer({ id: "rec-sel", type: "line", source: "recuadros", filter: ["==", ["get", "id"], ""], paint: { "line-color": "#f4f2ea", "line-width": 4 } });
}
const verMedia = document.getElementById("ver-media");
function filtroRec() { return verMedia.checked ? ["has", "prioridad"] : ["==", ["get", "prioridad"], "alta"]; }
verMedia.addEventListener("change", () => { for (const m of [antes, despues]) for (const id of ["rec-f", "rec-l"]) if (m.getLayer(id)) m.setFilter(id, filtroRec()); });

const popup = new maplibregl.Popup({ closeButton: true, maxWidth: "280px" });
despues.on("click", "rec-f", (e) => {
  const p = e.features[0].properties;
  const i = lista.findIndex((f) => f.properties.id === p.id);
  if (i >= 0) { ir(i); return; }
  popup.setLngLat(e.lngLat).setHTML("<b>" + p.lectura + "</b><br>prioridad " + p.prioridad + " · confianza " + p.confianza).addTo(despues);
});
despues.on("click", "celdas-f", (e) => {
  if (despues.queryRenderedFeatures(e.point, { layers: ["rec-f"] }).length) return;
  const p = e.features[0].properties;
  const txt = p.edificios !== undefined
    ? "<b>Celda caliente</b><br>" + p.altos + " de " + p.edificios + " edificios con puntaje alto"
    : "<b>Celda caliente</b><br>" + (p.grupo === "caliente_5colapsos" ? "con el modelo afinado con 5 colapsos locales" : "con el modelo traído de Cali");
  popup.setLngLat(e.lngLat).setHTML(txt).addTo(despues);
});
for (const id of ["rec-f", "celdas-f"]) { despues.on("mouseenter", id, () => (despues.getCanvas().style.cursor = "pointer")); despues.on("mouseleave", id, () => (despues.getCanvas().style.cursor = "")); }

// --- recorrido de verificación ---
let ciudad = "cali", lista = [], pos = -1;
const clave = () => "triaje-verif-" + ciudad;
const leerVerif = () => JSON.parse(localStorage.getItem(clave()) || "{}");
const el = (id) => document.getElementById(id);
function pintarTarjeta() {
  const v = leerVerif();
  const hechas = lista.filter((f) => v[f.properties.id]).length;
  el("progreso").textContent = hechas + " de " + lista.length + " verificados en " + CIUDADES[ciudad].nombre;
  if (pos < 0) { el("t-pos").textContent = lista.length + " por revisar"; el("t-id").textContent = ""; el("t-lectura").textContent = "Pulsa «Empezar» para ir al primero."; el("t-evidencia").textContent = ""; el("sig").textContent = "Empezar"; marcarBotones(null); return; }
  const p = lista[pos].properties;
  el("t-pos").textContent = (pos + 1) + " / " + lista.length;
  el("t-id").textContent = p.id;
  el("t-lectura").textContent = p.lectura.charAt(0).toUpperCase() + p.lectura.slice(1) + " · confianza " + p.confianza;
  el("t-evidencia").textContent = p.evidencia ? "Lo que dijo el modelo (en inglés): «" + p.evidencia + "»" : "";
  el("sig").textContent = "Siguiente";
  marcarBotones(v[p.id] || null);
}
function marcarBotones(val) { document.querySelectorAll(".botones-verif button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.v === val))); }
function ir(i) {
  if (!lista.length) return;
  pos = (i + lista.length) % lista.length;
  const f = lista[pos]; const c = f.geometry.coordinates[0];
  const lon = (c[0][0] + c[2][0]) / 2, lat = (c[0][1] + c[2][1]) / 2;
  const quieto = matchMedia("(prefers-reduced-motion: reduce)").matches;
  despues[quieto ? "jumpTo" : "flyTo"]({ center: [lon, lat], zoom: 19, speed: 1.6 });
  for (const m of [antes, despues]) if (m.getLayer("rec-sel")) m.setFilter("rec-sel", ["==", ["get", "id"], f.properties.id]);
  popup.remove(); pintarTarjeta();
}
el("sig").addEventListener("click", () => ir(pos + 1));
el("ant").addEventListener("click", () => ir(pos < 0 ? lista.length - 1 : pos - 1));
document.querySelectorAll(".botones-verif button").forEach((b) => b.addEventListener("click", () => {
  if (pos < 0) return; const v = leerVerif(); const id = lista[pos].properties.id;
  v[id] = v[id] === b.dataset.v ? undefined : b.dataset.v; localStorage.setItem(clave(), JSON.stringify(v)); pintarTarjeta();
}));
document.addEventListener("keydown", (e) => {
  if (e.target.matches("input, textarea")) return;
  if (e.key === "ArrowRight" || e.key === "n") ir(pos + 1);
  if (e.key === "ArrowLeft" || e.key === "p") ir(pos - 1);
});
el("exportar").addEventListener("click", () => {
  const v = leerVerif();
  const fs = (datos[CIUDADES[ciudad].recuadros]?.features || []).filter((f) => v[f.properties.id])
    .map((f) => ({ ...f, properties: { ...f.properties, verificacion: { si: "hay daño", no: "no hay daño", nd: "no se puede decidir" }[v[f.properties.id]], fecha: new Date().toISOString().slice(0, 10) } }));
  const blob = new Blob([JSON.stringify({ type: "FeatureCollection", features: fs }, null, 1)], { type: "application/geo+json" });
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "verificaciones-" + ciudad + ".geojson"; a.click(); URL.revokeObjectURL(a.href);
});

// --- cambiar de ciudad ---
async function ponerCiudad(c) {
  ciudad = c; const C = CIUDADES[c];
  document.querySelectorAll(".ciudades button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.ciudad === c)));
  el("cifras").innerHTML = C.cifras.map(([n, t]) => "<div class=\"cifra\"><b>" + n + "</b><span>" + t + "</span></div>").join("");
  el("r-antes").textContent = C.antes.rotulo;
  el("r-despues").textContent = C.despues.rotulo;
  const [celdas, recuadros] = await Promise.all([cargar(C.celdas), cargar(C.recuadros)]);
  lista = recuadros.features.filter((f) => f.properties.prioridad === "alta");
  pos = -1; pintarTarjeta();
  for (const [m, srv] of [[antes, C.antes], [despues, C.despues]]) {
    m.setStyle(estilo(srv), { diff: false });
    m.once("style.load", () => ponerCapas(m, celdas, recuadros));
  }
  despues.fitBounds(encuadre(celdas), { padding: 40, duration: 0 });
}
document.querySelectorAll(".ciudades button").forEach((b) => b.addEventListener("click", () => ponerCiudad(b.dataset.ciudad)));
ponerCiudad(new URLSearchParams(location.search).get("ciudad") === "buenaventura" ? "buenaventura" : "cali");
