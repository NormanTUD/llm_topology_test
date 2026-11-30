import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

/* ------------------------------------------------------------------ utils */
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
const PALETTE = [
  "#22d3ee", "#f472b6", "#a3e635", "#fbbf24", "#a78bfa",
  "#fb7185", "#34d399", "#60a5fa", "#f97316", "#e879f9",
];
const TYPE_COLORS = {
  circle: "#22d3ee", sphere: "#fbbf24", torus: "#f472b6", ntorus: "#a78bfa",
  cylinder: "#a3e635", trefoil: "#fb923c", mobius: "#60a5fa",
  hopf: "#f43f5e", chain: "#c084fc", borromean: "#fb7185",
  pants: "#2dd4bf", genus: "#818cf8", torusknot: "#f59e0b",
};

const ACT_LABELS = {
  relu: "ReLU", leaky_relu: "Leaky ReLU", tanh: "Tanh", gelu: "GELU",
  silu: "SiLU", sigmoid: "Sigmoid", sin: "Sin",
};

const presetRow = (type, cmin, cmax, mode = "surface", n = 2) => ({
  type, count_min: cmin, count_max: cmax, size_min: 0.55, size_max: 1.15, mode,
  n, n_min: n, n_max: n,
});

const PRESETS = [
  {
    id: "torus-solo", label: "T² Solo", hint: "1 Torus, sauber",
    data: { n_points: 128, auto_mix: false, composition: [presetRow("torus", 1, 1)], deform: 0, stretch: 0, noise: 0, rotate_jitter: 1, scale_jitter: 0.15 },
  },
  {
    id: "torus-two", label: "2× T²", hint: "Betti (2,4,2)",
    data: { n_points: 160, auto_mix: false, composition: [presetRow("torus", 2, 2)], deform: 0, stretch: 0, noise: 0 },
  },
  {
    id: "betti-mix", label: "Betti-Mix", hint: "1–5 T² · 1 T²ⁿ · 2–3 Knoten",
    data: { n_points: 256, auto_mix: false, composition: [presetRow("torus", 1, 5), presetRow("ntorus", 1, 1, "surface", 2), presetRow("trefoil", 2, 3)], deform: 0.08, stretch: 0.12, noise: 0.005 },
  },
  {
    id: "rings-knots", label: "Ringe & Knoten", hint: "2–3 S¹ · 2–3 Knoten",
    data: { n_points: 192, auto_mix: false, composition: [presetRow("circle", 2, 3), presetRow("trefoil", 2, 3)], deform: 0.1, stretch: 0.2 },
  },
  {
    id: "spheres", label: "Sphären-Mix", hint: "S² + Vollkugel + Ringe",
    data: { n_points: 192, auto_mix: false, composition: [presetRow("sphere", 1, 2, "surface"), presetRow("sphere", 1, 1, "volume"), presetRow("circle", 2, 2)], deform: 0.08, stretch: 0.1 },
  },
  {
    id: "volumes", label: "Volumen-Trio", hint: "Vollkugel · Volltorus · Vollzylinder",
    data: { n_points: 192, auto_mix: false, composition: [presetRow("sphere", 1, 1, "volume"), presetRow("torus", 1, 1, "volume"), presetRow("cylinder", 1, 1, "volume")], deform: 0.05 },
  },
  {
    id: "stretch", label: "Stretch-Tori", hint: "langgezogene Homeomorphismen",
    data: { n_points: 192, auto_mix: false, composition: [presetRow("torus", 1, 3)], deform: 0.28, stretch: 0.7, rotate_jitter: 1, scale_jitter: 0.2 },
  },
  {
    id: "noisy", label: "Noisy Tori", hint: "Rauschen + Verzerrung",
    data: { n_points: 192, auto_mix: false, composition: [presetRow("torus", 1, 2)], deform: 0.25, stretch: 0.3, noise: 0.06 },
  },
  {
    id: "auto-mix", label: "Auto-Mix", hint: "S¹ · S² · T² zufällig",
    data: { n_points: 192, auto_mix: true, composition: [presetRow("circle", 1, 2), presetRow("sphere", 1, 2), presetRow("torus", 1, 2)], deform: 0.1, stretch: 0.15 },
  },
  {
    id: "linked", label: "Verschlungene Tori", hint: "Hopf · Kette · Borromäisch",
    data: { n_points: 320, auto_mix: false, composition: [presetRow("hopf", 1, 1, "surface", 2), presetRow("chain", 1, 1, "surface", 3), presetRow("borromean", 1, 1, "surface", 3)], deform: 0.06, stretch: 0.08, noise: 0.004 },
  },
  {
    id: "pants", label: "Hosen & Genus", hint: "Pants · Genus-2/3 · Hosenzerlegung",
    data: { n_points: 320, auto_mix: false, composition: [presetRow("pants", 2, 2, "surface", 3), presetRow("pants", 1, 1, "surface", 4), presetRow("genus", 1, 1, "surface", 2)], deform: 0.08, stretch: 0.1 },
  },
  {
    id: "genus", label: "Genus-Turm", hint: "g=2,3,4 · b₁ = 2g",
    data: { n_points: 320, auto_mix: false, composition: [presetRow("genus", 1, 1, "surface", 2), presetRow("genus", 1, 1, "surface", 3), presetRow("genus", 1, 1, "surface", 4)], deform: 0.06, stretch: 0.12 },
  },
  {
    id: "knots", label: "Torusknoten", hint: "T(2,3) · T(2,5) · T(2,7)",
    data: { n_points: 256, auto_mix: false, composition: [presetRow("torusknot", 1, 1, "surface", 3), presetRow("torusknot", 1, 1, "surface", 5), presetRow("torusknot", 1, 1, "surface", 7)], deform: 0.05, stretch: 0.1 },
  },
  {
    id: "gallery", label: "Alles gemischt", hint: "viele Topologien",
    data: { n_points: 384, auto_mix: false, composition: [presetRow("circle", 1, 1), presetRow("sphere", 1, 1), presetRow("torus", 1, 1), presetRow("ntorus", 1, 1, "surface", 2), presetRow("cylinder", 1, 1), presetRow("trefoil", 1, 1), presetRow("mobius", 1, 1), presetRow("hopf", 1, 1, "surface", 2), presetRow("pants", 1, 1, "surface", 3), presetRow("genus", 1, 1, "surface", 2), presetRow("torusknot", 1, 1, "surface", 3)], deform: 0.12, stretch: 0.15 },
  },
];

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const fmt = (v, d = 3) => (v == null || !Number.isFinite(+v) ? "–" : (+v).toFixed(d));
const fmtLoss = (v) => {
  if (v == null || !Number.isFinite(+v)) return "–";
  const n = +v;
  if (n === 0) return "0";
  if (Math.abs(n) < 0.001 || Math.abs(n) >= 10000) return n.toExponential(2);
  return n.toFixed(4);
};
const fmtInt = (v) => (v == null ? "–" : Math.round(+v).toLocaleString("de-DE"));
const fmtFloat = (v, digits = 4) => (v == null ? "–" : Number(v).toFixed(digits).replace(/0+$/, "").replace(/\.$/, ""));
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function debounce(fn, ms) {
  let t = null;
  const wrapped = (...args) => {
    clearTimeout(t);
    t = setTimeout(() => fn(...args), ms);
  };
  wrapped.flush = (...args) => {
    clearTimeout(t);
    fn(...args);
  };
  return wrapped;
}

function toInt(value, fallback) {
  const n = parseInt(value, 10);
  return Number.isFinite(n) ? n : fallback;
}
function toFloat(value, fallback) {
  const n = parseFloat(value);
  return Number.isFinite(n) ? n : fallback;
}

function toast(message, isError = false, duration = 3400) {
  const el = $("#toast");
  if (!el) return;
  el.textContent = message;
  el.classList.toggle("error", !!isError);
  el.classList.add("show");
  clearTimeout(toast._timer);
  toast._timer = setTimeout(() => el.classList.remove("show"), duration);
}

const STARTUP_STEPS = ["model", "dataset", "val", "train"];

function showStartup(key, text) {
  const overlay = $("#startup-overlay");
  if (!overlay || state.startupFinal) return;
  overlay.classList.add("show");
  state.startupVisible = true;
  $("#startup-stage").textContent = text || "Wird vorbereitet …";
  const activeIndex = STARTUP_STEPS.indexOf(key);
  $$("#startup-overlay .startup-steps span").forEach((el, index) => {
    el.classList.toggle("active", activeIndex === index);
    el.classList.toggle("done", activeIndex > index);
  });
}

function beginStartup(key, text) {
  state.startupFinal = false;
  state.startupVisible = false;
  state.startupToken += 1;
  state.startupBegan = performance.now();
  showStartup(key, text);
}

function hideStartup() {
  const overlay = $("#startup-overlay");
  if (overlay) overlay.classList.remove("show");
  state.startupVisible = false;
  state.startupFromServer = false;
}

function finishStartup(startedAt, minimum = 650) {
  state.startupFinal = true;
  const token = state.startupToken;
  const began = startedAt || state.startupBegan || performance.now();
  const remaining = Math.max(0, minimum - (performance.now() - began));
  window.setTimeout(() => {
    if (state.startupToken === token) hideStartup();
  }, remaining);
}

async function api(path, body) {
  const res = await fetch(path, {
    method: body === undefined ? "GET" : "POST",
    headers: body === undefined ? {} : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!res.ok) {
    let detail = res.statusText || `HTTP ${res.status}`;
    try {
      const data = await res.json();
      if (data.detail) {
        if (Array.isArray(data.detail)) {
          detail = data.detail.map((d) => d.msg || JSON.stringify(d)).join(" · ");
        } else {
          detail = String(data.detail);
        }
      }
    } catch (_) { /* ignore */ }
    throw new Error(detail);
  }
  return res.json();
}

/* ------------------------------------------------------------------ state */
const state = {
  config: null,
  snapshot: null,
  history: [],
  shapes: null,
  backend: null,
  torchAvailable: true,
  connected: false,
  lastStep: -1,
  sampleId: -1,
  logs: [],
  chart: { log: false, smooth: true, exact: true },
  chartDirty: true,
  chartGeom: null,
  chartHover: null,
  pushing: false,
  pushPending: false,
  lastNeedsRestart: false,
  lastError: null,
  ws: null,
  wsRetry: 0,
  focusSlot: null,
  datasetCache: [],
  activePreset: null,
  lastMiniDraw: 0,
  batchViewportKey: "",
  lastBatchViewportCheck: 0,
  heatmap: { size: 0, cells: [], uidCell: new Map(), cellUid: [], items: [], seen: new Set(), newUntil: new Map(), initialized: false },
  torusMix: { samples: [], seed: 24680, request: 0 },
  startupFromServer: false,
  startupFinal: true,
  startupVisible: false,
  startupBegan: 0,
  startupToken: 0,
  activeTab: "start",
  analysis: {
    data: null, catalog: null, loading: false, last: 0, axes: "12",
    orbit: { yaw: 0.7, pitch: -0.35, zoom: 1 },
    saliencyOrbit: { yaw: 0.7, pitch: -0.35, zoom: 1 },
    epsilon: null, sample: 0, source: "examples", layer: null,
    maxdim: 1, output: 1, auto: true,
    subtab: "overview", method: "linear",
    colorMode: localStorage.getItem("topolab-color-mode-v2") || "b1",
    tdaView: "barcode", errorMode: "errors", errorFilter: null,
    requestId: 0, requestKey: null, lastKey: null, lastAt: 0, autoAt: 0, controller: null,
    cycle: { active: false, timer: null, interval: 2200 },
    pcaScreen: [], probeScreen: [], lastMechanismStep: null,
    pca3dDirty: true, saliencyDirty: true,
  },
  flight: {
    playing: false, t: 0, speed: 1.2, last: 0, lastUi: 0,
    orbit: { yaw: 0.7, pitch: -0.35, zoom: 1 },
  },
  circuit: { dim: 1, reveal: 99, playing: false, last: 0 },
  modelSummary: null, modelSummaryLoading: false, modelSummaryLast: 0, modelSummaryKey: null,
  test: { data: null },
  mechanism: null,
  mechanismLoading: false,
  mechanismHistory: [],
  mechanismEvents: [],
  mechanismMethod: "linear",
  mechanismLive: true,
  mechanismQuality: localStorage.getItem("topolab-mechanism-quality") || "auto",
  mechanismPendingQuality: null,
  mechanismLast: 0,
  pauseRequested: false,
  freezeView: false,
};
let batchObserver = null;

/* ------------------------------------------------------------- DOM helpers */
function activeArchMode() {
  const btn = $("#arch-mode button.active");
  return btn ? btn.dataset.value : "manual";
}

function setArchMode(mode) {
  $$("#arch-mode button").forEach((b) => b.classList.toggle("active", b.dataset.value === mode));
  const range = $("#arch-range");
  if (range) range.classList.toggle("hidden", mode !== "range");
  const manual = $("#arch-manual");
  if (manual) manual.classList.toggle("hidden", mode !== "manual");
  ["layers-min", "layers-max", "width-min", "width-max"].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.disabled = mode !== "range";
  });
  const widths = $("#manual-widths");
  if (widths) widths.disabled = mode !== "manual";
}

function updateInDim() {
  const cfg = state.config;
  if (!cfg) return;
  const dim = cfg.data.n_points * 3;
  $("#in-dim").textContent = fmtInt(dim);
}

function updateAutoMixUI() {
  const on = $("#auto-mix").checked;
  const list = $("#composition-list");
  if (list) list.classList.toggle("auto-mix", on);
}

function updateEncoderUI() {
  const enc = $("#encoder")?.value || "deepsets";
  const width = $("#encoder-width");
  if (width) width.disabled = enc === "flatten";
}

/* --------------------------------------------------------------- form fill */
function typeColor(kind) {
  return TYPE_COLORS[kind] || PALETTE[0];
}

function typeShort(kind) {
  return state.shapes?.specs?.[kind]?.short || kind;
}

function typeLabel(kind) {
  return state.shapes?.specs?.[kind]?.label || kind;
}

const BETTI_RAMP = ["#155e75", "#22d3ee", "#a78bfa", "#f472b6", "#fbbf24"];
const B0_RAMP = ["#155e75", "#22d3ee", "#60a5fa", "#a78bfa", "#e879f9"];
const B2_RAMP = ["#164e63", "#22d3ee", "#34d399", "#fbbf24", "#fb7185"];
const MARGIN_RAMP = ["#fb7185", "#fbbf24", "#a3e635"];
const ERROR_RAMP = ["#34d399", "#fbbf24", "#fb7185", "#be123c"];
const SALIENCY_RAMP = ["#312e81", "#22d3ee", "#a3e635", "#fbbf24", "#fb7185"];
const COMPLEXITY_RAMP = ["#22d3ee", "#60a5fa", "#a78bfa", "#e879f9", "#fb923c"];
const LAYER_RAMP = ["#22d3ee", "#60a5fa", "#a78bfa", "#e879f9", "#f472b6", "#fb923c"];
const COLOR_MODE_LABELS = {
  structure: "Struktur", b0: "Betti b₀", b1: "Betti b₁", b2: "Betti b₂", error: "Fehler",
  margin: "Margin", saliency: "Saliency / Output", complexity: "Komplexität", layer: "Layer-Tiefe",
};

function hexRgb(hex) {
  const value = String(hex || "#94a3b8").replace("#", "");
  return [parseInt(value.slice(0, 2), 16), parseInt(value.slice(2, 4), 16), parseInt(value.slice(4, 6), 16)];
}
function rgbHex(rgb) {
  return "#" + rgb.map((v) => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, "0")).join("");
}
function mixHex(a, b, t) {
  const aa = hexRgb(a), bb = hexRgb(b);
  return rgbHex(aa.map((v, i) => v + (bb[i] - v) * t));
}
function rampColor(stops, t) {
  const x = clamp(Number(t) || 0, 0, 1) * (stops.length - 1);
  const idx = Math.min(stops.length - 2, Math.floor(x));
  return mixHex(stops[idx], stops[idx + 1], x - idx);
}
function gradientCss(stops) { return `linear-gradient(90deg, ${stops.join(", ")})`; }
function structureColor(composition) {
  const parts = Array.isArray(composition) ? composition : [];
  if (!parts.length) return "#94a3b8";
  const rgb = [0, 0, 0];
  for (const inst of parts) {
    const c = typeColor(inst.kind);
    const cc = hexRgb(c);
    rgb[0] += cc[0]; rgb[1] += cc[1]; rgb[2] += cc[2];
  }
  return rgbHex(rgb.map((v) => v / parts.length));
}
function exampleComposition(data, idx) {
  return data?.example_compositions?.[idx] || data?.compositions?.[idx] || null;
}
function targetValue(data, idx, dim) {
  return Number((data?.example_targets || data?.targets)?.[idx]?.[dim] || 0);
}
function predValue(data, idx, dim) {
  return Number((data?.example_preds || data?.predictions)?.[idx]?.[dim] || 0);
}
function errorColor(target, pred) {
  if (!Array.isArray(target) || !Array.isArray(pred)) return "#64748b";
  const diff = Math.max(...target.map((v, i) => Math.abs(Math.round(v) - Math.round(pred[i] || 0))));
  if (diff === 0) return ERROR_RAMP[0];
  if (diff === 1) return ERROR_RAMP[1];
  if (diff === 2) return ERROR_RAMP[2];
  return ERROR_RAMP[3];
}
function marginColorFor(target, pred) {
  if (!Array.isArray(pred) || !Array.isArray(target)) return "#64748b";
  const margins = target.map((value, dim) => Math.abs(Number(pred[dim] || 0) - Math.round(Number(pred[dim] || 0))));
  const margin = margins.reduce((sum, value) => sum + value, 0) / Math.max(1, margins.length);
  return rampColor(MARGIN_RAMP, clamp(margin / 0.5, 0, 1));
}

function structureKindSet(...sources) {
  const kinds = new Set();
  for (const source of sources) {
    for (const comp of source || []) {
      for (const inst of comp || []) if (inst?.kind) kinds.add(inst.kind);
    }
  }
  return Array.from(kinds);
}
function analysisColor(data, idx, mode) {
  if (!data) return "#94a3b8";
  if (mode === "structure") {
    if (data.source === "points") {
      const labels = data.input_labels || [];
      const label = labels[idx] || 0;
      const kind = data.sample?.composition?.[label]?.kind;
      return kind ? typeColor(kind) : PALETTE[label % PALETTE.length];
    }
    const comp = exampleComposition(data, idx);
    return comp ? structureColor(comp) : rampColor(BETTI_RAMP, targetValue(data, idx, 1) / 5);
  }
  if (mode === "b0") return rampColor(B0_RAMP, targetValue(data, idx, 0) / 5);
  if (mode === "b1") return rampColor(BETTI_RAMP, targetValue(data, idx, 1) / 5);
  if (mode === "b2") return rampColor(B2_RAMP, targetValue(data, idx, 2) / 5);
  if (mode === "error") return errorColor((data.example_targets || data.targets)?.[idx], (data.example_preds || data.predictions)?.[idx]);
  if (mode === "margin") return marginColorFor((data.example_targets || data.targets)?.[idx], (data.example_preds || data.predictions)?.[idx]);
  if (mode === "saliency") {
    if (data.source !== "points" && Array.isArray(data.example_preds)) {
      const out = data.saliency?.output_index ?? state.analysis.output ?? 1;
      const vals = data.example_preds.map((row) => Number(row[out]) || 0);
      return rampColor(SALIENCY_RAMP, (vals[idx] || 0) / Math.max(1, ...vals));
    }
    const imp = data.saliency?.importance || [];
    return rampColor(SALIENCY_RAMP, (imp[idx] || 0) / Math.max(1e-9, ...imp));
  }
  if (mode === "complexity") {
    const comps = data.source === "points" ? [data.sample?.composition || []] : (data.example_compositions || []);
    const maxCount = Math.max(1, ...comps.map((c) => (c || []).length));
    const count = ((data.source === "points" ? data.sample?.composition : comps[idx]) || []).length;
    return rampColor(COMPLEXITY_RAMP, (count - 1) / Math.max(1, maxCount - 1));
  }
  if (mode === "layer") {
    const ids = (data.layer_catalog || []).filter((item) => item.source === data.source).map((item) => item.id);
    const pos = ids.indexOf(data.layer_id);
    return rampColor(LAYER_RAMP, ids.length > 1 ? pos / (ids.length - 1) : 0.5);
  }
  return structureColor(exampleComposition(data, idx));
}
function mechanismColor(data, idx, mode) {
  if (!data) return "#94a3b8";
  if (mode === "structure") {
    const comp = data.compositions?.[idx];
    return comp ? structureColor(comp) : rampColor(BETTI_RAMP, targetValue(data, idx, 1) / 5);
  }
  if (mode === "b0") return rampColor(B0_RAMP, targetValue(data, idx, 0) / 5);
  if (mode === "b1") return rampColor(BETTI_RAMP, targetValue(data, idx, 1) / 5);
  if (mode === "b2") return rampColor(B2_RAMP, targetValue(data, idx, 2) / 5);
  if (mode === "error") return errorColor(data.targets?.[idx], data.predictions?.[idx]);
  if (mode === "margin") return marginColorFor(data.targets?.[idx], data.predictions?.[idx]);
  if (mode === "saliency") {
    const out = state.analysis.output ?? 1;
    const vals = (data.predictions || data.targets || []).map((row) => Number(row?.[out]) || 0);
    return rampColor(SALIENCY_RAMP, (vals[idx] || 0) / Math.max(1, ...vals));
  }
  if (mode === "complexity") {
    const counts = (data.compositions || []).map((c) => (c || []).length);
    const maxCount = Math.max(1, ...counts);
    return rampColor(COMPLEXITY_RAMP, ((counts[idx] || 1) - 1) / Math.max(1, maxCount - 1));
  }
  return structureColor(data.compositions?.[idx]);
}
function journeyColor(data, entry, idx, mode, entryIndex) {
  if (mode === "layer") {
    const ids = (data.journey || []).map((item) => item.id);
    return rampColor(LAYER_RAMP, ids.length > 1 ? entryIndex / (ids.length - 1) : 0.5);
  }
  return mechanismColor(data, idx, mode);
}
function renderAnalysisColorLegend(data, scope = "analysis", selector = "#analysis-color-legend", modeOverride = null) {
  const el = $(selector);
  if (!el) return;
  const mode = modeOverride || state.analysis.colorMode;
  const title = `<span class="color-legend-title">FARBCODE · ${esc(COLOR_MODE_LABELS[mode] || mode)}</span>`;
  if (mode === "structure") {
    const comps = scope === "mechanism"
      ? (data?.compositions || [])
      : (data?.source === "points" ? [data?.sample?.composition || []] : (data?.example_compositions || []));
    let kinds = structureKindSet(comps);
    if (!kinds.length) kinds = [...new Set((state.config?.data?.composition || []).map((row) => row.type))];
    if (!kinds.length) { el.innerHTML = title + `<span class="micro">Strukturfarben folgen der globalen Typ-Legende.</span>`; return; }
    el.innerHTML = title + kinds.map((kind) => `<span class="color-swatch" style="color:${typeColor(kind)}"><i style="background:${typeColor(kind)}"></i>${esc(typeLabel(kind))}</span>`).join("") +
      `<span class="micro">Mehrere Instanzen werden gemischt.</span>`;
    return;
  }
  if (mode === "b0" || mode === "b1" || mode === "b2") {
    const dim = mode === "b0" ? 0 : mode === "b1" ? 1 : 2;
    const values = scope === "mechanism" ? (data?.targets || []) : (data?.example_targets || []);
    const max = Math.max(1, ...values.map((row) => Number(row?.[dim]) || 0));
    const ramp = mode === "b0" ? B0_RAMP : mode === "b1" ? BETTI_RAMP : B2_RAMP;
    const names = { b0: "b₀ (Komponenten)", b1: "b₁ (Löcher)", b2: "b₂ (Hohlräume)" };
    const pointNote = scope === "analysis" && data?.source === "points" ? ` Punktquelle: Die Ziel-Betti-Zahl gilt für das ganze Beispiel; für lokale Wichtigkeit Saliency wählen.` : "";
    el.innerHTML = title + `<div class="color-scale"><span>0</span><div class="bar" style="background:${gradientCss(ramp)}"></div><span>${max}</span></div><span class="micro">Ziel-${names[mode]}; mehr = wärmer.${pointNote}</span>`;
    return;
  }
  if (mode === "error") {
    el.innerHTML = title +
      `<span class="color-swatch" style="color:${ERROR_RAMP[0]}"><i style="background:${ERROR_RAMP[0]}"></i>exakt</span>` +
      `<span class="color-swatch" style="color:${ERROR_RAMP[1]}"><i style="background:${ERROR_RAMP[1]}"></i>±1</span>` +
      `<span class="color-swatch" style="color:${ERROR_RAMP[2]}"><i style="background:${ERROR_RAMP[2]}"></i>±2</span>` +
      `<span class="color-swatch" style="color:${ERROR_RAMP[3]}"><i style="background:${ERROR_RAMP[3]}"></i>≥3</span>` +
      `<span class="color-swatch" style="color:#64748b"><i style="background:#64748b"></i>keine Pred</span>`;
    return;
  }
  if (mode === "margin") {
    el.innerHTML = title + `<div class="color-scale"><span>unsicher</span><div class="bar" style="background:${gradientCss(MARGIN_RAMP)}"></div><span>sicher</span></div><span class="micro">Abstand der rohen Vorhersage zur nächsten ganzen Betti-Zahl, gemittelt über b₀/b₁/b₂.</span>`;
    return;
  }
  if (mode === "saliency") {
    el.innerHTML = title + `<div class="color-scale"><span>niedrig</span><div class="bar" style="background:${gradientCss(SALIENCY_RAMP)}"></div><span>hoch</span></div><span class="micro">Punkte: ∂ŷ/∂x-Wichtigkeit · Beispiele/Reise: Output-Wert der gewählten Betti-Komponente.</span>`;
    return;
  }
  if (mode === "complexity") {
    el.innerHTML = title +
      `<span class="color-swatch" style="color:${COMPLEXITY_RAMP[0]}"><i style="background:${COMPLEXITY_RAMP[0]}"></i>1 Instanz</span>` +
      `<span class="color-swatch" style="color:${COMPLEXITY_RAMP[2]}"><i style="background:${COMPLEXITY_RAMP[2]}"></i>2</span>` +
      `<span class="color-swatch" style="color:${COMPLEXITY_RAMP[4]}"><i style="background:${COMPLEXITY_RAMP[4]}"></i>3+</span>` +
      `<span class="micro">Anzahl der kombinierten Strukturen pro Beispiel.</span>`;
    return;
  }
  if (mode === "layer") {
    const labels = scope === "mechanism" ? (data?.journey || []).map((e) => e.label) : (data?.layer_catalog || []).filter((x) => x.source === data?.source).map((x) => x.label);
    el.innerHTML = title + `<div class="color-scale"><span>${esc(labels[0] || "Input")}</span><div class="bar" style="background:${gradientCss(LAYER_RAMP)}"></div><span>${esc(labels[labels.length - 1] || "Output")}</span></div><span class="micro">Tiefe im Netz; in der Layer-Reise bekommt jede Karte ihre eigene Farbe.</span>`;
    return;
  }
  el.innerHTML = title;
}

function renderTypeLegend() {
  const el = $("#type-legend");
  if (!el || !state.config) return;
  const kinds = [];
  for (const row of state.config.data.composition || []) {
    if (!kinds.includes(row.type)) kinds.push(row.type);
  }
  if (!kinds.length) { el.innerHTML = ""; return; }
  el.innerHTML = `<span class="type-legend-title">FARBEN DER STRUKTUREN</span>` +
    kinds.map((kind) => `<span class="legend-type" style="color:${typeColor(kind)}" title="${esc(typeLabel(kind))}"><i style="background:${typeColor(kind)}"></i><b>${esc(typeShort(kind))}</b></span>`).join("");
  if (state.analysis?.colorMode === "structure") {
    renderAnalysisColorLegend(state.analysis.data, "analysis");
  }
}

function shapeOptions() {
  const order = state.shapes?.order || [];
  const specs = state.shapes?.specs || {};
  const options = [];
  for (const key of order) {
    options.push({ value: key, label: specs[key]?.label || key });
  }
  return options;
}

function makeCompRow(row, index) {
  const el = document.createElement("div");
  const typeValue = row.type;
  const spec = state.shapes?.specs?.[typeValue] || {};
  const hasN = (spec.n_max ?? 2) > (spec.n_min ?? 1);
  el.className = `comp-row${hasN ? " has-n" : ""}`;
  el.dataset.index = String(index);
  const nMin = clamp(row.n_min ?? row.n ?? spec.n_default ?? 2, spec.n_min ?? 1, spec.n_max ?? 7);
  const nMax = clamp(row.n_max ?? row.n ?? spec.n_default ?? 2, spec.n_min ?? 1, spec.n_max ?? 7);
  const options = shapeOptions();
  el.innerHTML = `
    <div class="comp-top">
      <select class="comp-type" title="Formtyp">
        ${options.map((o) => `<option value="${esc(o.value)}" ${o.value === typeValue ? "selected" : ""}>${esc(o.label)}</option>`).join("")}
      </select>
      <div class="comp-npair" title="${esc(spec.n_label || "n")}-Bereich">
        <span>${esc(spec.n_label || "n")}</span><input class="comp-nmin" type="number" min="${spec.n_min ?? 1}" max="${spec.n_max ?? 7}" step="1" value="${nMin}"><i>–</i><input class="comp-nmax" type="number" min="${spec.n_min ?? 1}" max="${spec.n_max ?? 7}" step="1" value="${nMax}">
      </div>
      <button class="row-del" type="button" title="Form entfernen" aria-label="Form entfernen">×</button>
    </div>
    <div class="comp-fields">
      <label><span>Anzahl</span><div class="pair">
        <input class="comp-cmin" type="number" min="0" max="64" step="1" value="${row.count_min}" title="Anzahl min">
        <input class="comp-cmax" type="number" min="0" max="64" step="1" value="${row.count_max}" title="Anzahl max">
      </div></label>
      <label><span>Größe</span><div class="pair">
        <input class="comp-smin" type="number" min="0.05" max="12" step="0.05" value="${row.size_min}" title="Größe min">
        <input class="comp-smax" type="number" min="0.05" max="12" step="0.05" value="${row.size_max}" title="Größe max">
      </div></label>
      <label><span>Modus</span>
        <select class="comp-mode" title="Oberfläche oder Volumen">
          <option value="surface" ${row.mode === "surface" ? "selected" : ""}>Fläche</option>
          <option value="volume" ${row.mode === "volume" ? "selected" : ""} ${spec.supports_volume === false ? "disabled" : ""}>Volumen</option>
        </select>
      </label>
    </div>
  `;
  return el;
}

function renderComposition() {
  const list = $("#composition-list");
  if (!list || !state.config) return;
  list.innerHTML = "";
  const rows = state.config.data.composition || [];
  rows.forEach((row, idx) => list.appendChild(makeCompRow(row, idx)));
  updateAutoMixUI();
  updateCompSummary();
}

function readComposition() {
  return $$("#composition-list .comp-row").map((row, idx) => {
    const type = $(".comp-type", row).value;
    const spec = state.shapes?.specs?.[type] || {};
    const lo = spec.n_min ?? 1;
    const hi = spec.n_max ?? 7;
    const nMin = clamp(toInt($(".comp-nmin", row)?.value, spec.n_default ?? 2), lo, hi);
    const nMax = clamp(toInt($(".comp-nmax", row)?.value, spec.n_default ?? 2), lo, hi);
    return {
      type,
      n: Math.max(nMin, nMax),
      n_min: nMin,
      n_max: nMax,
      count_min: clamp(toInt($(".comp-cmin", row).value, 1), 0, 64),
      count_max: clamp(toInt($(".comp-cmax", row).value, 1), 0, 64),
      size_min: clamp(toFloat($(".comp-smin", row).value, 0.7), 0.05, 100),
      size_max: clamp(toFloat($(".comp-smax", row).value, 1.0), 0.05, 100),
      mode: $(".comp-mode", row).value,
    };
  });
}

function bettiFor(kind, mode, n = 2) {
  const spec = state.shapes?.specs?.[kind];
  if (!spec) return [0, 0, 0];
  const value = Number(n) || 2;
  if (kind === "ntorus") {
    if (mode === "surface") return [1, value, (value * (value - 1)) / 2];
    return [1, 1, 0];
  }
  if (kind === "chain") return [value, 2 * value, value];
  if (kind === "pants") return [1, value - 1, 0];
  if (kind === "genus") return [1, 2 * value, 1];
  if (kind === "hopf") return [2, 4, 2];
  if (kind === "borromean") return [3, 6, 3];
  if (kind === "torusknot") return [1, 1, 0];
  return mode === "volume" ? spec.betti_volume : spec.betti_surface;
}

function updateCompSummary() {
  if (!state.shapes) return;
  const el = $("#comp-summary");
  if (!el) return;
  if ($("#auto-mix")?.checked) {
    const rows = readComposition();
    el.textContent = `Auto-Mix zieht aus ${rows.length} Zeile${rows.length === 1 ? "" : "n"}; Anzahlen & Größen variieren innerhalb der Ranges.`;
    return;
  }
  const rows = readComposition();
  let minTotal = 0;
  let maxTotal = 0;
  let fixed = true;
  const total = [0, 0, 0];
  for (const row of rows) {
    minTotal += row.count_min;
    maxTotal += row.count_max;
    if (row.count_min !== row.count_max) fixed = false;
    if (row.n_min !== row.n_max) fixed = false;
    const b = bettiFor(row.type, row.mode, row.n_max ?? row.n);
    for (let i = 0; i < 3; i++) total[i] += b[i] * row.count_max;
  }
  if (fixed) {
    el.textContent = `${maxTotal} Instanz${maxTotal === 1 ? "" : "en"} · erwartet b = (${total.join(", ")})`;
  } else {
    el.textContent = `${minTotal}–${maxTotal} Instanzen · Betti variiert mit der Probe.`;
  }
  renderTypeLegend();
}

function hydrateForm() {
  const cfg = state.config;
  if (!cfg) return;
  $("#n-points").value = cfg.data.n_points;
  $("#dataset-size").value = cfg.data.dataset_size ?? 200;
  $("#seed").value = cfg.data.seed;
  $("#auto-mix").checked = !!cfg.data.auto_mix;
  renderComposition();

  $("#encoder").value = cfg.net.encoder || "deepsets";
  $("#encoder-width").value = cfg.net.encoder_width ?? 64;
  updateEncoderUI();
  setArchMode("manual");
  $("#layers-min").value = cfg.net.layers_min;
  $("#layers-max").value = cfg.net.layers_max;
  $("#width-min").value = cfg.net.width_min;
  $("#width-max").value = cfg.net.width_max;
  $("#activation").value = cfg.net.activation;
  renderLayerEditor(cfg.net.manual_widths || [], cfg.net.layer_activations || []);

  setSlider("#rot-jitter", "#rot-val", cfg.data.rotate_jitter, true);
  setSlider("#scale-jitter", "#scale-val", cfg.data.scale_jitter, true);
  setSlider("#deform", "#deform-val", cfg.data.deform, true);
  setSlider("#stretch", "#stretch-val", cfg.data.stretch ?? 0, true);
  setSlider("#noise", "#noise-val", cfg.data.noise, true);
  setSlider("#new-ratio", "#new-ratio-val", cfg.data.new_ratio ?? 0.2, true);
  $("#refresh-rate").value = cfg.data.refresh_rate ?? 0.01;
  const startMax = $("#start-buffer-max");
  if (startMax) startMax.value = cfg.data.dataset_size ?? 200;
  const startNew = $("#start-new-ratio");
  if (startNew) startNew.value = Math.round((cfg.data.new_ratio ?? 0.2) * 100);

  $("#optimizer").value = cfg.train.optimizer;
  $("#loss").value = cfg.train.loss;
  $("#lr").value = cfg.train.lr;
  $("#batch-size").value = cfg.train.batch_size;
  $("#batch-size-quick").value = cfg.train.batch_size;
  $("#val-every").value = cfg.train.val_every;
  $("#val-size").value = cfg.train.val_size;
  $("#steps-per-sec").value = cfg.train.steps_per_sec;
  $("#weight-decay").value = cfg.train.weight_decay;
  $("#grad-clip").value = cfg.train.grad_clip;
  $("#val-augment").checked = cfg.train.val_augment !== false;

  updateInDim();
  updateAutoMixUI();
  updateCompSummary();
  renderTypeLegend();
  $("#m-train-sub").textContent = cfg.train.loss.toUpperCase();
  $("#m-val-sub").textContent = `alle ${cfg.train.val_every}`;
}

function setSlider(inputSel, labelSel, value, percent) {
  const input = $(inputSel);
  const label = $(labelSel);
  if (!input) return;
  input.value = value;
  if (label) label.textContent = percent ? `${Math.round(value * 100)}%` : value;
}

function collectConfig() {
  const base = state.config ? JSON.parse(JSON.stringify(state.config)) : {};
  const composition = readComposition();
  const editorWidths = readLayerEditor();
  const manualRaw = $("#manual-widths").value.trim();
  const manualWidths = editorWidths.length
    ? editorWidths
    : (manualRaw
      ? manualRaw.split(/[,\s]+/).map((v) => parseInt(v, 10)).filter(Number.isFinite)
      : []);
  return {
    ...base,
    data: {
      ...(base.data || {}),
      composition: composition.length ? composition : [{ type: "torus", count_min: 1, count_max: 1, size_min: 0.7, size_max: 1.0, mode: "surface", n: 2 }],
      auto_mix: $("#auto-mix").checked,
      n_points: clamp(toInt($("#n-points").value, 128), 32, 4096),
      dataset_size: clamp(toInt($("#dataset-size").value, 200), 1, 512),
      new_ratio: clamp(toFloat($("#new-ratio").value, 0.2), 0, 1),
      refresh_rate: clamp(toFloat($("#refresh-rate").value, 0.01), 0, 0.5),
      noise: clamp(toFloat($("#noise").value, 0), 0, 0.3),
      deform: clamp(toFloat($("#deform").value, 0), 0, 1),
      stretch: clamp(toFloat($("#stretch").value, 0), 0, 1),
      rotate_jitter: clamp(toFloat($("#rot-jitter").value, 1), 0, 1),
      scale_jitter: clamp(toFloat($("#scale-jitter").value, 0.15), 0, 1),
      seed: clamp(toInt($("#seed").value, 7), 0, 2147483647),
    },
    net: {
      ...(base.net || {}),
      encoder: $("#encoder").value,
      encoder_width: clamp(toInt($("#encoder-width").value, 64), 8, 512),
      arch_mode: activeArchMode(),
      layers_min: clamp(toInt($("#layers-min").value, 0), 0, 6),
      layers_max: clamp(toInt($("#layers-max").value, 0), 0, 6),
      width_min: clamp(toInt($("#width-min").value, 8), 8, 2048),
      width_max: clamp(toInt($("#width-max").value, 8), 8, 2048),
      manual_widths: manualWidths,
      layer_activations: readLayerActivations(),
      activation: $("#activation").value,
    },
    train: {
      ...(base.train || {}),
      optimizer: $("#optimizer").value,
      loss: $("#loss").value,
      lr: clamp(toFloat($("#lr").value, 1e-3), 1e-8, 1),
      batch_size: clamp(toInt($("#batch-size").value, 32), 1, 512),
      val_every: clamp(toInt($("#val-every").value, 25), 1, 2000),
      val_size: clamp(toInt($("#val-size").value, 32), 16, 2048),
      val_augment: $("#val-augment").checked,
      steps_per_sec: clamp(toFloat($("#steps-per-sec").value, 0), 0, 2000),
      weight_decay: clamp(toFloat($("#weight-decay").value, 0), 0, 0.1),
      grad_clip: clamp(toFloat($("#grad-clip").value, 1), 0, 100),
    },
  };
}

async function saveConfig(cfg) {
  const res = await api("/api/config", cfg);
  if (res.config) state.config = res.config;
  if (res.snapshot) applySnapshot(res.snapshot);
  updateInDim();
  updateCompSummary();
  return res;
}

async function pushConfig() {
  if (!state.config) return;
  if (state.pushing) {
    state.pushPending = true;
    return;
  }
  state.pushing = true;
  try {
    await saveConfig(collectConfig());
  } catch (err) {
    toast(err.message || "Konfiguration ungültig", true);
  } finally {
    state.pushing = false;
    if (state.pushPending) {
      state.pushPending = false;
      pushConfig();
    }
  }
}
const pushConfigSoon = debounce(pushConfig, 180);

function buildPresets() {
  const grid = $("#preset-grid");
  if (!grid) return;
  grid.innerHTML = PRESETS.map((preset) => `
    <button class="preset-btn ${state.activePreset === preset.id ? "active" : ""}" type="button" data-id="${preset.id}">
      <strong>${esc(preset.label)}</strong>
      <small>${esc(preset.hint)}</small>
    </button>
  `).join("");
}

function presetSummary(preset) {
  const counts = new Map();
  for (const row of preset.data.composition || []) {
    const label = typeShort(row.type);
    const count = row.count_min === row.count_max ? String(row.count_min) : `${row.count_min}–${row.count_max}`;
    counts.set(label, `${count}× ${label}`);
  }
  return [...counts.values()].join(" · ");
}

function buildStartPresets() {
  const grid = $("#start-presets");
  if (!grid) return;
  grid.innerHTML = PRESETS.map((preset) => {
    const kinds = [...new Set((preset.data.composition || []).map((row) => row.type))];
    return `<button class="start-card" type="button" data-id="${preset.id}">
      <div class="start-card-top"><span class="start-dots">${kinds.map((kind) => `<i class="start-dot" style="background:${typeColor(kind)};color:${typeColor(kind)}"></i>`).join("")}</span><strong>${esc(preset.label)}</strong></div>
      <p>${esc(preset.hint)}</p>
      <div class="start-card-meta">${esc(presetSummary(preset))}</div>
      <span class="start-card-go">→ Training</span>
    </button>`;
  }).join("");
}

async function applyDataset(label, data, options = {}, presetId = null) {
  if (!state.config) return;
  const cfg = JSON.parse(JSON.stringify(state.config));
  cfg.data = { ...cfg.data, ...data };
  state.config = cfg;
  state.activePreset = presetId;
  hydrateForm();
  buildPresets();
  try {
    await saveConfig(cfg);
    if (options.reset) {
      const began = performance.now();
      beginStartup("model", `Datenset „${label}“ wird vorbereitet …`);
      const reset = await api("/api/session/reset", {});
      state.history = [];
      state.lastStep = -1;
      state.logs = [];
      state.focusSlot = null;
      applySnapshot(reset);
      renderSampleLog();
      finishStartup(began);
    }
    if (options.goTraining) activateTab("train");
    toast(`Datenset „${label}“ geladen – Training starten`);
  } catch (err) {
    toast(err.message || "Preset konnte nicht geladen werden", true);
    hideStartup();
  }
}

async function applyPreset(id, options = {}) {
  const preset = PRESETS.find((entry) => entry.id === id);
  if (!preset) return;
  await applyDataset(preset.label, preset.data, options, id);
}

const TORUS_MIX_MAX = 5;

function torusMixInputs() {
  return {
    max: clamp(toInt($("#torus-max")?.value, TORUS_MIX_MAX), 1, TORUS_MIX_MAX),
    points: clamp(toInt($("#torus-points")?.value, 160), 64, 1024),
  };
}

function torusMixData(countMin, countMax, points) {
  return {
    ...state.config.data,
    n_points: points,
    auto_mix: false,
    composition: [presetRow("torus", countMin, countMax)],
    noise: 0,
    deform: 0,
    stretch: 0,
    rotate_jitter: 1,
    scale_jitter: 0.15,
  };
}

function renderTorusGallery() {
  const gallery = $("#torus-gallery");
  if (!gallery) return;
  const samples = state.torusMix.samples;
  if (!samples.length) {
    gallery.innerHTML = `<div class="torus-card empty">Keine Proben erzeugt.</div>`;
    return;
  }
  gallery.innerHTML = samples.map((sample, idx) => {
    const count = idx + 1;
    const betti = sample.betti || [];
    const points = fmtInt(sample.source_points || sample.points?.length / 3 || 0);
    return `<button class="torus-card" type="button" data-count="${count}" title="Komposition: ${count} × Torus · Betti-Zahlen automatisch aus der Komposition berechnet">
      <canvas data-index="${idx}"></canvas>
      <div class="torus-card-head"><b>${count}× T²</b><span>${betti.join(" / ")}</span></div>
      <div class="torus-card-betti">b = [${betti.join(", ")}] · ${points} Punkte</div>
      <small>Klick lädt ${count === 1 ? "1 Torus" : `${count} Tori`} ins Training</small>
    </button>`;
  }).join("");
  $$(".torus-card canvas", gallery).forEach((canvas) => {
    const sample = samples[toInt(canvas.dataset.index, -1)];
    if (sample) drawMiniSample(canvas, sample);
  });
}

async function refreshTorusMix() {
  const gallery = $("#torus-gallery");
  const status = $("#torus-mix-status");
  const load = $("#torus-load-mix");
  if (!gallery || !state.config) return;
  const { max, points } = torusMixInputs();
  if (load) load.textContent = `Mix 1–${max} als Datenset laden →`;
  const token = ++state.torusMix.request;
  state.torusMix.samples = [];
  gallery.innerHTML = `<div class="torus-card empty">Punktwolken werden erzeugt …</div>`;
  if (status) status.textContent = "erzeugt …";
  try {
    const batches = await Promise.all(Array.from({ length: max }, (_, idx) => api("/api/samples/generate", {
      data: torusMixData(idx + 1, idx + 1, points),
      count: 1,
      seed: state.torusMix.seed + idx * 101,
      augment: true,
    })));
    if (token !== state.torusMix.request) return;
    state.torusMix.samples = batches.flatMap((batch) => Array.isArray(batch.samples) ? batch.samples : []);
    renderTorusGallery();
    if (status) status.textContent = `${max} Proben · ${points} Punkte`;
  } catch (err) {
    if (token !== state.torusMix.request) return;
    gallery.innerHTML = `<div class="torus-card empty">${esc(err.message || "Erzeugung fehlgeschlagen")}</div>`;
    if (status) status.textContent = "Fehler";
  }
}

async function saveModel() {
  try {
    const res = await fetch("/api/model/export");
    if (!res.ok) {
      let detail = res.statusText;
      try { const data = await res.json(); detail = data.detail || detail; } catch (_) { /* ignore */ }
      throw new Error(detail);
    }
    const blob = await res.blob();
    const disposition = res.headers.get("Content-Disposition") || "";
    const match = disposition.match(/filename="([^"]+)"/);
    const filename = match ? match[1] : "topolab-model.topo.npz";
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
    $("#model-state").textContent = `gespeichert · ${new Date().toLocaleTimeString("de-DE")}`;
    toast("Modell gespeichert");
  } catch (err) {
    toast(err.message || "Modell konnte nicht gespeichert werden", true);
  }
}

async function loadModelFile(file) {
  const startupBegan = performance.now();
  beginStartup("model", "Modell und Datensatz werden geladen …");
  try {
    const buffer = await file.arrayBuffer();
    const res = await fetch("/api/model/import", {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: buffer,
    });
    if (!res.ok) {
      let detail = res.statusText;
      try { const data = await res.json(); detail = data.detail || detail; } catch (_) { /* ignore */ }
      throw new Error(detail);
    }
    const data = await res.json();
    state.config = data.config;
    state.backend = data.backend || state.backend;
    state.history = Array.isArray(data.history) ? data.history : [];
    state.lastStep = state.history.length ? Number(state.history[state.history.length - 1][0]) : -1;
    state.sampleId = -1;
    state.focusSlot = null;
    state.logs = [];
    state.activePreset = null;
    state.mechanism = null;
    state.mechanismHistory = [];
    state.mechanismEvents = [];
    hydrateForm();
    buildPresets();
    setBackend(state.backend);
    applySnapshot(data.snapshot, { initial: true });
    renderSampleLog();
    renderMechanismEvents();
    renderMechanismTimeline();
    const mechStatus = $("#mechanism-status");
    if (mechStatus) mechStatus.textContent = "nicht berechnet";
    $("#model-state").textContent = `geladen · ${file.name}`;
    toast("Modell, Architektur und Verlauf geladen");
  } catch (err) {
    toast(err.message || "Modell konnte nicht geladen werden", true);
  } finally {
    finishStartup(startupBegan);
  }
}

/* --------------------------------------------------------------- tabs/lab */
const TAB_NAMES = ["start", "data", "model", "train", "test", "analysis", "models"];

function activateTab(name) {
  if (!TAB_NAMES.includes(name)) return;
  if (name !== "analysis" && state.analysis.cycle.active) setAnalysisCycle(false);
  state.activeTab = name;
  $$(".tab-btn").forEach((btn) => btn.classList.toggle("active", btn.dataset.tab === name));
  $$(".tab-panel").forEach((panel) => panel.classList.toggle("active", panel.id === `tab-${name}`));
  if (name === "train") {
    const snapshot = state.snapshot;
    if (snapshot) {
      renderDataset(state.datasetCache, snapshot);
      let hero = snapshot.sample;
      let focused = false;
      if (state.focusSlot != null) {
        const item = state.datasetCache.find((sample) => sample.slot === state.focusSlot);
        if (item) { hero = item; focused = true; }
      }
      if (hero) {
        state.sampleId = String(hero.id);
        renderSample(hero, snapshot, { log: false, focus: focused });
      }
      renderSampleLog();
      state.chartDirty = true;
    }
  } else if (name === "analysis") {
    const datasetCount = state.snapshot?.dataset?.length || 0;
    if (state.focusSlot != null && state.focusSlot < datasetCount) {
      state.analysis.sample = state.focusSlot;
    }
    populateAnalysisSamples();
    renderConfusion($("#confusion-grid"), state.snapshot?.confusion);
    renderAnalysisOverview();
    renderErrorExplorer();
    activateAnalysisTab(state.analysis.subtab || "overview");
    if (!datasetCount) {
      setAnalysisStatus("Trainingsbuffer leer");
      const empty = $("#analysis-empty");
      if (empty) { empty.textContent = "Starte zuerst ein Training."; empty.classList.remove("hidden"); }
      return;
    }
    refreshAnalysis(true);
    if (state.snapshot?.running) scheduleMechanismRefresh(true);
    else if (!state.mechanism && (state.snapshot?.step || 0) > 0) refreshMechanism();
  } else if (name === "models") {
    updateModelDetails();
  }
  renderMiniLoss();
}

async function refreshMechanism(force = false, quality = null) {
  if (state.mechanismLoading) {
    state.mechanismPendingQuality = quality || state.mechanismQuality;
    return;
  }
  state.mechanismLoading = true;
  state.mechanismLast = performance.now();
  const status = $("#mechanism-status");
  const selectedQuality = quality || state.mechanismQuality || "auto";
  if (status) status.textContent = `berechne … (${selectedQuality === "auto" ? (state.snapshot?.running ? "schnell" : "tief") : selectedQuality})`;
  try {
    const res = await fetch(`/api/mechanism?quality=${encodeURIComponent(selectedQuality)}`);
    if (!res.ok) {
      let detail = res.statusText;
      try { const data = await res.json(); detail = data.detail || detail; } catch (_) { /* ignore */ }
      throw new Error(detail);
    }
    const data = await res.json();
    state.mechanism = data;
    recordMechanism(data);
    renderMechanism(data);
    renderMechanismMethod(data);
    if (status) {
      const perf = data.compute_ms == null ? "" : ` · ${Number(data.compute_ms).toFixed(0)} ms${data.cached ? " cache" : ""}`;
      status.textContent = `Schritt ${data.step} · ${data.n} Beispiele · ${data.n_layers || data.rows.length} Layer · ${data.quality || "auto"}${perf}`;
    }
  } catch (err) {
    if (status) status.textContent = err.message || "fehlgeschlagen";
    toast(err.message || "Mechanik-Analyse fehlgeschlagen", true);
  } finally {
    state.mechanismLoading = false;
    const pending = state.mechanismPendingQuality;
    state.mechanismPendingQuality = null;
    if (pending && state.activeTab === "analysis") {
      refreshMechanism(true, pending);
    }
  }
}

function renderMechanism(data) {
  const insight = $("#mechanism-insight");
  if (insight) insight.innerHTML = esc(data.insight).replace(/\n/g, "<br>");
  renderMechanismJourney(data);
  const rows = data.rows || [];
  const best = data.best_layer_id;
  const table = $("#mechanism-table");
  if (table) {
    table.innerHTML = `<table><thead><tr><th>Layer</th><th>Stage</th><th>Shape</th><th>MAE b₀</th><th>b₁</th><th>b₂</th><th>Exact</th><th>kNN</th><th>R²</th><th>eff.dim</th></tr></thead><tbody>` +
      rows.map((row) => {
        const mae = row.probe_mae.map((v) => v == null ? "–" : v.toFixed(2)).join("</td><td>");
        const cls = row.probe_mae_mean != null && row.probe_mae_mean < 0.25 ? "probe-good" : "probe-bad";
        return `<tr class="layer-row ${row.id === best ? "best" : ""}" data-focus-layer="${esc(row.id)}" data-help="${esc(row.label)} · Probe-MAE b₀/b₁/b₂ = ${row.probe_mae.map((v) => v == null ? "–" : Number(v).toFixed(2)).join(" / ")} · Exact ${row.probe_exact == null ? "–" : `${Math.round(100 * row.probe_exact)}%`} · Klick öffnet diese Schicht."><td>${esc(row.label)}</td><td>${esc(row.stage || "layer")}</td><td>${row.shape.join("×")}</td><td>${mae}</td><td class="${cls}">${row.probe_exact == null ? "–" : (100 * row.probe_exact).toFixed(0) + "%"}</td><td>${row.knn_mae == null ? "–" : row.knn_mae.toFixed(2)}</td><td>${row.probe_r2 == null ? "–" : row.probe_r2.toFixed(2)}</td><td>${row.effective_rank.toFixed(1)}</td></tr>`;
      }).join("") + `</tbody></table>`;
  }
  const canvas = $("#mechanism-cka");
  if (canvas && data.cka) {
    const { ctx, w, h } = fitCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    const labels = data.layer_labels || [];
    const n = labels.length;
    const left = 84, bottom = 40, top = 8, right = 8;
    const cw = (w - left - right) / Math.max(1, n);
    const ch = (h - top - bottom) / Math.max(1, n);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        const v = clamp(data.cka[i][j] || 0, 0, 1);
        ctx.fillStyle = `rgba(${Math.round(34 + 210 * (1 - v))}, ${Math.round(100 + 140 * v)}, ${Math.round(180 - 60 * v)}, ${0.18 + 0.8 * v})`;
        ctx.fillRect(left + j * cw, top + i * ch, cw - 1, ch - 1);
      }
    }
    ctx.fillStyle = "rgba(148,163,184,.65)"; ctx.font = "7px ui-monospace, monospace";
    labels.forEach((label, idx) => {
      ctx.save();
      ctx.translate(8, top + (idx + 0.5) * ch);
      ctx.fillText(label.slice(0, 18), 0, 2);
      ctx.restore();
    });
    ctx.save(); ctx.translate(left + (n * cw) / 2, h - 14); ctx.fillText("Layer (Spalte) → · CKA: dunkel = unähnlich, neon = ähnlich", -110, 0); ctx.restore();
    ctx.save(); ctx.translate(10, top + (n * ch) / 2); ctx.rotate(-Math.PI / 2); ctx.fillText("Layer (Zeile) →", -34, 0); ctx.restore();
  }
  const atlas = $("#mechanism-atlas");
  if (atlas) {
    const units = data.atlas?.units || [];
    atlas.innerHTML = [0, 1, 2].map((dim) => {
      const items = units.filter((u) => u.dim === dim).slice(0, 6);
      return `<div class="atlas-block"><h4>Top-Units für ${["b₀", "b₁", "b₂"][dim]}</h4>${items.map((u) => {
        const width = Math.min(100, Math.abs(u.corr) * 100);
        const dimColor = ["#22d3ee", "#f472b6", "#fbbf24"][dim];
        return `<div class="atlas-row"><span>#${u.unit}</span><span class="bar"><i style="width:${width}%;background:${dimColor}"></i></span><b style="color:${dimColor}">${u.corr.toFixed(2)}</b></div>`;
      }).join("") || '<div class="empty-small">–</div>'}</div>`;
    }).join("");
  }
  renderAnalysisOverview();
  renderMethodCharts(data);
  renderFlightProgress(data);
  if (state.activeTab === "analysis" && state.analysis.subtab === "flight") drawFlight();
  if (state.activeTab === "analysis" && state.analysis.subtab === "circuit") drawCircuit();
}

function recordMechanism(data) {
  const rows = data.rows || [];
  if (!rows.length) return;
  const outputRow = rows.find((row) => row.id === "out") || rows[rows.length - 1];
  const bestRow = rows.reduce((best, row) => {
    const value = row.probe_mae_mean;
    return value != null && (best.probe_mae_mean == null || value < best.probe_mae_mean) ? row : best;
  }, rows[0]);
  const dims = (data.best_by_dim || []).map((item) => item.mae);
  const entry = {
    step: data.step,
    outputMae: outputRow?.probe_mae_mean ?? null,
    bestMae: bestRow?.probe_mae_mean ?? null,
    bestLayer: bestRow?.label || "–",
    dims,
    bestByDim: data.best_by_dim || [],
    dataExact: data.data_exact ?? null,
    outputExact: data.output_exact ?? outputRow?.probe_exact ?? null,
    phase: data.phase || "early",
  };
  const history = state.mechanismHistory;
  if (history.length && data.step < history[history.length - 1].step) {
    history.length = 0;
    state.mechanismEvents.length = 0;
  }
  const previous = history[history.length - 1];
  if (previous && previous.step === entry.step) {
    history[history.length - 1] = entry;
  } else {
    if (previous) {
      const events = state.mechanismEvents;
      (entry.bestByDim || []).forEach((item, idx) => {
        const before = previous.dims?.[idx];
        if (before != null && item.mae != null && before - item.mae > 0.08) {
          events.unshift({ step: entry.step, text: `${item.label}-Probe springt: ${before.toFixed(2)} → ${item.mae.toFixed(2)} (${item.layer})` });
        }
      });
      if (previous.outputMae != null && entry.outputMae != null && previous.outputMae - entry.outputMae > 0.08) {
        events.unshift({ step: entry.step, text: `Output-Probe verbessert: ${previous.outputMae.toFixed(2)} → ${entry.outputMae.toFixed(2)}` });
      }
      if (previous.bestLayer !== entry.bestLayer) {
        events.unshift({ step: entry.step, text: `Beste Repräsentation wandert: ${previous.bestLayer} → ${entry.bestLayer}` });
      }
      if (previous.dataExact != null && entry.dataExact != null) {
        [[0.5, "50 %"], [0.8, "80 %"], [0.95, "95 %"]].forEach(([threshold, label]) => {
          if (previous.dataExact < threshold && entry.dataExact >= threshold) {
            events.unshift({ step: entry.step, text: `Meilenstein: ${label} des Buffers exakt (${entry.dataExact.toFixed(2)})` });
          }
        });
      }
      if (events.length > 16) events.length = 16;
    }
    history.push(entry);
    if (history.length > 400) history.shift();
  }
  renderMechanismTimeline();
  renderMechanismEvents();
}

function renderMechanismEvents() {
  const wrap = $("#mechanism-events");
  if (!wrap) return;
  if (!state.mechanismEvents.length) {
    wrap.innerHTML = `<div class="empty-small">Noch keine Sprünge erkannt – Live-Analyse sammelt Messpunkte.</div>`;
    return;
  }
  wrap.innerHTML = state.mechanismEvents.map((event) => `<div class="mechanism-event"><b>Step ${event.step}</b> · ${esc(event.text)}</div>`).join("");
}

function renderMechanismTimeline() {
  const canvas = $("#mechanism-timeline");
  if (!canvas) return;
  const { ctx, w, h } = fitCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  const history = state.mechanismHistory;
  if (history.length < 2) {
    ctx.fillStyle = "rgba(148,163,184,.6)";
    ctx.font = "10px ui-monospace, monospace";
    ctx.fillText("Sammle Probe-Messpunkte während des Trainings …", 12, h / 2);
    const info = $("#mechanism-timeline-info");
    if (info) info.textContent = history.length ? `${history.length} Messpunkt` : "–";
    return;
  }
  const series = [
    { key: "outputMae", color: "#22d3ee", label: "Output" },
    { key: "bestMae", color: "#a3e635", label: "beste Schicht" },
  ];
  const all = [];
  history.forEach((entry) => {
    series.forEach((s) => { if (entry[s.key] != null) all.push(entry[s.key]); });
    (entry.dims || []).forEach((v) => { if (v != null) all.push(v); });
  });
  if (!all.length) return;
  const xMin = history[0].step, xMax = history[history.length - 1].step;
  const yMax = Math.max(0.15, ...all) * 1.08;
  const padL = 28, padR = 8, padT = 7, padB = 15;
  const plotW = w - padL - padR, plotH = h - padT - padB;
  const px = (step) => padL + ((step - xMin) / Math.max(1, xMax - xMin)) * plotW;
  const py = (value) => padT + (1 - value / yMax) * plotH;
  const phaseFill = { early: "rgba(251,113,133,.035)", fitting: "rgba(251,191,36,.04)", solved: "rgba(163,230,53,.05)" };
  history.forEach((entry, index) => {
    if (!index) return;
    const prev = history[index - 1];
    ctx.fillStyle = phaseFill[prev.phase] || "transparent";
    ctx.fillRect(px(prev.step), padT, Math.max(1, px(entry.step) - px(prev.step)), plotH);
  });
  ctx.strokeStyle = "rgba(148,163,184,.1)";
  for (let i = 0; i <= 3; i++) {
    const y = padT + (i / 3) * plotH;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
    ctx.fillStyle = "rgba(148,163,184,.55)"; ctx.font = "8px ui-monospace, monospace";
    ctx.fillText((yMax * (1 - i / 3)).toFixed(2), 2, y + 3);
  }
  ["#f472b6", "#a78bfa", "#fbbf24"].forEach((color, dim) => {
    const points = history.filter((entry) => entry.dims?.[dim] != null);
    if (!points.length) return;
    ctx.beginPath();
    points.forEach((entry, idx) => {
      const x = px(entry.step), y = py(entry.dims[dim]);
      if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = color; ctx.lineWidth = 1; ctx.globalAlpha = 0.7; ctx.stroke(); ctx.globalAlpha = 1;
  });
  series.forEach((s) => {
    const points = history.filter((entry) => entry[s.key] != null);
    if (!points.length) return;
    ctx.beginPath();
    points.forEach((entry, idx) => {
      const x = px(entry.step), y = py(entry[s.key]);
      if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = s.color; ctx.lineWidth = 1.6; ctx.shadowColor = s.color; ctx.shadowBlur = 6; ctx.stroke(); ctx.shadowBlur = 0;
  });
  state.mechanismEvents.forEach((event) => {
    const x = px(event.step);
    ctx.strokeStyle = "rgba(163,230,53,.25)"; ctx.setLineDash([2, 3]);
    ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, h - padB); ctx.stroke(); ctx.setLineDash([]);
  });
  ctx.fillStyle = "rgba(148,163,184,.65)";
  ctx.font = "8px ui-monospace, monospace";
  ctx.fillText("Step →", w - padR - 32, h - 4);
  ctx.save();
  ctx.translate(8, padT + 44);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("MAE ↓", 0, 0);
  ctx.restore();
  const info = $("#mechanism-timeline-info");
  if (info) info.textContent = `${history.length} Messpunkte · Step ${history[0].step}–${history[history.length - 1].step}`;
}

function renderMechanismMethod(data) {
  const box = $("#mechanism-method-text");
  if (!box || !data) return;
  const method = state.mechanismMethod;
  const rows = data.rows || [];
  const out = rows.find((row) => row.id === "out") || rows[rows.length - 1];
  const best = rows.reduce((a, b) => (b.probe_mae_mean != null && (a.probe_mae_mean == null || b.probe_mae_mean < a.probe_mae_mean) ? b : a), rows[0]);
  const dimText = (data.best_by_dim || []).map((item) => `<b>${item.label}</b> aus ${esc(item.layer)} (MAE ${item.mae.toFixed(2)})`).join(" · ");
  let html = "";
  if (method === "linear") {
    html = `Ein <b>Ridge-Probe</b> liest die Betti-Zahlen linear aus jeder Schicht (5-fold CV, ${data.n} Beispiele). Output: MAE <b>${(out?.probe_mae_mean ?? 0).toFixed(3)}</b>, Exact ${(100 * (out?.probe_exact ?? 0)).toFixed(0)}%. Beste Schicht: <b>${esc(best?.label || "–")}</b>. ${dimText}.`;
  } else if (method === "knn") {
    html = `<b>kNN-Probe</b>: ähnliche Aktivierungen sollen ähnliche Betti-Zahlen haben. Output kNN-MAE <b>${(out?.knn_mae ?? 0).toFixed(3)}</b> vs. linear ${(out?.probe_mae_mean ?? 0).toFixed(3)}. Ist kNN besser, ist die Information lokal/nichtlinear kodiert; ist linear besser, liegt sie als Richtung im Raum.`;
  } else if (method === "cka") {
    let hi = { value: -1, a: 0, b: 0 };
    (data.cka || []).forEach((row, i) => row.forEach((value, j) => { if (i !== j && value > hi.value) hi = { value, a: i, b: j }; }));
    const labels = data.layer_labels || [];
    html = `<b>Lineare CKA</b> misst, wie ähnlich zwei Layer-Repräsentationen sind. Stärkste Ähnlichkeit: <b>${esc(labels[hi.a] || "?")} ↔ ${esc(labels[hi.b] || "?")}</b> (CKA ${hi.value.toFixed(2)}). Ein Sprung in der CKA-Matrix zeigt, wo das Netz eine neue Repräsentation aufbaut.`;
  } else if (method === "dim") {
    html = `<b>Effektive Dimension</b> (Participation Ratio) der besten Schicht <b>${esc(best?.label || "–")}</b>: <b>${(best?.effective_rank ?? 0).toFixed(2)}</b> von ${best?.shape?.[1] ?? "?"} Dimensionen. Niedrig = komprimiert; hoch = verteilt. Participation: ${(best?.participation ?? 0).toFixed(2)}.`;
  } else if (method === "tda") {
    const tda = state.analysis.data?.tda;
    html = tda?.available
      ? `<b>TDA (Vietoris–Rips)</b> auf der aktuellen Layer-Sonde: Betti <b>[${tda.betti.join(", ")}]</b> bei ε=${Number(tda.epsilon).toFixed(3)}. Wechsle im Layer-Labor Quelle/Layer, um die Topologie der Repräsentation über die Tiefe zu vergleichen.`
      : `<b>TDA</b>: ${esc(tda?.reason || "noch keine Layer-Sonde berechnet")}. Auf glibc installiert run.py ripser automatisch; auf musl bleibt TDA deaktiviert.`;
  } else {
    const sal = state.analysis.data?.saliency;
    html = sal
      ? `<b>Saliency ∂ŷ/∂x</b> für b${sal.output_index}: maximale Punkt-Wichtigkeit <b>${sal.max_importance.toFixed(3)}</b>. Die Pfeile im Rückprojektions-Canvas zeigen, welche Input-Punkte die Vorhersage treiben.`
      : `<b>Saliency</b>: Layer-Sonde oben ausführen; dort werden ∂ŷ/∂x und der Einfluss pro Punkt berechnet.`;
  }
  box.innerHTML = html;
}

function scheduleMechanismRefresh(force = false) {
  // Probe sweeps are expensive and only meaningful while the model is
  // changing. Paused/idle training must not trigger them automatically;
  // the "Mechanik analysieren" button still allows manual inspection.
  if (!state.snapshot?.running) return;
  if (!state.mechanismLive || state.activeTab !== "analysis" || state.mechanismLoading) return;
  const now = performance.now();
  const interval = state.mechanismQuality === "deep" ? 7000 : 4000;
  if (!force && now - (state.mechanismLast || 0) < interval) return;
  refreshMechanism(force, state.mechanismQuality === "auto" ? "fast" : state.mechanismQuality);
}

function bindMechanismControls() {
  $("#mechanism-refresh")?.addEventListener("click", () => refreshMechanism(true, state.mechanismQuality === "auto" ? "deep" : state.mechanismQuality));
  $("#mechanism-methods")?.addEventListener("click", (ev) => {
    const btn = ev.target.closest("button[data-method]");
    if (!btn) return;
    activateMechanismMethod(btn.dataset.method);
    if ((state.mechanismMethod === "tda" || state.mechanismMethod === "saliency") && !state.analysis.data) {
      refreshAnalysis(true);
    }
  });
  $("#mechanism-live")?.addEventListener("change", () => {
    state.mechanismLive = $("#mechanism-live").checked;
    if (state.mechanismLive) scheduleMechanismRefresh(true);
  });
  renderMechanismEvents();
  renderMechanismTimeline();
}

function bindTabs() {
  $$(".tab-btn").forEach((btn) => btn.addEventListener("click", () => activateTab(btn.dataset.tab)));
  $("#model-open-analysis")?.addEventListener("click", () => activateTab("analysis"));
}

function confusionHTML(confusion) {
  if (!confusion || !confusion.matrices) {
    return `<div class="empty-small">Noch keine Vorhersagen – Training starten.</div>`;
  }
  const labels = confusion.labels || [];
  const n = labels.length;
  const blocks = confusion.matrices.map((matrix, dim) => {
    const max = Math.max(1, ...matrix.flat());
    const correct = confusion.correct?.[dim] ?? 0;
    const total = confusion.total || 0;
    const head = [`<div class="cm-corner"></div>`, ...labels.map((label) => `<div class="cm-head">${label}</div>`)].join("");
    const rows = matrix.map((row, trueLabel) => {
      const cells = row.map((count, predLabel) => {
        const v = Math.max(0, Math.min(1, count / max));
        const cls = trueLabel === predLabel ? "diag" : "off";
        return `<div class="cm-cell ${count ? cls : ""}" data-dim="${dim}" data-true="${trueLabel}" data-pred="${predLabel}" data-count="${count}" data-help="b${dim}: wahr ${labels[trueLabel]} → vorhergesagt ${labels[predLabel]} · ${count} Beispiel(e)${count ? ". Klick filtert die Fehlerliste." : ""}" style="--v:${v.toFixed(3)}" title="wahr ${labels[trueLabel]} → vorhergesagt ${labels[predLabel]}: ${count}${count ? " · Klick filtert Beispiele" : ""}">${count || ""}</div>`;
      }).join("");
      return `<div class="cm-head">${labels[trueLabel]}</div>${cells}`;
    }).join("");
    return `<div class="confusion-block">
      <div class="confusion-title"><span>b${dim} · wahr ↓ / vorhergesagt →</span><b>${correct}/${total}</b></div>
      <div class="confusion-matrix" style="grid-template-columns:28px repeat(${n},minmax(0,1fr))">${head}${rows}</div>
    </div>`;
  }).join("");
  return blocks;
}

function renderConfusion(container, confusion) {
  if (!container) return;
  container.innerHTML = confusionHTML(confusion);
  if (container.id === "confusion-grid") {
    container.querySelectorAll(".cm-cell[data-dim]").forEach((cell) => {
      if (!toInt(cell.dataset.count, 0)) return;
      cell.classList.add("clickable");
      cell.addEventListener("click", () => {
        state.analysis.errorFilter = {
          dim: toInt(cell.dataset.dim, 0),
          trueValue: toInt(cell.dataset.true, 0),
          predValue: toInt(cell.dataset.pred, 0),
        };
        state.analysis.errorMode = "errors";
        renderErrorExplorer();
        scrollAnalysisSection("analysis-errors");
      });
    });
    const exact = $("#confusion-exact");
    if (exact && confusion) {
      exact.textContent = `Exact ${confusion.exact_correct}/${confusion.exact_total} · ${(100 * confusion.exact_correct / Math.max(1, confusion.exact_total)).toFixed(1)}%`;
    }
  }
}

function populateAnalysisSamples() {
  const select = $("#analysis-sample");
  if (!select) return;
  const dataset = state.snapshot?.dataset || [];
  const count = Math.max(1, dataset.length);
  state.analysis.sample = clamp(state.analysis.sample, 0, count - 1);
  if (select.options.length !== count) {
    select.innerHTML = Array.from({ length: count }, (_, idx) => `<option value="${idx}">Beispiel ${idx + 1}</option>`).join("");
  }
  select.value = String(state.analysis.sample);
}

function setAnalysisStatus(text, error = false) {
  const el = $("#analysis-status");
  if (!el) return;
  el.textContent = text;
  el.style.color = error ? "var(--rose)" : "";
}

function populateAnalysisLayers(catalog, source, selected) {
  const select = $("#analysis-layer");
  if (!select) return;
  const items = (catalog || []).filter((item) => item.source === source);
  const options = items.length ? items : (catalog || []).slice(0, 1);
  select.innerHTML = options.map((item) => `<option value="${esc(item.id)}">${esc(item.label)} · ${item.shape.join("×")}</option>`).join("");
  if (selected && options.some((item) => item.id === selected)) select.value = selected;
}

function setAnalysisBusy(busy) {
  const status = $("#analysis-status");
  if (status) {
    status.classList.toggle("busy", !!busy);
  }
  const page = $("#tab-analysis");
  if (page) page.classList.toggle("analysis-busy", !!busy);
}

function analysisRequestKey(analysis) {
  return [
    state.snapshot?.step ?? "x",
    analysis.sample,
    analysis.source,
    analysis.layer || "auto",
    analysis.maxdim,
    analysis.output,
    analysis.epsilon == null ? "auto" : Number(analysis.epsilon).toFixed(4),
  ].join("|");
}

async function refreshAnalysis(force = false, auto = false) {
  if (state.activeTab !== "analysis") return;
  const analysis = state.analysis;
  if (!state.snapshot?.dataset?.length) {
    setAnalysisStatus("Trainingsbuffer leer");
    renderAnalysisOverview();
    return;
  }
  const key = analysisRequestKey(analysis);
  if (!force) {
    if (analysis.loading && analysis.requestKey === key) return;
    if (analysis.lastKey === key && analysis.lastAt && performance.now() - analysis.lastAt < 900) return;
    if (auto && analysis.data && performance.now() - analysis.autoAt < 6000) return;
  }
  if (analysis.controller) {
    try { analysis.controller.abort(); } catch (_) { /* ignore */ }
  }
  analysis.requestId += 1;
  const requestId = analysis.requestId;
  const controller = new AbortController();
  analysis.controller = controller;
  analysis.requestKey = key;
  analysis.loading = true;
  analysis.lastAt = performance.now();
  if (auto) analysis.autoAt = analysis.lastAt;
  setAnalysisBusy(true);
  if (force || !analysis.data) setAnalysisStatus("berechne …");
  const params = new URLSearchParams({
    sample: String(analysis.sample),
    source: analysis.source,
    maxdim: String(analysis.maxdim),
    output: String(analysis.output),
  });
  if (analysis.layer) params.set("layer", analysis.layer);
  if (analysis.epsilon != null) params.set("epsilon", String(analysis.epsilon));
  try {
    const res = await fetch(`/api/analysis?${params}`, { signal: controller.signal });
    if (!res.ok) {
      let detail = res.statusText;
      try { const data = await res.json(); detail = data.detail || detail; } catch (_) { /* ignore */ }
      throw new Error(detail);
    }
    const data = await res.json();
    if (requestId !== analysis.requestId) return;
    analysis.data = data;
    analysis.catalog = data.layer_catalog;
    analysis.source = data.source;
    analysis.layer = data.layer_id;
    analysis.sample = data.sample.index;
    if (analysis.epsilon == null) analysis.epsilon = data.tda?.epsilon ?? data.tda?.suggestion ?? 0;
    $("#analysis-source").value = data.source;
    populateAnalysisLayers(data.layer_catalog, data.source, data.layer_id);
    const tdaMax = Math.max(
      Number(data.tda?.max_death) || 0,
      Number(data.tda?.epsilon) || 0,
      Number(analysis.epsilon) || 0,
      0.001,
    ) * 1.1;
    const slider = $("#analysis-epsilon");
    slider.max = String(Math.max(Number(slider.max) || 0.001, tdaMax));
    slider.value = String(analysis.epsilon);
    $("#analysis-eps-val").textContent = Number(analysis.epsilon).toFixed(4);
    renderAnalysis(data);
    renderAnalysisOverview();
    renderErrorExplorer();
    const perf = data.compute_ms == null ? "" : ` · ${Number(data.compute_ms).toFixed(0)} ms${data.cached ? " · cache" : ""}`;
    setAnalysisStatus(`Schritt ${data.step} · ${data.mode} · ${data.layer_id}${perf}`);
    analysis.lastKey = key;
  } catch (err) {
    if (err?.name === "AbortError") return;
    if (requestId !== analysis.requestId) return;
    setAnalysisStatus(err.message || "Analyse fehlgeschlagen", true);
    const empty = $("#analysis-empty");
    if (empty) { empty.textContent = err.message || "Analyse nicht verfügbar"; empty.classList.remove("hidden"); }
  } finally {
    if (requestId === analysis.requestId) {
      analysis.loading = false;
      analysis.controller = null;
      setAnalysisBusy(false);
    }
  }
}

function updateAnalysisCycleLabel() {
  const btn = $("#analysis-cycle");
  if (!btn) return;
  const analysis = state.analysis;
  const count = state.snapshot?.dataset?.length || 0;
  const active = !!analysis.cycle.active;
  btn.classList.toggle("active", active);
  btn.textContent = active ? `⏸ ${analysis.sample + 1}/${count}` : "▶ Auto";
  btn.title = active
    ? `Auto-Durchlauf · Beispiel ${analysis.sample + 1} von ${count} · Klick stoppt`
    : "Beispiele automatisch durchgehen";
}

function setAnalysisCycle(active) {
  const analysis = state.analysis;
  if (analysis.cycle.timer) {
    clearTimeout(analysis.cycle.timer);
    analysis.cycle.timer = null;
  }
  analysis.cycle.active = !!active;
  if (!active) {
    updateAnalysisCycleLabel();
    return;
  }
  const count = state.snapshot?.dataset?.length || 0;
  if (count < 2) {
    analysis.cycle.active = false;
    setAnalysisStatus("Auto braucht mindestens 2 Beispiele im Buffer", true);
    updateAnalysisCycleLabel();
    return;
  }
  const tick = () => {
    if (!analysis.cycle.active) return;
    const total = state.snapshot?.dataset?.length || 0;
    if (state.activeTab !== "analysis" || total < 2) {
      setAnalysisCycle(false);
      return;
    }
    if (analysis.loading) {
      analysis.cycle.timer = window.setTimeout(tick, 300);
      return;
    }
    analysis.sample = (analysis.sample + 1) % total;
    const select = $("#analysis-sample");
    if (select) {
      if (select.options.length !== total) populateAnalysisSamples();
      select.value = String(analysis.sample);
    }
    updateAnalysisCycleLabel();
    refreshAnalysis(true);
    analysis.cycle.timer = window.setTimeout(tick, analysis.cycle.interval);
  };
  updateAnalysisCycleLabel();
  analysis.cycle.timer = window.setTimeout(tick, analysis.cycle.interval);
}

function updateAnalysisAxesLabels(raw) {
  const names = raw ? ["x", "y", "z"] : ["PC1", "PC2", "PC3"];
  $$("#analysis-axes button[data-axes]").forEach((button) => {
    const axes = button.dataset.axes;
    button.textContent = axes === "3d"
      ? "3D"
      : `${names[Number(axes[0]) - 1]}×${names[Number(axes[1]) - 1]}`;
  });
  const wrap = $("#analysis-axes");
  if (wrap) wrap.title = raw
    ? "Echte 3D-Eingabekoordinaten · x/y/z, keine PCA"
    : "Wählt die projizierten Achsen. PC1/PC2/PC3 sind die drei Hauptvarianzrichtungen.";
}

function analysisLayerOptions() {
  return $$("#analysis-layer option").map((option) => option.value);
}

function focusAnalysisLayer(layerId, { scroll = true } = {}) {
  if (!layerId) return;
  const select = $("#analysis-layer");
  if (select) {
    const available = analysisLayerOptions();
    if (!available.includes(layerId)) return;
    select.value = layerId;
  }
  state.analysis.source = "examples";
  state.analysis.layer = layerId;
  state.analysis.epsilon = null;
  refreshAnalysis(true);
  if (scroll) scrollAnalysisSection("analysis-focus");
}

function stepAnalysisLayer(delta) {
  const options = analysisLayerOptions();
  if (!options.length) return;
  const current = Math.max(0, options.indexOf(state.analysis.layer || options[0]));
  const next = options[(current + delta + options.length) % options.length];
  focusAnalysisLayer(next, { scroll: false });
}

function bestAnalysisLayer() {
  const best = state.mechanism?.best_layer_id;
  if (best) { focusAnalysisLayer(best); return; }
  const status = $("#analysis-status");
  if (status) status.textContent = "Erst Mechanik messen – dann kenne ich die beste Schicht.";
}

function renderAnalysis(data) {
  const empty = $("#analysis-empty");
  if (empty) empty.classList.add("hidden");
  const layer = (data.layer_catalog || []).find((item) => item.id === data.layer_id);
  $("#analysis-layer-title").textContent = layer ? layer.label : "PCA der Aktivierungen";
  const layerChip = $("#analysis-layer-chip");
  if (layerChip && layer) layerChip.textContent = `${layer.shape.join("×")}${layer.activation ? ` · ${ACT_LABELS[layer.activation] || layer.activation}` : ""}`;
  const sampleMeta = $("#analysis-sample-meta");
  if (sampleMeta) {
    const sample = data.sample || {};
    const target = (sample.betti || []).map((value) => Math.round(value));
    const pred = sample.pred_rounded || null;
    const err = pred ? target.reduce((sum, value, dim) => sum + Math.abs(value - pred[dim]), 0) : null;
    const layerShape = layer ? layer.shape.join("×") : "–";
    sampleMeta.innerHTML = `<b>${esc(compositionSummary(sample.composition) || "leer")}</b><span>Ziel [${target.join(",")}] · Netz [${pred ? pred.join(",") : "–"}] · ${err == null ? "–" : err === 0 ? "exakt" : `Δ ${err}`} · ${esc(layerShape)}</span>`;
    sampleMeta.classList.toggle("ok", err === 0);
  }
  const explained = data.pca.explained || [0, 0, 0];
  const rawInput = !!data.pca.raw;
  $("#analysis-explained").textContent = rawInput
    ? "Echte Eingabekoordinaten x/y/z · keine PCA"
    : `PC1 ${(100 * explained[0]).toFixed(1)}% · PC2 ${(100 * explained[1]).toFixed(1)}% · PC3 ${(100 * explained[2]).toFixed(1)}%`;
  updateAnalysisAxesLabels(rawInput);
  $("#analysis-shape").textContent = `Shape ${data.stats.shape.join("×")} · n=${data.stats.n_points}`;
  $("#analysis-eps-val").textContent = Number(data.tda?.epsilon ?? 0).toFixed(4);
  $("#analysis-saliency-out").textContent = ["b₀", "b₁", "b₂"][data.saliency.output_index] || "–";
  $$("#tda-views button").forEach((button) => button.classList.toggle("active", button.dataset.view === state.analysis.tdaView));
  renderAnalysisPCA(data);
  renderAnalysisColorLegend(data, "analysis");
  renderAnalysisTDA(data);
  renderAnalysisSaliency(data);
  state.analysis.pca3dDirty = false;
  state.analysis.saliencyDirty = false;
  renderAnalysisFormulas(data);
  const tda = data.tda || {};
  $("#analysis-tda-status").textContent = tda.available ? `H0–H${tda.maxdim}` : "TDA aus";
  const betti = tda.available ? tda.betti : null;
  $("#analysis-betti").innerHTML = [0, 1, 2].map((dim) => `<div class="bcell"><span>b${dim}</span><b>${betti ? betti[dim] : "–"}</b></div>`).join("");
  const statsText = `μ=${data.stats.mean.toFixed(3)} · σ=${data.stats.std.toFixed(3)} · ‖A‖=${data.stats.norm.toFixed(2)} · ${tda.available ? `ε=${Number(tda.epsilon).toFixed(4)}` : (tda.reason || "ripser fehlt")}`;
  $("#analysis-stats").textContent = statsText;
  const layerStats = $("#analysis-layer-stats");
  if (layerStats) layerStats.textContent = `Shape ${data.stats.shape.join("×")} · μ ${data.stats.mean.toFixed(3)} · σ ${data.stats.std.toFixed(3)} · ‖A‖ ${data.stats.norm.toFixed(2)}`;
  const contextStatus = $("#context-status");
  if (contextStatus) contextStatus.textContent = `Schritt ${data.step} · ${data.layer_id} · ${data.source === "points" ? "Punkte" : "Beispiele"}`;
}

function bindOrbitCanvas(canvas, orbit) {
  if (!canvas) return;
  let dragging = false, lastX = 0, lastY = 0;
  canvas.addEventListener("pointerdown", (ev) => {
    dragging = true; lastX = ev.clientX; lastY = ev.clientY;
    try { canvas.setPointerCapture(ev.pointerId); } catch (_) { /* ignore */ }
  });
  canvas.addEventListener("pointermove", (ev) => {
    if (!dragging) return;
    orbit.yaw += (ev.clientX - lastX) * 0.009;
    orbit.pitch = clamp(orbit.pitch + (ev.clientY - lastY) * 0.009, -1.35, 1.35);
    lastX = ev.clientX; lastY = ev.clientY;
  });
  const stop = () => { dragging = false; };
  canvas.addEventListener("pointerup", stop);
  canvas.addEventListener("pointercancel", stop);
  canvas.addEventListener("pointerleave", stop);
  canvas.addEventListener("wheel", (ev) => {
    ev.preventDefault();
    orbit.zoom = clamp(orbit.zoom * Math.exp(-ev.deltaY * 0.0012), 0.55, 2.8);
  }, { passive: false });
}

function projectOrbit(point, orbit, w, h, scale = 0.72) {
  const [x, y, z] = point;
  const cy = Math.cos(orbit.yaw), sy = Math.sin(orbit.yaw);
  const cp = Math.cos(orbit.pitch), sp = Math.sin(orbit.pitch);
  const x1 = x * cy - z * sy;
  const z1 = x * sy + z * cy;
  const y1 = y * cp - z1 * sp;
  const z2 = y * sp + z1 * cp;
  const persp = 1 / Math.max(0.55, 3.15 - z2 * 0.8);
  const base = Math.min(w, h) * scale * orbit.zoom;
  return [w / 2 + x1 * base * persp, h / 2 - y1 * base * persp, z2, persp];
}

function analysisPointColor(data, idx) {
  return analysisColor(data, idx, state.analysis.colorMode);
}

function drawAnalysisPCA3D(data, canvasOverride = null, storeScreen = true) {
  const canvas = canvasOverride || $("#analysis-pca");
  if (!canvas) return;
  const { ctx, w, h } = fitCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  const coords = data.pca?.coords || [];
  if (!coords.length) return;
  const orbit = state.analysis.orbit;
  const radius = Math.max(1e-6, ...coords.map((p) => Math.max(Math.abs(p[0]), Math.abs(p[1]), Math.abs(p[2]))));
  const normalized = coords.map((p) => [p[0] / radius, p[1] / radius, p[2] / radius]);
  ctx.save();
  ctx.strokeStyle = "rgba(34,211,238,0.1)";
  ctx.lineWidth = 1;
  const origin = projectOrbit([0, 0, 0], orbit, w, h);
  [[1, 0, 0], [0, 1, 0], [0, 0, 1]].forEach((axis, axisIndex) => {
    const end = projectOrbit(axis, orbit, w, h);
    ctx.beginPath(); ctx.moveTo(origin[0], origin[1]); ctx.lineTo(end[0], end[1]); ctx.stroke();
    const label = (data.pca?.raw ? ["x", "y", "z"] : ["PC1", "PC2", "PC3"])[axisIndex];
    const labelPos = projectOrbit(axis.map((value) => value * 1.08), orbit, w, h);
    ctx.fillStyle = "rgba(226,240,255,.72)";
    ctx.font = "9px ui-monospace, monospace";
    ctx.fillText(label, labelPos[0] + 3, labelPos[1] - 3);
  });
  const pts = normalized.map((p, idx) => {
    const q = projectOrbit(p, orbit, w, h);
    return { x: q[0], y: q[1], z: q[2], persp: q[3], idx };
  }).sort((a, b) => a.z - b.z);
  ctx.globalCompositeOperation = "lighter";
  if (storeScreen) state.analysis.pcaScreen = [];
  for (const point of pts) {
    const sprite = pointSprite(analysisPointColor(data, point.idx));
    const r = Math.max(1.3, Math.min(w, h) * 0.009 * point.persp * 2.2);
    ctx.globalAlpha = clamp(0.35 + 0.65 * (1 - (point.z + 1.4) / 2.8), 0.2, 1);
    ctx.drawImage(sprite, point.x - r, point.y - r, r * 2, r * 2);
    if (storeScreen) state.analysis.pcaScreen.push({ x: point.x, y: point.y, idx: point.idx });
  }
  ctx.restore();
}

function renderMechanismJourney(data) {
  const wrap = $("#mechanism-journey");
  if (!wrap || !data?.journey?.length) return;
  const mode = state.analysis.colorMode;
  const layers = data.journey;
  wrap.innerHTML = data.journey.map((entry, entryIndex) => {
    const accent = rampColor(LAYER_RAMP, layers.length > 1 ? entryIndex / (layers.length - 1) : 0.5);
    return `<div class="journey-card depth-fade" data-layer="${esc(entry.id)}" style="--journey-accent:${accent}" title="Layer ${esc(entry.label)} · Klick für Detailansicht"><canvas data-layer="${esc(entry.id)}"></canvas><b>${esc(entry.label)}</b><small>${entry.shape.join("×")} · PC ${(100 * entry.explained[0]).toFixed(0)}%</small></div>`;
  }).join("");
  $$("#mechanism-journey canvas").forEach((canvas) => {
    const entryIndex = layers.findIndex((item) => item.id === canvas.dataset.layer);
    const entry = layers[entryIndex];
    if (!entry) return;
    const { ctx, w, h } = fitCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    const xs = entry.coords.map((p) => p[0]);
    const ys = entry.coords.map((p) => p[1]);
    let minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
    if (minX === maxX) { minX -= 1; maxX += 1; }
    if (minY === maxY) { minY -= 1; maxY += 1; }
    const pad = 8;
    const sx = (v) => pad + ((v - minX) / (maxX - minX)) * (w - 2 * pad);
    const sy = (v) => h - pad - ((v - minY) / (maxY - minY)) * (h - 2 * pad);
    ctx.save(); ctx.globalCompositeOperation = "lighter";
    entry.coords.forEach((p, idx) => {
      const sprite = pointSprite(journeyColor(data, entry, idx, mode, entryIndex));
      ctx.globalAlpha = 0.82;
      ctx.drawImage(sprite, sx(p[0]) - 3, sy(p[1]) - 3, 6, 6);
    });
    ctx.restore();
    ctx.fillStyle = "rgba(148,163,184,.55)";
    ctx.font = "6px ui-monospace, monospace";
    ctx.fillText("PC1", w - 20, h - 3);
    ctx.save();
    ctx.translate(3, 24);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("PC2", 0, 0);
    ctx.restore();
  });
  renderAnalysisColorLegend(data, "mechanism", "#flight-color-legend", state.analysis.colorMode);
  $$("#mechanism-journey .journey-card").forEach((card) => card.addEventListener("click", () => {
    openLayerPreview(card.dataset.layer);
  }));
}

async function openLayerPreview(layerId) {
  const modal = $("#layer-preview-modal");
  if (!modal) return;
  const params = new URLSearchParams({
    sample: String(state.analysis.sample),
    source: "examples",
    maxdim: String(state.analysis.maxdim),
    output: String(state.analysis.output),
    layer: layerId,
  });
  const title = $("#layer-preview-title");
  const meta = $("#layer-preview-meta");
  if (title) title.textContent = "Lade Layer …";
  if (meta) meta.textContent = "–";
  modal.classList.remove("hidden");
  try {
    const res = await fetch(`/api/analysis?${params}`);
    if (!res.ok) throw new Error("Layer-Vorschau nicht verfügbar");
    const data = await res.json();
    state.preview = data;
    await new Promise((resolve) => setTimeout(resolve, 0));
    const canvas = $("#layer-preview-canvas");
    if (canvas) renderAnalysisPCA(data, canvas, "12", false);
    const layer = (data.layer_catalog || []).find((item) => item.id === data.layer_id);
    if (title) title.textContent = layer ? layer.label : data.layer_id;
    if (meta) {
      const explained = data.pca?.explained || [];
      meta.textContent = `Shape ${data.stats.shape.join("×")} · PC1 ${Math.round(100 * (explained[0] || 0))}% · n=${data.stats.n_points} · Farben: ${COLOR_MODE_LABELS[state.analysis.colorMode] || state.analysis.colorMode}`;
    }
  } catch (err) {
    if (title) title.textContent = "Vorschau fehlgeschlagen";
    if (meta) meta.textContent = err.message || "Fehler";
  }
}

function closeLayerPreview() {
  $("#layer-preview-modal")?.classList.add("hidden");
  state.preview = null;
}
function renderAnalysisPCA(data, canvasOverride = null, axesOverride = null, storeScreen = true) {
  const canvas = canvasOverride || $("#analysis-pca");
  if (!canvas) return;
  const { ctx, w, h } = fitCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  const coords = data.pca.coords || [];
  if (!coords.length) return;
  const axes = axesOverride || state.analysis.axes;
  if (axes === "3d") { drawAnalysisPCA3D(data, canvas, storeScreen); return; }
  const ix = axes === "23" ? 1 : 0;
  const iy = axes === "12" ? 1 : 2;
  const xs = coords.map((p) => p[ix]);
  const ys = coords.map((p) => p[iy]);
  let minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
  if (minX === maxX) { minX -= 1; maxX += 1; }
  if (minY === maxY) { minY -= 1; maxY += 1; }
  const pad = 28;
  const sx = (v) => pad + ((v - minX) / (maxX - minX)) * (w - 2 * pad);
  const sy = (v) => h - pad - ((v - minY) / (maxY - minY)) * (h - 2 * pad);
  ctx.save();
  ctx.strokeStyle = "rgba(148,163,184,0.09)";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const x = pad + (i / 4) * (w - 2 * pad);
    const y = pad + (i / 4) * (h - 2 * pad);
    ctx.beginPath(); ctx.moveTo(x, pad); ctx.lineTo(x, h - pad); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(pad, y); ctx.lineTo(w - pad, y); ctx.stroke();
  }
  const axisNames = data.pca?.raw ? ["x", "y", "z"] : ["PC1", "PC2", "PC3"];
  ctx.fillStyle = "rgba(148,163,184,0.55)";
  ctx.font = "9px ui-monospace, monospace";
  ctx.fillText(`${axisNames[ix]} →`, w - 48, h - 8);
  ctx.save(); ctx.translate(10, 78); ctx.rotate(-Math.PI / 2); ctx.fillText(`${axisNames[iy]} →`, 0, 0); ctx.restore();
  ctx.globalCompositeOperation = "lighter";
  if (storeScreen) state.analysis.pcaScreen = [];
  coords.forEach((point, idx) => {
    const sprite = pointSprite(analysisColor(data, idx, state.analysis.colorMode));
    const r = Math.max(2.0, Math.min(w, h) * 0.012);
    ctx.globalAlpha = 0.85;
    const px = sx(point[ix]), py = sy(point[iy]);
    ctx.drawImage(sprite, px - r, py - r, r * 2, r * 2);
    if (storeScreen) state.analysis.pcaScreen.push({ x: px, y: py, idx });
  });
  ctx.restore();
}

function renderAnalysisBarcode(data) {
  const canvas = $("#analysis-barcode");
  if (!canvas) return;
  const { ctx, w, h } = fitCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  const tda = data.tda || {};
  if (!tda.available || !tda.intervals?.length) {
    ctx.fillStyle = "rgba(148,163,184,0.65)";
    ctx.font = "10px ui-monospace, monospace";
    ctx.fillText(tda.reason || "keine Intervalle", 12, h / 2);
    return;
  }
  const maxDeath = Math.max(Number(tda.max_death) || 0, Number(tda.epsilon) || 0, 0.001) * 1.1;
  const padL = 22, padR = 10, padT = 8, padB = 16;
  const plotW = w - padL - padR, plotH = h - padT - padB;
  const intervals = tda.intervals.slice(0, 34);
  const colors = ["#22d3ee", "#f472b6", "#a3e635"];
  ctx.save();
  ctx.strokeStyle = "rgba(148,163,184,0.12)";
  ctx.beginPath(); ctx.moveTo(padL, padT); ctx.lineTo(padL, h - padB); ctx.lineTo(w - padR, h - padB); ctx.stroke();
  ctx.fillStyle = "rgba(148,163,184,0.55)"; ctx.font = "8px ui-monospace, monospace";
  ctx.fillText("0", padL - 3, h - 5);
  ctx.fillText(Number(maxDeath).toFixed(2), w - padR - 20, h - 5);
  const epsX = padL + (Math.min(Number(tda.epsilon) || 0, maxDeath) / maxDeath) * plotW;
  ctx.strokeStyle = "rgba(251,191,36,0.55)"; ctx.setLineDash([3, 3]);
  ctx.beginPath(); ctx.moveTo(epsX, padT); ctx.lineTo(epsX, h - padB); ctx.stroke();
  ctx.setLineDash([]);
  const rowH = Math.max(2, plotH / intervals.length);
  intervals.forEach((interval, idx) => {
    const dim = interval.dim || 0;
    const birth = padL + (Math.min(interval.birth, maxDeath) / maxDeath) * plotW;
    const death = interval.death == null ? w - padR : padL + (Math.min(interval.death, maxDeath) / maxDeath) * plotW;
    const y = padT + (idx + 0.5) * rowH;
    ctx.strokeStyle = colors[dim] || "#94a3b8";
    ctx.lineWidth = Math.max(1.2, Math.min(4, rowH * 0.55));
    ctx.beginPath(); ctx.moveTo(birth, y); ctx.lineTo(Math.max(birth + 1, death), y); ctx.stroke();
  });
  ctx.fillStyle = "rgba(148,163,184,.65)";
  ctx.font = "8px ui-monospace, monospace";
  ctx.fillText("ε →", w - padR - 18, h - 5);
  ctx.save();
  ctx.translate(7, padT + 30);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("Intervall →", 0, 0);
  ctx.restore();
  ctx.restore();
}

function renderAnalysisSaliency(data) {
  const canvas = $("#analysis-saliency");
  if (!canvas) return;
  const { ctx, w, h } = fitCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  const points = data.input_points || [];
  const importance = data.saliency?.importance || [];
  const vectors = data.saliency?.vectors || [];
  if (!points.length) return;
  const orbit = state.analysis.saliencyOrbit;
  const maxImp = Math.max(1e-9, ...importance);
  const project = (x, y, z) => {
    const p = projectOrbit([x, y, z], orbit, w, h, 0.68);
    return [p[0], p[1], p[2]];
  };
  const projected = points.map((p, idx) => ({ p: project(p[0], p[1], p[2]), idx }));
  projected.sort((a, b) => a.p[2] - b.p[2]);
  ctx.save();
  const axisOrigin = project(0, 0, 0);
  [[[1, 0, 0], "X"], [[0, 1, 0], "Y"], [[0, 0, 1], "Z"]].forEach(([axis, label]) => {
    const end = project(axis[0] * 0.8, axis[1] * 0.8, axis[2] * 0.8);
    ctx.strokeStyle = "rgba(34,211,238,.22)";
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(axisOrigin[0], axisOrigin[1]); ctx.lineTo(end[0], end[1]); ctx.stroke();
    ctx.fillStyle = "rgba(226,240,255,.7)";
    ctx.font = "9px ui-monospace, monospace";
    ctx.fillText(label, end[0] + 3, end[1] - 3);
  });
  ctx.globalCompositeOperation = "lighter";
  projected.forEach(({ p, idx }) => {
    const t = clamp(importance[idx] / maxImp, 0, 1);
    const color = `rgba(${Math.round(34 + 217 * t)}, ${Math.round(211 - 90 * t)}, ${Math.round(238 - 30 * t)}, 0.9)`;
    ctx.fillStyle = color;
    ctx.beginPath(); ctx.arc(p[0], p[1], 2.0, 0, Math.PI * 2); ctx.fill();
  });
  const ranked = [...importance.keys()].sort((a, b) => importance[b] - importance[a]).slice(0, 14);
  ctx.strokeStyle = "rgba(251,191,36,0.75)";
  ctx.lineWidth = 1;
  ranked.forEach((idx) => {
    const p = project(points[idx][0], points[idx][1], points[idx][2]);
    const v = vectors[idx] || [0, 0, 0];
    const q = project(points[idx][0] + v[0] * 0.6, points[idx][1] + v[1] * 0.6, points[idx][2] + v[2] * 0.6);
    ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]); ctx.stroke();
  });
  ctx.restore();
  renderAnalysisSaliencyLegend(data);
}

function renderAnalysisSaliencyLegend(data) {
  const el = $("#analysis-saliency-legend");
  if (!el) return;
  const out = ["b₀", "b₁", "b₂"][data?.saliency?.output_index ?? state.analysis.output ?? 1] || "bₖ";
  el.innerHTML = `<span class="color-legend-title">SALIENCY · ${out}</span><div class="color-scale"><span>niedrig</span><div class="bar" style="background:${gradientCss(SALIENCY_RAMP)}"></div><span>hoch</span></div><span class="micro">∂ŷ/∂x pro Input-Punkt; Pfeile zeigen die Gradientenrichtung.</span>`;
}

function renderAnalysisFormulas(data) {
  const formula = data.formulas || {};
  const weight = formula.weight;
  const sample = data.sample || {};
  const parts = [];
  parts.push(`<b>Forward</b>\n${esc(formula.forward || "–")}`);
  parts.push(`<b>Gewählter Layer</b>\n${esc(formula.selected || "–")}`);
  parts.push(`<b>Rückprojektion</b>\n${esc(formula.gradient || "–")}`);
  if (weight) {
    parts.push(`<b>Affine Abbildung</b>\nW ∈ R^{${weight.shape[0]}×${weight.shape[1]}} · ‖W‖=${weight.norm.toFixed(3)} · ‖b‖=${weight.bias_norm.toFixed(3)}`);
    parts.push(`σ_top = [${weight.singular_values.map((v) => v.toFixed(3)).join(", ")}]`);
    parts.push(`<span class="wpreview">W[0:4,0:4] = ${esc(JSON.stringify(weight.preview_w))}\nb[0:4] = ${esc(JSON.stringify(weight.preview_b))}</span>`);
  }
  parts.push(`<b>Probe</b>\n#${sample.index + 1} · Ziel [${(sample.betti || []).join(", ")}] · Netz [${(sample.pred_rounded || []).join(", ") || "–"}]`);
  $("#analysis-formulas").innerHTML = parts.join("\n\n");
}


/* ---------------------------------------------------- analysis cockpit */
const ANALYSIS_PHASES = {
  early: { label: "Frühphase", tone: "rose", hint: "Das Netz sammelt erst Struktur." },
  fitting: { label: "Formt sich", tone: "amber", hint: "Betti-Information wird lesbar." },
  solved: { label: "Gelöst", tone: "lime", hint: "Der Buffer ist weitgehend korrekt." },
};

const ANALYSIS_TABS = ["overview", "model", "layer", "flight", "probe", "mechanics", "circuit", "errors"];
const ANALYSIS_SECTION_TO_TAB = {
  "analysis-overview": "overview",
  "analysis-model": "model",
  "analysis-landscape": "layer",
  "analysis-focus": "probe",
  "analysis-flight": "flight",
  "analysis-errors": "errors",
  "analysis-mechanics": "mechanics",
  "analysis-circuit": "circuit",
};

function activateAnalysisTab(name, { method = null } = {}) {
  if (!ANALYSIS_TABS.includes(name)) return;
  state.analysis.subtab = name;
  $$("#analysis-subnav button[data-analysis-tab]").forEach((button) => {
    button.classList.toggle("active", button.dataset.analysisTab === name);
  });
  $$(".analysis-tabpanel").forEach((panel) => {
    panel.classList.toggle("active", panel.dataset.analysisPanel === name);
  });
  if (name === "layer") {
    renderLandscape(state.mechanism);
    if (state.mechanism) {
      renderMechanismJourney(state.mechanism);
      renderMechanismTimeline();
    }
  } else if (name === "model") {
    refreshModelSummary(true);
  } else if (name === "flight") {
    if (state.mechanism?.journey?.length) {
      state.flight.t = clamp(state.flight.t, 0, 1);
      state.flight.playing = true;
      state.flight.last = performance.now();
    }
    drawFlight();
  } else if (name === "probe") {
    state.analysis.pca3dDirty = true;
    if (state.analysis.data) renderAnalysisPCA(state.analysis.data);
  } else if (name === "mechanics") {
    if (method) activateMechanismMethod(method);
    else if (state.mechanism) {
      renderMechanismMethod(state.mechanism);
      renderMethodCharts(state.mechanism);
    }
    if (state.analysis.data && state.analysis.method === "tda") renderAnalysisTDA(state.analysis.data);
    if (state.analysis.data && state.analysis.method === "saliency") renderAnalysisSaliency(state.analysis.data);
  } else if (name === "circuit") {
    drawCircuit();
  }
}

function scrollAnalysisSection(id) {
  if (id === "analysis-topology") {
    activateAnalysisTab("mechanics", { method: "tda" });
    return;
  }
  activateAnalysisTab(ANALYSIS_SECTION_TO_TAB[id] || "overview");
}

function setAnalysisColorMode(mode, { persist = true } = {}) {
  state.analysis.colorMode = mode;
  if (persist) localStorage.setItem("topolab-color-mode-v2", mode);
  const main = $("#analysis-color-mode");
  if (main) main.value = mode;
  const flight = $("#flight-color-mode");
  if (flight) flight.value = mode;
  renderAnalysisColorLegend(state.analysis.data, "analysis");
  renderAnalysisColorLegend(state.mechanism, "mechanism", "#flight-color-legend", mode);
  if (state.analysis.data) {
    renderAnalysisPCA(state.analysis.data);
    renderAnalysisColorLegend(state.analysis.data, "analysis");
  }
  if (state.mechanism) {
    renderMechanismJourney(state.mechanism);
    drawFlight();
  }
}

function activateMechanismMethod(method) {
  state.analysis.method = method;
  state.mechanismMethod = method;
  $$("#mechanism-methods button[data-method]").forEach((button) => {
    button.classList.toggle("active", button.dataset.method === method);
  });
  $$(".method-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.dataset.methodPanel === method);
  });
  if (state.mechanism) {
    renderMechanismMethod(state.mechanism);
    renderMethodCharts(state.mechanism);
    if (method === "cka") renderMechanism(state.mechanism);
  }
  if (method === "tda" && state.analysis.data) renderAnalysisTDA(state.analysis.data);
  if (method === "saliency" && state.analysis.data) {
    state.analysis.saliencyDirty = true;
    renderAnalysisSaliency(state.analysis.data);
    state.analysis.saliencyDirty = false;
  }
}

function bindAnalysisTooltips() {
  const tab = $("#tab-analysis");
  const tip = $("#analysis-tooltip");
  if (!tab || !tip) return;
  let current = null;
  const hide = () => {
    current = null;
    tip.classList.add("hidden");
  };
  const show = (event, target) => {
    const text = target?.getAttribute?.("data-help");
    if (!text) { hide(); return; }
    if (current === target && !tip.classList.contains("hidden")) {
      positionTooltip(event);
      return;
    }
    current = target;
    tip.textContent = text;
    tip.classList.remove("hidden");
    positionTooltip(event);
  };
  const positionTooltip = (event) => {
    if (!event) return;
    const margin = 14;
    const rect = tip.getBoundingClientRect();
    let x = event.clientX + margin;
    let y = event.clientY + margin;
    if (x + rect.width > window.innerWidth - 8) x = event.clientX - rect.width - margin;
    if (y + rect.height > window.innerHeight - 8) y = event.clientY - rect.height - margin;
    tip.style.left = `${Math.max(8, x)}px`;
    tip.style.top = `${Math.max(8, y)}px`;
  };
  tab.addEventListener("pointerover", (event) => {
    const target = event.target.closest?.("[data-help]");
    if (target) show(event, target);
  });
  tab.addEventListener("pointermove", (event) => {
    if (!current) return;
    const target = event.target.closest?.("[data-help]");
    if (target !== current) { show(event, target); return; }
    positionTooltip(event);
  });
  tab.addEventListener("pointerout", (event) => {
    if (!current) return;
    if (!event.relatedTarget || !current.contains(event.relatedTarget)) hide();
  });
  tab.addEventListener("focusin", (event) => {
    const target = event.target.closest?.("[data-help]");
    if (!target) return;
    const rect = target.getBoundingClientRect();
    show({ clientX: rect.left + 12, clientY: rect.bottom + 8 }, target);
  });
  tab.addEventListener("focusout", hide);
}

function datasetDiagnostics() {
  const dataset = state.snapshot?.dataset || [];
  const rows = [];
  for (let idx = 0; idx < dataset.length; idx += 1) {
    const item = dataset[idx];
    if (!item?.pred_rounded || !Array.isArray(item.betti)) continue;
    const diffs = item.betti.map((value, dim) => Math.abs(Math.round(value) - (item.pred_rounded[dim] ?? 0)));
    rows.push({
      slot: Number.isFinite(item.slot) ? item.slot : idx,
      item,
      target: item.betti,
      pred: item.pred_rounded,
      diffs,
      err: diffs.reduce((sum, value) => sum + value, 0),
      exact: diffs.every((value) => value === 0),
    });
  }
  const wrong = rows.filter((row) => !row.exact);
  const correct = rows.filter((row) => row.exact);
  const dimErr = [0, 1, 2].map((dim) => rows.reduce((sum, row) => sum + row.diffs[dim], 0));
  return { dataset, rows, wrong, correct, dimErr };
}

function phaseInfo(phase) {
  return ANALYSIS_PHASES[phase] || ANALYSIS_PHASES.early;
}

function renderAnalysisOverview() {
  const cards = $("#analysis-overview-cards");
  const next = $("#analysis-next");
  const phaseChip = $("#analysis-phase");
  if (!cards || !next) return;
  const snap = state.snapshot;
  const dataset = snap?.dataset || [];
  const mech = state.mechanism;
  const diag = datasetDiagnostics();
  const hasData = diag.rows.length > 0;
  const exact = mech?.data_exact ?? (hasData ? diag.correct.length / Math.max(1, diag.rows.length) : null);
  let phase = mech?.phase;
  if (!phase) phase = exact == null ? "early" : exact >= 0.9 ? "solved" : exact >= 0.35 ? "fitting" : "early";
  const phaseMeta = phaseInfo(phase);
  if (phaseChip) {
    phaseChip.textContent = `Phase · ${phaseMeta.label}`;
    phaseChip.dataset.tone = phaseMeta.tone;
    phaseChip.title = phaseMeta.hint;
  }
  const source = $("#overview-source");
  if (source) {
    source.textContent = dataset.length
      ? `Step ${snap?.step ?? 0} · ${dataset.length} Beispiele · ${snap?.running ? "live" : "pausiert"}`
      : "warte auf Trainingsbuffer";
  }
  const perf = $("#overview-perf");
  if (perf) {
    const parts = [];
    if (state.analysis.data?.compute_ms != null) parts.push(`Sonde ${Number(state.analysis.data.compute_ms).toFixed(0)} ms${state.analysis.data.cached ? " cache" : ""}`);
    if (mech?.compute_ms != null) parts.push(`Mechanik ${Number(mech.compute_ms).toFixed(0)} ms${mech.cached ? " cache" : ""}`);
    perf.textContent = parts.join(" · ") || "–";
  }
  if (!dataset.length) {
    cards.innerHTML = `
      <article class="overview-card tone-cyan"><span>Status</span><b>Noch kein Buffer</b><small>Starte ein paar Trainingsschritte, dann öffnet sich das Labor.</small></article>
      <article class="overview-card tone-amber"><span>Was du brauchst</span><b>Training</b><small>Der Replay-Buffer erzeugt Beispiele und Vorhersagen.</small></article>
      <article class="overview-card tone-violet"><span>Danach</span><b>Layer-Sonde</b><small>Jede Schicht wird lesbar: PCA, TDA, Probes, Saliency.</small></article>
      <article class="overview-card tone-lime"><span>Nächster Schritt</span><b>Zum Training</b><small>Dort startest du den Lauf mit einem Klick.</small></article>`;
    next.innerHTML = `<button class="btn btn-primary" type="button" data-overview-action="train">Zum Training</button><span class="micro">Tipp: Start-Presets laden eine sinnvolle Struktur.</span>`;
    renderLandscape(null);
    return;
  }
  const wrong = diag.wrong.length;
  const b1Best = (mech?.best_by_dim || []).find((entry) => entry.dim === 1);
  const bestLayer = mech?.best_layer || "noch nicht gemessen";
  const bestMae = mech?.best_mae;
  const stale = !!(mech && snap && mech.step !== snap.step);
  const wrongValue = hasData ? `${wrong}/${diag.rows.length}` : "–";
  const worstDim = hasData ? diag.dimErr.indexOf(Math.max(...diag.dimErr)) : null;
  cards.innerHTML = `
    <article class="overview-card tone-${phaseMeta.tone}" data-help="Phase des Trainings und Anteil exakter Buffer-Vorhersagen. Die Phase ist eine Zusammenfassung aus Sonde, Mechanik und Datenbuffer.">
      <span>Phase · ${esc(phaseMeta.label)}</span>
      <b>${exact == null ? "–" : `${(100 * exact).toFixed(1)}%`} <small>exact</small></b>
      <small>${esc(phaseMeta.hint)}${hasData ? ` · ${wrong} Fehler im Buffer` : ""}${stale ? " · Mechanik veraltet" : ""}</small>
    </article>
    <article class="overview-card tone-lime ${mech ? "clickable" : ""}" ${mech ? `data-overview-action="best-layer"` : ""} data-help="Die Schicht mit dem niedrigsten Probe-MAE über b₀/b₁/b₂. Klick öffnet sie in der Sonde.">
      <span>Beste Schicht</span>
      <b>${esc(bestLayer)}</b>
      <small>${bestMae == null ? "Mechanik messen, um die lesbarste Schicht zu finden." : `CV-MAE ${bestMae.toFixed(2)} · ${stale ? "veraltet – neu messen" : "aktuell"}`}</small>
    </article>
    <article class="overview-card tone-violet" data-help="Die Schicht, in der b₁ (Löcher) am besten linear lesbar ist. MAE niedrig = die Information ist dort leichter zugänglich.">
      <span>b₁-Signal</span>
      <b>${b1Best ? esc(b1Best.layer) : "noch unklar"}</b>
      <small>${b1Best ? `${b1Best.mae == null ? "MAE –" : `MAE ${Number(b1Best.mae).toFixed(2)}`} · ${(mech?.n || 0)} Beispiele · ${(mech?.n_layers || 0)} Layer` : "Lineare Probe über alle Layer zeigt, wo Löcher entstehen."}</small>
    </article>
    <article class="overview-card tone-${hasData && wrong ? "rose" : "lime"} ${hasData ? "clickable" : ""}" ${hasData ? `data-overview-action="errors"` : ""} data-help="Anteil gerundet falscher Beispiele und die Dimension mit der größten Abweichung. Klick öffnet den Fehler-Explorer.">
      <span>Fehlerbild</span>
      <b>${wrongValue}</b>
      <small>${hasData ? (wrong ? `meiste Abweichung: b${worstDim} · klick zum Filtern` : "keine gerundeten Fehler im Buffer") : "noch keine Vorhersagen"}</small>
    </article>`;
  const actions = [];
  if (mech) actions.push(`<button class="btn btn-ghost" type="button" data-overview-action="best-layer" data-help="Öffnet die beste Schicht in der Sonde und springt in den Sonde-Tab.">Beste Schicht öffnen</button>`);
  if (stale || !mech) actions.push(`<button class="btn btn-primary" type="button" data-overview-action="mechanism" data-help="Misst Probes/CKA/Dimension/Circuit neu. Pausiert im Tiefenmodus, live im Schnellmodus.">${stale ? "Mechanik neu messen" : "Mechanik messen"}</button>`);
  if (hasData) actions.push(`<button class="btn btn-ghost" type="button" data-overview-action="errors" data-help="Öffnet die Konfusionsmatrizen und die konkreten Fehlerbeispiele.">Fehler ansehen</button>`);
  actions.push(`<span class="micro">${state.snapshot?.running ? "Live-Messung läuft automatisch weiter." : "Pausiert: Parameter ändern oder manuell neu messen."}</span>`);
  next.innerHTML = actions.join("");
  const bestButton = $("#analysis-best-layer");
  if (bestButton) {
    bestButton.disabled = !mech?.best_layer_id;
    bestButton.title = mech?.best_layer_id ? `Beste Schicht öffnen: ${mech.best_layer}` : "Erst Mechanik messen";
  }
  renderLandscape(mech);
}

function renderLandscape(data) {
  const empty = $("#probe-empty");
  const status = $("#landscape-status");
  const bestWrap = $("#analysis-best-layers");
  const stageWrap = $("#analysis-stage-summary");
  if (!bestWrap || !stageWrap) return;
  if (!data?.rows?.length) {
    if (empty) empty.classList.remove("hidden");
    if (status) status.textContent = state.snapshot?.dataset?.length ? "noch nicht gemessen" : "warte auf Buffer";
    bestWrap.innerHTML = `<div class="best-layer-card skeleton"><span>Gesamt</span><b>–</b><small>Mechanik messen</small></div>` +
      ["b₀", "b₁", "b₂"].map((label) => `<div class="best-layer-card skeleton"><span>${label}</span><b>–</b><small>–</small></div>`).join("");
    stageWrap.innerHTML = "";
    drawProbeCurve(null);
    return;
  }
  if (empty) empty.classList.add("hidden");
  if (status) {
    const cached = data.cached ? " · cache" : "";
    const ms = data.compute_ms == null ? "" : ` · ${Number(data.compute_ms).toFixed(0)} ms${cached}`;
    status.textContent = `${data.rows.length} Layer · ${data.n} Beispiele · ${data.phase}${ms}`;
  }
  const overall = {
    label: "Gesamt", value: data.best_layer, mae: data.best_mae, id: data.best_layer_id,
    hint: "bester Mittelwert über b₀/b₁/b₂",
  };
  const dimensions = (data.best_by_dim || []).map((entry) => ({
    label: `b${entry.dim}`, value: entry.layer, mae: entry.mae,
    id: (data.rows.find((row) => row.label === entry.layer) || {}).id,
    hint: `beste Schicht für ${entry.label}`,
  }));
  bestWrap.innerHTML = [overall, ...dimensions].map((entry) => `
    <button class="best-layer-card clickable ${entry.id === data.best_layer_id ? "best" : ""}" type="button" ${entry.id ? `data-focus-layer="${esc(entry.id)}"` : ""} data-help="${esc(entry.hint)} · Klick öffnet diese Schicht in der Sonde.">
      <span>${esc(entry.label)}</span>
      <b>${esc(entry.value || "–")}</b>
      <small>${entry.mae == null ? "kein Wert" : `MAE ${Number(entry.mae).toFixed(2)}`} · ${esc(entry.hint)}</small>
    </button>`).join("");
  const stageNames = { input: "Input", encoder: "Encoder", pool: "Pool", head: "Head", output: "Output" };
  const stages = [];
  for (const row of data.rows) {
    const name = stageNames[row.stage] || row.stage || "Layer";
    let stage = stages.find((item) => item.name === name);
    if (!stage) { stage = { name, rows: [] }; stages.push(stage); }
    stage.rows.push(row);
  }
  const sepWrap = $("#layer-separability");
  if (sepWrap) {
    const sep = data.separable_from || {};
    const parts = [];
    if (sep.overall) parts.push(`<span class="separability-chip"><b>Gesamt ab ${esc(sep.overall.label)}</b> · MAE ${Number(sep.overall.mae).toFixed(2)}</span>`);
    (sep.dims || []).forEach((entry) => {
      if (entry.mae != null) parts.push(`<span class="separability-chip"><b>${esc(entry.dim_label || `b${entry.dim}`)} ab ${esc(entry.layer || entry.id || "?")}</b> · MAE ${Number(entry.mae).toFixed(2)}</span>`);
    });
    sepWrap.innerHTML = parts.length ? parts.join("") : `<span class="separability-chip none"><b>Noch nicht linear trennbar</b> · keine Schicht unter MAE ${Number(sep.threshold || 0.3).toFixed(2)}</span>`;
  }
  stageWrap.innerHTML = stages.map((stage) => {
    const best = stage.rows.reduce((a, b) => (b.probe_mae_mean != null && (a.probe_mae_mean == null || b.probe_mae_mean < a.probe_mae_mean) ? b : a), stage.rows[0]);
    const dims = (best.probe_mae || []).map((value) => value == null ? "–" : Number(value).toFixed(2));
    return `<button class="stage-chip" type="button" data-focus-layer="${esc(best.id)}" data-help="${esc(stage.name)}-Stage: beste Schicht ${esc(best.label)} mit Probe-MAE b₀/b₁/b₂ = ${dims.join(" / ")}."><span>${esc(stage.name)}</span><b>${esc(best.label)}</b><small>${dims.map((value, dim) => `b${dim} ${value}`).join(" · ")}</small></button>`;
  }).join("");
  drawProbeCurve(data);
}

function drawProbeCurve(data) {
  const canvas = $("#mechanism-probe-curve");
  if (!canvas) return;
  const { ctx, w, h } = fitCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  state.analysis.probeScreen = [];
  if (!data?.rows?.length) {
    ctx.fillStyle = "rgba(148,163,184,.55)";
    ctx.font = "10px ui-monospace, monospace";
    ctx.fillText("Noch keine Layer-Messung.", 14, h / 2);
    return;
  }
  const rows = data.rows;
  const left = 42, right = 18, top = 18, bottom = 34;
  const plotW = w - left - right, plotH = h - top - bottom;
  const values = [];
  rows.forEach((row) => {
    (row.probe_mae || []).forEach((value) => { if (value != null && Number.isFinite(value)) values.push(value); });
    if (row.probe_mae_mean != null) values.push(row.probe_mae_mean);
    if (row.knn_mae != null) values.push(row.knn_mae);
  });
  const yMax = Math.max(0.15, ...values) * 1.12;
  const x = (index) => left + (rows.length <= 1 ? plotW / 2 : (index / (rows.length - 1)) * plotW);
  const y = (value) => top + (1 - Math.min(value, yMax) / yMax) * plotH;
  const stageColors = { input: "rgba(34,211,238,.045)", encoder: "rgba(167,139,250,.055)", pool: "rgba(251,191,36,.045)", head: "rgba(244,114,182,.045)", output: "rgba(163,230,53,.055)" };
  let stageStart = 0;
  for (let i = 1; i <= rows.length; i += 1) {
    if (i === rows.length || rows[i].stage !== rows[stageStart].stage) {
      const x0 = Math.max(left, x(stageStart) - (stageStart ? (plotW / Math.max(1, rows.length - 1)) / 2 : 0));
      const x1 = Math.min(w - right, x(i - 1) + (i < rows.length ? (plotW / Math.max(1, rows.length - 1)) / 2 : 0));
      ctx.fillStyle = stageColors[rows[stageStart].stage] || "rgba(148,163,184,.035)";
      ctx.fillRect(x0, top, Math.max(1, x1 - x0), plotH);
      if (x1 - x0 > 42) {
        ctx.fillStyle = "rgba(148,163,184,.5)";
        ctx.font = "7px ui-monospace, monospace";
        ctx.fillText(rows[stageStart].stage, x0 + 4, top + 9);
      }
      stageStart = i;
    }
  }
  ctx.strokeStyle = "rgba(148,163,184,.1)";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i += 1) {
    const yy = top + (i / 4) * plotH;
    ctx.beginPath(); ctx.moveTo(left, yy); ctx.lineTo(w - right, yy); ctx.stroke();
    ctx.fillStyle = "rgba(148,163,184,.55)";
    ctx.font = "8px ui-monospace, monospace";
    ctx.fillText((yMax * (1 - i / 4)).toFixed(2), 2, yy + 3);
  }
  const lines = [
    { key: "probe_mae", dim: 0, color: "#22d3ee", label: "b₀" },
    { key: "probe_mae", dim: 1, color: "#a78bfa", label: "b₁" },
    { key: "probe_mae", dim: 2, color: "#fbbf24", label: "b₂" },
    { key: "probe_mae_mean", color: "#a3e635", label: "Mittel", width: 2 },
  ];
  ctx.save();
  lines.forEach((line) => {
    const pts = rows.map((row, index) => {
      const value = line.dim == null ? row[line.key] : row[line.key]?.[line.dim];
      return value == null || !Number.isFinite(value) ? null : { x: x(index), y: y(value) };
    }).filter(Boolean);
    if (!pts.length) return;
    ctx.beginPath();
    pts.forEach((point, index) => { if (index === 0) ctx.moveTo(point.x, point.y); else ctx.lineTo(point.x, point.y); });
    ctx.strokeStyle = line.color;
    ctx.lineWidth = line.width || 1.3;
    ctx.shadowColor = line.color;
    ctx.shadowBlur = 4;
    ctx.stroke();
    ctx.shadowBlur = 0;
    pts.forEach((point) => { ctx.fillStyle = line.color; ctx.beginPath(); ctx.arc(point.x, point.y, 1.7, 0, Math.PI * 2); ctx.fill(); });
  });
  if ($("#landscape-show-knn")?.checked) {
    const pts = rows.map((row, index) => row.knn_mae == null ? null : { x: x(index), y: y(row.knn_mae) }).filter(Boolean);
    if (pts.length) {
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      pts.forEach((point, index) => { if (index === 0) ctx.moveTo(point.x, point.y); else ctx.lineTo(point.x, point.y); });
      ctx.strokeStyle = "#94a3b8";
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }
  const bestIndex = Math.max(0, rows.findIndex((row) => row.id === data.best_layer_id));
  const bestX = x(bestIndex);
  ctx.setLineDash([2, 3]);
  ctx.strokeStyle = "rgba(163,230,53,.55)";
  ctx.beginPath(); ctx.moveTo(bestX, top); ctx.lineTo(bestX, h - bottom); ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = "#a3e635";
  ctx.font = "8px ui-monospace, monospace";
  ctx.fillText("beste", Math.min(w - right - 22, bestX + 4), top + 9);
  ctx.restore();
  state.analysis.probeScreen = rows.map((row, index) => ({ x: x(index), row }));
  ctx.fillStyle = "rgba(148,163,184,.55)";
  ctx.font = "8px ui-monospace, monospace";
  rows.forEach((row, index) => {
    if (index % Math.max(1, Math.ceil(rows.length / 8)) !== 0 && index !== rows.length - 1) return;
    const label = row.label.replace(/Head /, "H").replace(/Encoder /, "E").replace(/ · (pre|post)/, "");
    ctx.save();
    ctx.translate(x(index), h - 16);
    ctx.rotate(-0.35);
    ctx.textAlign = "center";
    ctx.fillText(label.slice(0, 14), 0, 0);
    ctx.restore();
  });
  ctx.fillStyle = "rgba(148,163,184,.65)";
  ctx.font = "8px ui-monospace, monospace";
  ctx.fillText("Layer →", w - right - 34, h - 4);
  ctx.save();
  ctx.translate(8, top + 58);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("CV-MAE ↓", 0, 0);
  ctx.restore();
}

function renderAnalysisTDA(data) {
  if (state.analysis.tdaView === "diagram") renderAnalysisDiagram(data);
  else renderAnalysisBarcode(data);
}

function renderAnalysisDiagram(data) {
  const canvas = $("#analysis-barcode");
  if (!canvas) return;
  const { ctx, w, h } = fitCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  const tda = data.tda || {};
  if (!tda.available || !tda.intervals?.length) {
    ctx.fillStyle = "rgba(148,163,184,.65)";
    ctx.font = "10px ui-monospace, monospace";
    ctx.fillText(tda.reason || "keine Intervalle", 12, h / 2);
    return;
  }
  const maxDeath = Math.max(Number(tda.max_death) || 0, Number(tda.epsilon) || 0, 0.001) * 1.08;
  const padL = 30, padR = 12, padT = 10, padB = 20;
  const plotW = w - padL - padR, plotH = h - padT - padB;
  const px = (value) => padL + (Math.min(value, maxDeath) / maxDeath) * plotW;
  const py = (value) => h - padB - (Math.min(value == null ? maxDeath : value, maxDeath) / maxDeath) * plotH;
  ctx.strokeStyle = "rgba(148,163,184,.12)";
  ctx.beginPath(); ctx.moveTo(padL, padT); ctx.lineTo(padL, h - padB); ctx.lineTo(w - padR, h - padB); ctx.stroke();
  ctx.strokeStyle = "rgba(148,163,184,.22)";
  ctx.setLineDash([2, 2]);
  ctx.beginPath(); ctx.moveTo(px(0), py(0)); ctx.lineTo(px(maxDeath), py(maxDeath)); ctx.stroke();
  ctx.setLineDash([]);
  const epsX = px(Number(tda.epsilon) || 0);
  ctx.strokeStyle = "rgba(251,191,36,.55)";
  ctx.setLineDash([3, 3]);
  ctx.beginPath(); ctx.moveTo(epsX, padT); ctx.lineTo(epsX, h - padB); ctx.stroke();
  ctx.setLineDash([]);
  const colors = ["#22d3ee", "#f472b6", "#a3e635"];
  tda.intervals.forEach((interval) => {
    const x0 = px(interval.birth);
    const y0 = py(interval.death);
    ctx.fillStyle = colors[interval.dim] || "#94a3b8";
    ctx.globalAlpha = interval.death == null ? 0.9 : 0.78;
    ctx.beginPath(); ctx.arc(x0, y0, interval.dim === 0 ? 2 : 2.6, 0, Math.PI * 2); ctx.fill();
    if (interval.death == null) {
      ctx.strokeStyle = colors[interval.dim] || "#94a3b8";
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.arc(x0, y0, 4.2, 0, Math.PI * 2); ctx.stroke();
    }
  });
  ctx.globalAlpha = 1;
  ctx.fillStyle = "rgba(148,163,184,.6)";
  ctx.font = "8px ui-monospace, monospace";
  ctx.fillText("birth →", w - padR - 42, h - 6);
  ctx.save(); ctx.translate(9, padT + 42); ctx.rotate(-Math.PI / 2); ctx.fillText("death →", 0, 0); ctx.restore();
  ctx.fillStyle = "rgba(251,191,36,.7)";
  ctx.fillText(`ε ${Number(tda.epsilon || 0).toFixed(3)}`, Math.min(w - padR - 44, epsX + 4), padT + 9);
}

function renderErrorExplorer() {
  const list = $("#analysis-error-list");
  const label = $("#error-filter-label");
  if (!list) return;
  const diag = datasetDiagnostics();
  $$("#error-modes button").forEach((button) => button.classList.toggle("active", button.dataset.mode === state.analysis.errorMode));
  if (!diag.rows.length) {
    if (label) label.textContent = "Noch keine Vorhersagen – Training starten.";
    list.innerHTML = `<div class="empty-small">Der Fehler-Explorer füllt sich, sobald der Buffer Vorhersagen hat.</div>`;
    return;
  }
  let rows = [...diag.rows];
  const filter = state.analysis.errorFilter;
  if (filter) {
    rows = rows.filter((row) => Math.round(row.target[filter.dim]) === filter.trueValue && Math.round(row.pred[filter.dim]) === filter.predValue);
  } else if (state.analysis.errorMode === "errors") {
    rows = rows.filter((row) => !row.exact);
  } else if (state.analysis.errorMode === "correct") {
    rows = rows.filter((row) => row.exact);
  }
  rows.sort((a, b) => b.err - a.err || a.slot - b.slot);
  if (label) {
    label.textContent = filter
      ? `Zellenfilter · b${filter.dim}: wahr ${filter.trueValue} → vorhergesagt ${filter.predValue} · ${rows.length} Beispiel(e)`
      : `${state.analysis.errorMode === "correct" ? "Richtige" : state.analysis.errorMode === "all" ? "Alle" : "Top-Fehler"} · ${rows.length}/${diag.rows.length} · ${diag.correct.length} exakt`;
  }
  const shown = rows.slice(0, 12);
  if (!shown.length) {
    list.innerHTML = `<div class="empty-small">${filter ? "Keine Beispiele in dieser Confusion-Zelle." : state.analysis.errorMode === "errors" ? "Keine gerundeten Fehler – das Netz passt im Buffer." : "Keine Beispiele."}</div>`;
    return;
  }
  list.innerHTML = shown.map((row) => {
    const target = row.target.join(",");
    const pred = row.pred.join(",");
    const badge = row.exact ? "ok" : row.err <= 1 ? "near" : "bad";
    return `<button class="error-card" type="button" data-error-slot="${row.slot}" data-help="Beispiel #${row.slot + 1} · ${esc(compositionSummary(row.item.composition) || "leer")} · Ziel [${target}] → Netz [${pred}] · Δ ${row.err}. Klick öffnet das Beispiel in der Sonde.">
      <canvas data-error-slot="${row.slot}" aria-hidden="true"></canvas>
      <span class="error-card-body"><b>#${row.slot + 1} · ${esc(compositionSummary(row.item.composition) || "leer")}</b><span>Ziel [${target}] → Netz [${pred}]</span><small>Δ ${row.err}${row.item.active ? " · im aktiven Batch" : ""}</small></span>
      <i class="error-badge ${badge}">${row.exact ? "ok" : `Δ${row.err}`}</i>
    </button>`;
  }).join("");
  $$("#analysis-error-list canvas").forEach((canvas) => {
    const slot = toInt(canvas.dataset.errorSlot, -1);
    const item = diag.dataset[slot];
    if (item) drawMiniSample(canvas, item);
  });
}



/* ----------------------------------------------------------- model summary */
function modelSummaryKey() {
  return `${state.snapshot?.step ?? 0}:${state.snapshot?.needs_restart ? 1 : 0}:${state.config?.net?.manual_widths?.join(",") || ""}`;
}

async function refreshModelSummary(force = false) {
  const status = $("#model-summary-status");
  if (!state.modelSummary && !state.snapshot?.arch) {
    if (status) status.textContent = "kein Modell";
    return;
  }
  const key = modelSummaryKey();
  const now = performance.now();
  if (state.modelSummaryLoading) return;
  if (!force && key === state.modelSummaryKey && state.modelSummary && now - state.modelSummaryLast < 1500) return;
  if (!force && key === state.modelSummaryKey && state.modelSummary) return;
  state.modelSummaryLoading = true;
  if (status) status.textContent = "lese Modell …";
  try {
    const res = await fetch("/api/model/summary");
    if (!res.ok) {
      let detail = res.statusText;
      try { const data = await res.json(); detail = data.detail || detail; } catch (_) { /* ignore */ }
      throw new Error(detail);
    }
    const data = await res.json();
    state.modelSummary = data;
    state.modelSummaryKey = key;
    state.modelSummaryLast = performance.now();
    renderModelSummary(data);
    if (status) status.textContent = `Schritt ${data.step} · ${data.backend}`;
  } catch (err) {
    if (status) status.textContent = err.message || "nicht verfügbar";
  } finally {
    state.modelSummaryLoading = false;
  }
}

function renderModelSummary(data) {
  const stats = $("#model-summary-stats");
  const flow = $("#model-summary-flow");
  const table = $("#model-summary-table");
  if (!stats || !flow || !table) return;
  const stageLabels = { encoder: "Encoder", head: "Head", output: "Output" };
  stats.innerHTML = `
    <div data-help="Summe aller Gewichte und Bias-Werte im aktuellen Modell."><span>Parameter</span><b>${fmtInt(data.total_params)}</b></div>
    <div data-help="Anzahl der Dense-/Encoder-Schichten in der Tabelle."><span>Layer</span><b>${data.layer_count}</b></div>
    <div data-help="DeepSets (pro Punkt + Pooling) oder flaches MLP über alle Koordinaten."><span>Modus</span><b>${esc(data.mode)}</b></div>
    <div data-help="Input-Dimension des Netzes. Bei DeepSets: N Punkte × 3 Koordinaten."><span>Input</span><b>${data.input_dim}${data.mode === "deepsets" ? ` · ${data.n_points}×3` : ""}</b></div>
    <div data-help="Drei Ausgänge: b₀, b₁, b₂."><span>Output</span><b>${data.output_dim} Betti</b></div>
    <div data-help="Optimizer und Lernrate des aktuellen Modells."><span>Optimizer</span><b>${esc(data.optimizer)} · ${fmtFloat(data.lr)}</b></div>
    <div data-help="Aktives Rechenbackend (PyTorch oder NumPy)."><span>Backend</span><b>${esc(data.backend)}</b></div>`;
  const chips = data.rows.map((row) => {
    const share = clamp(row.param_share || 0, 0, 1);
    const color = row.stage === "encoder" ? "#22d3ee" : row.stage === "output" ? "#a3e635" : "#a78bfa";
    return `<span class="model-flow-chip" style="--accent:${color};--share:${(0.35 + share * 0.65).toFixed(3)}" data-help="${esc(row.label)} · ${row.input_dim}→${row.output_dim} · ${fmtInt(row.params)} Params · σ=${esc(ACT_LABELS[row.activation] || row.activation)}"><b>${esc(row.label)}</b><small>${row.input_dim}→${row.output_dim} · ${fmtInt(row.params)} P</small></span>`;
  });
  flow.innerHTML = `<span class="model-flow-end">Input</span><i>→</i>${chips.join('<i>→</i>')}<i>→</i><span class="model-flow-end">Betti</span>`;
  table.innerHTML = `<table><thead><tr><th>#</th><th>Layer</th><th>Stage</th><th>Shape</th><th>Aktivierung</th><th>Params</th><th>Anteil</th><th>‖W‖</th><th>‖b‖</th><th>max |w|</th></tr></thead><tbody>` +
    data.rows.map((row, index) => {
      const share = clamp(row.param_share || 0, 0, 1);
      const color = row.stage === "encoder" ? "#22d3ee" : row.stage === "output" ? "#a3e635" : "#a78bfa";
      return `<tr data-help="${esc(row.label)} · ${row.input_dim}→${row.output_dim} · ${fmtInt(row.params)} Parameter (${(100 * share).toFixed(1)} %) · Gewichtsnorm ${row.weight_norm.toFixed(3)} · Biasnorm ${row.bias_norm.toFixed(3)}"><td>${index + 1}</td><td>${esc(row.label)}</td><td>${esc(stageLabels[row.stage] || row.stage)}</td><td>${row.input_dim}→${row.output_dim}</td><td>${esc(ACT_LABELS[row.activation] || row.activation)}</td><td>${fmtInt(row.params)}</td><td><span class="param-share-bar"><i style="width:${Math.max(2, share * 100)}%;background:${color}"></i></span><small>${(100 * share).toFixed(1)}%</small></td><td>${row.weight_norm.toFixed(3)}</td><td>${row.bias_norm.toFixed(3)}</td><td>${row.max_abs_weight.toFixed(3)}</td></tr>`;
    }).join("") + `</tbody></table>`;
}

function bindModelSummary() {
  $("#model-summary-refresh")?.addEventListener("click", () => refreshModelSummary(true));
}

/* ----------------------------------------------------- flight / circuit */
function flightFrames() {
  return state.mechanism?.journey || [];
}

function flightColor(mech, idx, mode, layerIndex) {
  if (mode === "layer") {
    const n = Math.max(1, (mech?.journey || []).length - 1);
    return rampColor(LAYER_RAMP, n ? layerIndex / n : 0.5);
  }
  return mechanismColor(mech, idx, mode);
}

function flightPositions(frames, t) {
  const n = frames.length;
  if (!n) return { coords: [], index: 0, next: 0, frac: 0 };
  if (n === 1) return { coords: frames[0].coords3 || [], index: 0, next: 0, frac: 0 };
  const pos = clamp(t, 0, 1) * (n - 1);
  const index = Math.min(n - 2, Math.floor(pos));
  const raw = pos - index;
  const frac = raw * raw * (3 - 2 * raw);
  const a = frames[index].coords3 || [];
  const b = frames[index + 1].coords3 || [];
  const coords = a.map((point, idx) => {
    const nextPoint = b[idx] || point;
    return [
      point[0] + (nextPoint[0] - point[0]) * frac,
      point[1] + (nextPoint[1] - point[1]) * frac,
      point[2] + (nextPoint[2] - point[2]) * frac,
    ];
  });
  return { coords, index, next: index + 1, frac };
}

function drawFlight() {
  const canvas = $("#flight-canvas");
  if (!canvas) return;
  const { ctx, w, h } = fitCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  const mech = state.mechanism;
  const frames = flightFrames();
  const empty = $("#flight-empty");
  if (!frames.length) {
    if (empty) empty.classList.remove("hidden");
    return;
  }
  if (empty) empty.classList.add("hidden");
  const pos = flightPositions(frames, state.flight.t);
  const all = frames.flatMap((frame) => frame.coords3 || []);
  const radius = Math.max(1e-6, ...all.map((point) => Math.max(Math.abs(point[0]), Math.abs(point[1]), Math.abs(point[2]))));
  const normalized = pos.coords.map((point) => [point[0] / radius, point[1] / radius, point[2] / radius]);
  const orbit = state.flight.orbit;
  const origin = projectOrbit([0, 0, 0], orbit, w, h);
  ctx.save();
  [[1, 0, 0], [0, 1, 0], [0, 0, 1]].forEach((axis, axisIndex) => {
    const end = projectOrbit(axis, orbit, w, h);
    ctx.strokeStyle = "rgba(34,211,238,.12)";
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(origin[0], origin[1]); ctx.lineTo(end[0], end[1]); ctx.stroke();
    const label = ["PC1", "PC2", "PC3"][axisIndex];
    const labelPos = projectOrbit(axis.map((value) => value * 1.08), orbit, w, h);
    ctx.fillStyle = "rgba(226,240,255,.72)";
    ctx.font = "9px ui-monospace, monospace";
    ctx.fillText(label, labelPos[0] + 3, labelPos[1] - 3);
  });
  const pts = normalized.map((point, idx) => {
    const q = projectOrbit(point, orbit, w, h);
    return { x: q[0], y: q[1], z: q[2], persp: q[3], idx };
  }).sort((a, b) => a.z - b.z);
  ctx.globalCompositeOperation = "lighter";
  for (const point of pts) {
    const color = flightColor(mech, point.idx, state.analysis.colorMode, pos.index);
    const sprite = pointSprite(color);
    const r = Math.max(1.4, Math.min(w, h) * 0.008 * point.persp * 2.2);
    ctx.globalAlpha = clamp(0.35 + 0.65 * (1 - (point.z + 1.4) / 2.8), 0.2, 1);
    ctx.drawImage(sprite, point.x - r, point.y - r, r * 2, r * 2);
  }
  ctx.restore();
  const now = performance.now();
  if (!state.flight.lastUi || now - state.flight.lastUi > 70) {
    state.flight.lastUi = now;
    updateFlightUI(mech, frames, pos);
  }
}

function renderFlightProgress(mech) {
  const wrap = $("#flight-progress");
  if (!wrap) return;
  const frames = mech?.journey || [];
  if (!frames.length) {
    wrap.innerHTML = `<span class="empty-small">Keine Layer-Frames.</span>`;
    return;
  }
  const sep = mech?.separable_from?.overall;
  wrap.innerHTML = frames.map((frame, index) => {
    const active = sep && (frame.id === sep.id || frame.label === sep.label);
    return `<button type="button" class="flight-layer-chip ${active ? "separable" : ""}" data-flight-layer="${index}" data-help="${esc(frame.label)} · PCA ${Math.round(100 * (frame.explained?.[0] || 0))}% · Klick springt zu diesem Layer."><b>${index + 1}</b><span>${esc(frame.label.replace(/Head /, "H").replace(/Encoder /, "E").replace(/ · (pre|post)/, ""))}</span></button>`;
  }).join("") + (sep ? `<span class="flight-sep-note">Trennbar ab ${esc(sep.label)} · MAE ${Number(sep.mae).toFixed(2)}</span>` : "");
}

function updateFlightUI(mech, frames, pos) {
  const row = mech?.rows?.[Math.round((pos.index + pos.frac))] || mech?.rows?.[pos.index];
  const current = frames[Math.round(pos.index + pos.frac)] || frames[pos.index];
  const layer = $("#flight-layer");
  if (layer) layer.textContent = current ? `${current.label} · ${current.shape.join("×")}` : "Layer –";
  const metrics = $("#flight-metrics");
  if (metrics) {
    const values = row?.probe_mae || [];
    metrics.innerHTML = `<div><span>b₀ MAE</span><b>${values[0] == null ? "–" : Number(values[0]).toFixed(2)}</b></div><div><span>b₁ MAE</span><b>${values[1] == null ? "–" : Number(values[1]).toFixed(2)}</b></div><div><span>b₂ MAE</span><b>${values[2] == null ? "–" : Number(values[2]).toFixed(2)}</b></div><div><span>Exact</span><b>${row?.probe_exact == null ? "–" : `${Math.round(100 * row.probe_exact)}%`}</b></div>`;
  }
  const sep = $("#flight-separable");
  if (sep) {
    const from = mech?.separable_from?.overall;
    sep.innerHTML = from ? `<b>Trennbar ab ${esc(from.label)}</b><span>Lineare Probe ≤ ${Number(mech.separable_from.threshold).toFixed(2)} · MAE ${Number(from.mae).toFixed(2)}</span>` : `<b>Noch nicht linear trennbar</b><span>Kein Layer unter MAE ${Number(mech?.separable_from?.threshold || 0.3).toFixed(2)}.</span>`;
  }
  const scrubber = $("#flight-scrubber");
  if (scrubber && document.activeElement !== scrubber) scrubber.value = String(state.flight.t);
  const status = $("#flight-status");
  if (status) status.textContent = `${frames.length} Layer · ${mech.quality || "auto"} · ${mech.n} Beispiele`;
  $$("#flight-progress .flight-layer-chip").forEach((button) => {
    button.classList.toggle("active", Number(button.dataset.flightLayer) === Math.round(pos.index + pos.frac));
  });
  const play = $("#flight-play");
  if (play) play.textContent = state.flight.playing ? "Pause" : (state.flight.t >= 0.999 ? "Nochmal" : "Play");
}

function renderCircuit() {
  const mech = state.mechanism;
  const dim = String(state.circuit.dim);
  const data = mech?.circuits?.dimensions?.[dim];
  const canvas = $("#circuit-canvas");
  if (!canvas) return;
  state.circuit.nodeScreen = [];
  const { ctx, w, h } = fitCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  const empty = $("#circuit-empty");
  if (!data?.nodes?.length) {
    if (empty) empty.classList.remove("hidden");
    return;
  }
  if (empty) empty.classList.add("hidden");
  const layers = data.layers || [];
  const left = 70, right = 26, top = 30, bottom = 40;
  const plotW = w - left - right, plotH = h - top - bottom;
  const xFor = (index) => left + (layers.length <= 1 ? plotW / 2 : (index / (layers.length - 1)) * plotW);
  const nodesByLayer = {};
  data.nodes.forEach((node) => { (nodesByLayer[node.layer_index] ||= []).push(node); });
  Object.values(nodesByLayer).forEach((nodes) => nodes.sort((a, b) => a.unit - b.unit));
  const nodePos = {};
  data.nodes.forEach((node) => {
    const layerNodes = nodesByLayer[node.layer_index] || [];
    const pos = layerNodes.indexOf(node);
    const y = top + ((pos + 1) / (layerNodes.length + 1)) * plotH;
    nodePos[node.id] = { x: xFor(node.layer_index), y };
  });
  const reveal = clamp(state.circuit.reveal, 0, layers.length);
  ctx.save();
  ctx.strokeStyle = "rgba(148,163,184,.12)";
  layers.forEach((layer, index) => {
    if (index > reveal + 0.01) return;
    const x = xFor(index);
    ctx.beginPath(); ctx.moveTo(x, top - 8); ctx.lineTo(x, h - bottom + 4); ctx.stroke();
    ctx.fillStyle = "rgba(148,163,184,.62)";
    ctx.font = "7px ui-monospace, monospace";
    ctx.save();
    ctx.translate(x, top - 13);
    ctx.rotate(-0.35);
    ctx.textAlign = "center";
    ctx.fillText(layer.label.replace(/Head /, "H").replace(/Encoder /, "E").replace(/ · (pre|post)/, "").slice(0, 16), 0, 0);
    ctx.restore();
  });
  const dimColor = ["#22d3ee", "#a78bfa", "#fbbf24"][state.circuit.dim] || "#a78bfa";
  data.edges.forEach((edge) => {
    const a = nodePos[edge.source];
    const b = nodePos[edge.target];
    if (!a || !b) return;
    const targetLayer = data.nodes.find((node) => node.id === edge.target)?.layer_index ?? 0;
    if (targetLayer > reveal + 0.01) return;
    const negative = edge.weight < 0;
    ctx.strokeStyle = negative ? `rgba(251,113,133,${0.12 + 0.6 * edge.norm})` : `rgba(34,211,238,${0.12 + 0.65 * edge.norm})`;
    ctx.lineWidth = 0.7 + 2.6 * edge.norm;
    ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
  });
  data.nodes.forEach((node) => {
    if (node.layer_index > reveal + 0.01) return;
    const point = nodePos[node.id];
    if (!point) return;
    const strength = clamp(Math.abs(node.corr), 0, 1);
    ctx.fillStyle = node.is_output ? dimColor : node.corr < 0 ? "#fb7185" : dimColor;
    ctx.globalAlpha = 0.45 + 0.55 * strength;
    ctx.beginPath(); ctx.arc(point.x, point.y, 2.8 + 4.2 * strength, 0, Math.PI * 2); ctx.fill();
    ctx.globalAlpha = 1;
    ctx.fillStyle = "rgba(226,240,255,.72)";
    ctx.font = "7px ui-monospace, monospace";
    ctx.fillText(node.is_output ? `b${state.circuit.dim}` : `#${node.unit}`, point.x + 7, point.y + 2);
    node.screen = point;
  });
  ctx.fillStyle = "rgba(148,163,184,.65)";
  ctx.font = "8px ui-monospace, monospace";
  ctx.fillText("Layer →", w - right - 38, h - 5);
  ctx.save(); ctx.translate(10, top + 50); ctx.rotate(-Math.PI / 2); ctx.fillText("Korrelation ↑", 0, 0); ctx.restore();
  ctx.restore();
  state.circuit.nodeScreen = data.nodes;
  updateCircuitUI(data);
}

function updateCircuitUI(data) {
  const now = performance.now();
  if (state.circuit.lastUi && now - state.circuit.lastUi < 80) return;
  state.circuit.lastUi = now;
  const status = $("#circuit-status");
  if (status) status.textContent = `${data.label} · ${data.nodes.length} Units · ${data.edges.length} Kanten`;
  const insight = $("#circuit-insight");
  if (insight) {
    const emergence = data.emergence_layer;
    const sep = state.mechanism?.separable_from?.dims?.find((item) => item.dim === state.circuit.dim);
    insight.innerHTML = `<b>${emergence ? `Circuit bildet sich ab ${esc(emergence.label)}` : "Noch kein starker Circuit"}</b><span>${emergence ? `Stärkste Korrelation ${Number(data.max_corr).toFixed(2)}.` : "Keine Unit über |Korrelation| 0,40."}${sep && sep.layer ? ` · Trennbar ab ${esc(sep.layer)} (MAE ${Number(sep.mae).toFixed(2)})` : ""}</span>`;
  }
  const legend = $("#circuit-legend");
  if (legend) {
    legend.innerHTML = `<span class="color-legend-title">CIRCUIT · ${esc(data.label)}</span><span class="color-swatch" style="color:#22d3ee"><i style="background:#22d3ee"></i>positive Korrelation</span><span class="color-swatch" style="color:#fb7185"><i style="background:#fb7185"></i>negative Korrelation</span><span class="micro">Kanten: echte Gewichte, Breite = Stärke.</span>`;
  }
  const nodes = $("#circuit-nodes");
  if (nodes) {
    nodes.innerHTML = data.nodes.slice(0, 10).map((node) => `<div class="circuit-node-row" data-help="${esc(node.layer_label)} · Unit #${node.unit} · Korrelation ${node.corr.toFixed(2)} zur Ziel-Betti-Zahl."><span>${esc(node.layer_label)}</span><b>#${node.unit}</b><i>${node.corr.toFixed(2)}</i></div>`).join("");
  }
}

function renderMethodCharts(data) {
  if (!data?.rows?.length) return;
  const rows = data.rows;
  const palette = { b0: "#22d3ee", b1: "#a78bfa", b2: "#fbbf24", mean: "#a3e635", knn: "#94a3b8" };
  const draw = (selector, lines, maxValue, title) => {
    const canvas = $(selector);
    if (!canvas) return;
    const { ctx, w, h } = fitCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    const left = 40, right = 16, top = 18, bottom = 32;
    const plotW = w - left - right, plotH = h - top - bottom;
    const yMax = Math.max(0.15, maxValue) * 1.12;
    const x = (index) => left + (rows.length <= 1 ? plotW / 2 : (index / (rows.length - 1)) * plotW);
    const y = (value) => top + (1 - Math.min(value, yMax) / yMax) * plotH;
    ctx.strokeStyle = "rgba(148,163,184,.1)";
    for (let i = 0; i <= 4; i += 1) {
      const yy = top + (i / 4) * plotH;
      ctx.beginPath(); ctx.moveTo(left, yy); ctx.lineTo(w - right, yy); ctx.stroke();
      ctx.fillStyle = "rgba(148,163,184,.55)"; ctx.font = "8px ui-monospace, monospace";
      ctx.fillText((yMax * (1 - i / 4)).toFixed(2), 2, yy + 3);
    }
    lines.forEach((line) => {
      const pts = rows.map((row, index) => {
        const value = line.value(row);
        return value == null || !Number.isFinite(value) ? null : { x: x(index), y: y(value) };
      }).filter(Boolean);
      if (!pts.length) return;
      ctx.beginPath();
      pts.forEach((point, index) => { if (index === 0) ctx.moveTo(point.x, point.y); else ctx.lineTo(point.x, point.y); });
      ctx.strokeStyle = line.color; ctx.lineWidth = line.width || 1.3; ctx.stroke();
      pts.forEach((point) => { ctx.fillStyle = line.color; ctx.beginPath(); ctx.arc(point.x, point.y, 1.8, 0, Math.PI * 2); ctx.fill(); });
    });
    ctx.fillStyle = "rgba(148,163,184,.65)"; ctx.font = "8px ui-monospace, monospace";
    ctx.fillText("Layer →", w - right - 34, h - 4);
    ctx.save(); ctx.translate(8, top + 44); ctx.rotate(-Math.PI / 2); ctx.fillText(title, 0, 0); ctx.restore();
  };
  const max = Math.max(0.15, ...rows.flatMap((row) => [...(row.probe_mae || []), row.knn_mae ?? 0]));
  draw("#method-linear-canvas", [
    { value: (row) => row.probe_mae?.[0], color: palette.b0 },
    { value: (row) => row.probe_mae?.[1], color: palette.b1 },
    { value: (row) => row.probe_mae?.[2], color: palette.b2 },
    { value: (row) => row.probe_mae_mean, color: palette.mean, width: 2 },
  ], max, "CV-MAE ↓");
  draw("#method-knn-canvas", [
    { value: (row) => row.probe_mae_mean, color: palette.mean, width: 2 },
    { value: (row) => row.knn_mae, color: palette.knn, width: 1.4 },
  ], max, "MAE ↓");
  draw("#method-dim-canvas", [
    { value: (row) => row.effective_rank, color: palette.mean, width: 2 },
    { value: (row) => row.participation, color: palette.b0, width: 1.3 },
  ], Math.max(1, ...rows.map((row) => row.effective_rank || 0), ...rows.map((row) => row.participation || 0)), "Dimension ↓");
  const best = rows.reduce((a, b) => (b.probe_mae_mean != null && (a.probe_mae_mean == null || b.probe_mae_mean < a.probe_mae_mean) ? b : a), rows[0]);
  const sep = data.separable_from || {};
  const dims = (sep.dims || []).map((item) => item.layer ? `${item.dim_label || `b${item.dim}`} ab ${esc(item.layer)}${item.mae == null ? "" : ` (${Number(item.mae).toFixed(2)})`}` : "").filter(Boolean);
  const linearInfo = $("#method-linear-info");
  if (linearInfo) linearInfo.innerHTML = `<b>Beste Gesamtschicht: ${esc(best?.label || "–")}</b><span>CV-MAE ${best?.probe_mae_mean == null ? "–" : Number(best.probe_mae_mean).toFixed(2)} · Exact ${best?.probe_exact == null ? "–" : `${Math.round(100 * best.probe_exact)}%`}</span><span>${sep.overall ? `Trennbar ab ${esc(sep.overall.label)} (MAE ${Number(sep.overall.mae).toFixed(2)})` : `Noch keine Schicht unter MAE ${Number(sep.threshold || 0.3).toFixed(2)}.`}</span>`;
  const knnInfo = $("#method-knn-info");
  if (knnInfo) knnInfo.innerHTML = `<b>Linear vs. lokal</b><span>Output linear ${data.output_mae == null ? "–" : Number(data.output_mae).toFixed(2)} · kNN ${best?.knn_mae == null ? "–" : Number(best.knn_mae).toFixed(2)}.</span><span>kNN besser = Cluster/local; linear besser = Richtung im Raum.</span>`;
  const dimInfo = $("#method-dim-info");
  if (dimInfo) dimInfo.innerHTML = `<b>Effektive Dimension</b><span>Beste Schicht ${esc(best?.label || "–")}: ${best?.effective_rank == null ? "–" : Number(best.effective_rank).toFixed(2)} von ${best?.shape?.[1] ?? "?"}.</span><span>Participation ${best?.participation == null ? "–" : Number(best.participation).toFixed(2)}.</span>`;
  const ckaInfo = $("#method-cka-info");
  if (ckaInfo) {
    let hi = { value: -1, a: 0, b: 0 };
    (data.cka || []).forEach((row, i) => row.forEach((value, j) => { if (i !== j && value > hi.value) hi = { value, a: i, b: j }; }));
    const labels = data.layer_labels || [];
    ckaInfo.innerHTML = `<b>Stärkste Ähnlichkeit</b><span>${esc(labels[hi.a] || "?")} ↔ ${esc(labels[hi.b] || "?")} · CKA ${Number(hi.value).toFixed(2)}</span><span>Ein CKA-Sprung zeigt, wo das Netz seine Repräsentation umbaut.</span>`;
  }
  const tdaInfo = $("#mechanism-method-text");
  if (tdaInfo && state.analysis.method === "tda" && state.analysis.data?.tda) {
    const tda = state.analysis.data.tda;
    tdaInfo.innerHTML = tda.available ? `TDA des gewählten Layers: Betti [${tda.betti.join(", ")}] bei ε=${Number(tda.epsilon).toFixed(3)}.` : `TDA: ${esc(tda.reason || "nicht verfügbar")}.`;
  }
}

function drawCircuit() {
  renderCircuit();
}

function bindFlightControls() {
  const flightMode = $("#flight-color-mode");
  if (flightMode) flightMode.value = state.analysis.colorMode;
  const canvas = $("#flight-canvas");
  if (canvas) {
    bindOrbitCanvas(canvas, state.flight.orbit);
    ["pointermove", "wheel"].forEach((eventName) => {
      canvas.addEventListener(eventName, () => { state.flight.dirty = true; }, { passive: true });
    });
  }
  renderAnalysisColorLegend(state.mechanism, "mechanism", "#flight-color-legend", state.analysis.colorMode);
  $("#flight-play")?.addEventListener("click", () => {
    if (!state.mechanism?.journey?.length) return;
    if (state.flight.t >= 0.999) state.flight.t = 0;
    state.flight.playing = !state.flight.playing;
    state.flight.last = performance.now();
    drawFlight();
  });
  $("#flight-scrubber")?.addEventListener("input", (event) => {
    state.flight.playing = false;
    state.flight.t = clamp(Number(event.target.value) || 0, 0, 1);
    drawFlight();
  });
  $("#flight-speed")?.addEventListener("input", (event) => {
    state.flight.speed = clamp(Number(event.target.value) || 1.2, 0.1, 5);
  });
  $("#flight-color-mode")?.addEventListener("change", (event) => setAnalysisColorMode(event.target.value));
  $("#flight-progress")?.addEventListener("click", (event) => {
    const button = event.target.closest("[data-flight-layer]");
    if (!button) return;
    const frames = flightFrames();
    if (!frames.length) return;
    state.flight.t = Number(button.dataset.flightLayer) / Math.max(1, frames.length - 1);
    state.flight.playing = false;
    drawFlight();
  });
}

function bindCircuitControls() {
  $("#circuit-dim")?.addEventListener("change", (event) => {
    state.circuit.dim = toInt(event.target.value, 1);
    state.circuit.reveal = 99;
    state.circuit.playing = false;
    state.circuit.lastUi = 0;
    drawCircuit();
  });
  $("#circuit-play")?.addEventListener("click", () => {
    if (!state.mechanism?.circuits?.dimensions?.[String(state.circuit.dim)]) return;
    state.circuit.reveal = 0;
    state.circuit.playing = true;
    state.circuit.last = performance.now();
    state.circuit.lastUi = 0;
    drawCircuit();
  });
  $("#circuit-canvas")?.addEventListener("click", (event) => {
    const canvas = event.currentTarget;
    const rect = canvas.getBoundingClientRect();
    const x = event.clientX - rect.left;
    const y = event.clientY - rect.top;
    const nodes = state.circuit.nodeScreen || [];
    let nearest = null;
    let best = 18;
    for (const node of nodes) {
      if (!node.screen) continue;
      const dist = Math.hypot(node.screen.x - x, node.screen.y - y);
      if (dist < best) { best = dist; nearest = node; }
    }
    if (!nearest) return;
    state.analysis.layer = nearest.layer;
    focusAnalysisLayer(nearest.layer, { scroll: false });
    activateAnalysisTab("probe");
  });
}

function bindAnalysisCockpit() {
  bindAnalysisTooltips();
  bindFlightControls();
  bindCircuitControls();
  bindModelSummary();
  $("#layer-preview-close")?.addEventListener("click", closeLayerPreview);
  $("#layer-preview-modal")?.addEventListener("click", (event) => {
    if (event.target === $("#layer-preview-modal")) closeLayerPreview();
  });
  $("#layer-preview-open")?.addEventListener("click", () => {
    const preview = state.preview;
    closeLayerPreview();
    if (!preview) return;
    state.analysis.data = preview;
    state.analysis.catalog = preview.layer_catalog;
    state.analysis.source = preview.source;
    state.analysis.layer = preview.layer_id;
    state.analysis.sample = preview.sample.index;
    populateAnalysisLayers(preview.layer_catalog, preview.source, preview.layer_id);
    renderAnalysis(preview);
    renderAnalysisOverview();
    activateAnalysisTab("probe");
  });
  $("#analysis-help")?.addEventListener("click", () => $("#analysis-help-panel")?.classList.toggle("hidden"));
  $("#analysis-help-close")?.addEventListener("click", () => $("#analysis-help-panel")?.classList.add("hidden"));
  $("#tab-analysis")?.addEventListener("click", (ev) => {
    const tabButton = ev.target.closest("[data-analysis-tab]");
    if (tabButton) {
      activateAnalysisTab(tabButton.dataset.analysisTab);
      return;
    }
    const action = ev.target.closest("[data-overview-action]");
    if (action) {
      const kind = action.dataset.overviewAction;
      if (kind === "train") activateTab("train");
      else if (kind === "best-layer") bestAnalysisLayer();
      else if (kind === "errors") scrollAnalysisSection("analysis-errors");
      else if (kind === "mechanism") { activateAnalysisTab("mechanics"); refreshMechanism(); }
      return;
    }
    const layer = ev.target.closest("[data-focus-layer]");
    if (layer) {
      focusAnalysisLayer(layer.dataset.focusLayer);
      return;
    }
    const errorCard = ev.target.closest("[data-error-slot]");
    if (errorCard) {
      const slot = toInt(errorCard.dataset.errorSlot, 0);
      state.analysis.sample = slot;
      state.analysis.source = "examples";
      state.analysis.layer = null;
      state.analysis.epsilon = null;
      populateAnalysisSamples();
      refreshAnalysis(true);
      scrollAnalysisSection("analysis-focus");
    }
  });
  $("#mechanism-probe-curve")?.addEventListener("click", (ev) => {
    const rect = ev.currentTarget.getBoundingClientRect();
    const x = ev.clientX - rect.left;
    const points = state.analysis.probeScreen || [];
    if (!points.length) return;
    const nearest = points.reduce((best, item) => Math.abs(item.x - x) < Math.abs(best.x - x) ? item : best, points[0]);
    focusAnalysisLayer(nearest.row.id, { scroll: false });
  });
  $("#landscape-show-knn")?.addEventListener("change", () => renderLandscape(state.mechanism));
  const quality = $("#mechanism-quality");
  if (quality) {
    quality.value = state.mechanismQuality;
    quality.addEventListener("change", () => {
      state.mechanismQuality = quality.value;
      localStorage.setItem("topolab-mechanism-quality", state.mechanismQuality);
      refreshMechanism(true, state.mechanismQuality === "auto" ? "auto" : state.mechanismQuality);
    });
  }
  $("#error-modes")?.addEventListener("click", (ev) => {
    const button = ev.target.closest("button[data-mode]");
    if (!button) return;
    state.analysis.errorMode = button.dataset.mode;
    state.analysis.errorFilter = null;
    renderErrorExplorer();
  });
  $("#error-clear")?.addEventListener("click", () => {
    state.analysis.errorFilter = null;
    renderErrorExplorer();
  });
  $("#analysis-layer-prev")?.addEventListener("click", () => stepAnalysisLayer(-1));
  $("#analysis-layer-next")?.addEventListener("click", () => stepAnalysisLayer(1));
  $("#analysis-best-layer")?.addEventListener("click", bestAnalysisLayer);
  $("#tda-views")?.addEventListener("click", (ev) => {
    const button = ev.target.closest("button[data-view]");
    if (!button) return;
    state.analysis.tdaView = button.dataset.view;
    $$("#tda-views button").forEach((item) => item.classList.toggle("active", item === button));
    if (state.analysis.data) renderAnalysisTDA(state.analysis.data);
  });
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && !$("#layer-preview-modal")?.classList.contains("hidden")) {
      closeLayerPreview();
      return;
    }
    if (state.activeTab !== "analysis" || ev.metaKey || ev.ctrlKey || ev.altKey) return;
    const tag = ev.target?.tagName?.toLowerCase();
    if (tag === "input" || tag === "select" || tag === "textarea" || ev.target?.isContentEditable) return;
    if (ev.key === "ArrowLeft" || ev.key === "ArrowRight") {
      ev.preventDefault();
      if (ev.shiftKey) { stepAnalysisLayer(ev.key === "ArrowLeft" ? -1 : 1); return; }
      const count = state.snapshot?.dataset?.length || 0;
      if (!count) return;
      state.analysis.sample = (state.analysis.sample + (ev.key === "ArrowLeft" ? -1 : 1) + count) % count;
      populateAnalysisSamples();
      refreshAnalysis(true);
    } else if (ev.key.toLowerCase() === "b") {
      ev.preventDefault(); bestAnalysisLayer();
    } else if (ev.key.toLowerCase() === "r") {
      ev.preventDefault(); refreshAnalysis(true);
    } else if (ev.key.toLowerCase() === "c") {
      ev.preventDefault();
      const modes = ["b0", "b1", "b2", "error", "margin", "saliency", "structure", "complexity", "layer"];
      const next = modes[(modes.indexOf(state.analysis.colorMode) + 1) % modes.length];
      setAnalysisColorMode(next);
      renderLandscape(state.mechanism);
    } else if (ev.key.toLowerCase() === "t") {
      ev.preventDefault();
      state.analysis.tdaView = state.analysis.tdaView === "diagram" ? "barcode" : "diagram";
      $$("#tda-views button").forEach((button) => button.classList.toggle("active", button.dataset.view === state.analysis.tdaView));
      if (state.analysis.data) renderAnalysisTDA(state.analysis.data);
    } else if (ev.key === "?") {
      ev.preventDefault();
      toast("←/→ Beispiel · Shift+←/→ Layer · B beste Schicht · R neu messen · C Farbe · T Barcode/Diagramm");
    }
  });
}


function analysisPointInfo(data, idx) {
  if (!data) return null;
  if (data.source === "points") {
    const label = (data.input_labels || [])[idx] || 0;
    const instance = (data.sample?.composition || [])[label];
    const importance = data.saliency?.importance?.[idx];
    return {
      color: instance ? typeColor(instance.kind) : PALETTE[label % PALETTE.length],
      title: `Punkt ${idx + 1}${instance ? ` · ${typeLabel(instance.kind)}` : ""}`,
      lines: [
        instance ? `Instanz #${label + 1} · ${instance.short || instance.kind}` : `Instanz #${label + 1}`,
        importance == null ? "keine Saliency" : `∂ŷ/∂x = ${Number(importance).toFixed(4)}`,
      ],
    };
  }
  const target = (data.example_targets || [])[idx] || [];
  const pred = (data.example_preds || [])[idx] || null;
  const composition = (data.example_compositions || [])[idx]
    || state.snapshot?.dataset?.[idx]?.composition
    || [];
  const diffs = target.map((value, dim) => pred ? Math.abs(Math.round(value) - Math.round(pred[dim] || 0)) : null);
  const err = diffs.every((value) => value == null) ? null : diffs.reduce((sum, value) => sum + (value || 0), 0);
  return {
    color: composition.length ? structureColor(composition) : "#94a3b8",
    title: `Beispiel #${idx + 1} · ${compositionSummary(composition) || "leer"}`,
    lines: [
      `Ziel [${target.map((value) => Math.round(value)).join(", ")}]`,
      pred ? `Netz [${pred.map((value) => Math.round(value)).join(", ")}]` : "keine Vorhersage",
      err == null ? "" : err === 0 ? "exakt richtig" : `Δ ${err} · klick öffnet Beispiel`,
    ].filter(Boolean),
  };
}

function showAnalysisHover(canvas, data, event) {
  const tip = $("#analysis-hover");
  if (!tip) return;
  const rect = canvas.getBoundingClientRect();
  const x = event.clientX - rect.left;
  const y = event.clientY - rect.top;
  const points = state.analysis.pcaScreen || [];
  let nearest = null;
  let best = 18;
  for (const point of points) {
    const dist = Math.hypot(point.x - x, point.y - y);
    if (dist < best) { best = dist; nearest = point; }
  }
  if (!nearest) { tip.classList.add("hidden"); return; }
  const info = analysisPointInfo(data, nearest.idx);
  if (!info) { tip.classList.add("hidden"); return; }
  tip.innerHTML = `<b style="color:${info.color}">${esc(info.title)}</b>${info.lines.map((line) => `<span>${esc(line)}</span>`).join("")}`;
  const wrap = canvas.closest(".lab-canvas-wrap");
  const wrapRect = wrap ? wrap.getBoundingClientRect() : rect;
  const left = clamp(event.clientX - wrapRect.left + 14, 8, Math.max(8, wrapRect.width - 236));
  const top = clamp(event.clientY - wrapRect.top + 12, 8, Math.max(8, wrapRect.height - 90));
  tip.style.left = `${left}px`;
  tip.style.top = `${top}px`;
  tip.classList.remove("hidden");
}

function bindAnalysisHover() {
  const canvas = $("#analysis-pca");
  if (!canvas) return;
  let down = null;
  canvas.addEventListener("pointermove", (event) => {
    if (!state.analysis.data) return;
    showAnalysisHover(canvas, state.analysis.data, event);
  });
  canvas.addEventListener("pointerleave", () => $("#analysis-hover")?.classList.add("hidden"));
  canvas.addEventListener("pointerdown", (event) => {
    down = { x: event.clientX, y: event.clientY };
  });
  canvas.addEventListener("pointerup", (event) => {
    if (!down) return;
    const moved = Math.hypot(event.clientX - down.x, event.clientY - down.y);
    down = null;
    const data = state.analysis.data;
    if (moved > 5 || !data || data.source !== "examples") return;
    const rect = canvas.getBoundingClientRect();
    const x = event.clientX - rect.left;
    const y = event.clientY - rect.top;
    let nearest = null;
    let best = 18;
    for (const point of state.analysis.pcaScreen || []) {
      const dist = Math.hypot(point.x - x, point.y - y);
      if (dist < best) { best = dist; nearest = point; }
    }
    if (!nearest) return;
    state.analysis.sample = nearest.idx;
    populateAnalysisSamples();
    refreshAnalysis(true);
  });
}

function bindAnalysisControls() {
  bindAnalysisCockpit();
  bindAnalysisHover();
  bindOrbitCanvas($("#analysis-pca"), state.analysis.orbit);
  bindOrbitCanvas($("#analysis-saliency"), state.analysis.saliencyOrbit);
  $("#analysis-source").addEventListener("change", () => {
    state.analysis.source = $("#analysis-source").value;
    state.analysis.layer = null;
    state.analysis.epsilon = null;
    refreshAnalysis(true);
  });
  $("#analysis-color-mode").value = state.analysis.colorMode;
  renderAnalysisColorLegend(state.analysis.data, "analysis");
  $("#analysis-color-mode").addEventListener("change", () => {
    setAnalysisColorMode($("#analysis-color-mode").value);
  });
  $("#analysis-layer").addEventListener("change", () => {
    state.analysis.layer = $("#analysis-layer").value;
    state.analysis.epsilon = null;
    refreshAnalysis(true);
  });
  $("#analysis-sample").addEventListener("change", () => {
    if (state.analysis.cycle.active) setAnalysisCycle(false);
    state.analysis.sample = toInt($("#analysis-sample").value, 0);
    refreshAnalysis(true);
  });
  $("#analysis-cycle")?.addEventListener("click", () => setAnalysisCycle(!state.analysis.cycle.active));
  $("#analysis-maxdim").addEventListener("change", () => {
    state.analysis.maxdim = toInt($("#analysis-maxdim").value, 1);
    refreshAnalysis(true);
  });
  $("#analysis-output").addEventListener("change", () => {
    state.analysis.output = toInt($("#analysis-output").value, 1);
    refreshAnalysis(true);
  });
  $("#analysis-epsilon").addEventListener("input", () => {
    state.analysis.epsilon = toFloat($("#analysis-epsilon").value, 0);
    $("#analysis-eps-val").textContent = state.analysis.epsilon.toFixed(4);
  });
  $("#analysis-epsilon").addEventListener("change", () => refreshAnalysis(true));
  $("#analysis-auto").addEventListener("change", () => {
    state.analysis.auto = $("#analysis-auto").checked;
    if (state.analysis.auto) refreshAnalysis(true);
  });
  $("#analysis-refresh").addEventListener("click", () => refreshAnalysis(true));
  $("#analysis-spin")?.addEventListener("change", () => { state.analysis.pca3dDirty = true; });
  $("#saliency-spin")?.addEventListener("change", () => { state.analysis.saliencyDirty = true; });
  $("#analysis-axes").addEventListener("click", (ev) => {
    const btn = ev.target.closest("button[data-axes]");
    if (!btn) return;
    state.analysis.axes = btn.dataset.axes;
    $$("#analysis-axes button").forEach((b) => b.classList.toggle("active", b === btn));
    if (state.analysis.data) renderAnalysisPCA(state.analysis.data);
  });
  $("#analysis-export").addEventListener("click", () => {
    if (!state.analysis.data) { toast("Noch keine Analyse", true); return; }
    const blob = new Blob([JSON.stringify(state.analysis.data, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url; link.download = "topolab-analysis.json";
    document.body.appendChild(link); link.click(); link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1500);
  });
  $("#analysis-export-png")?.addEventListener("click", () => {
    const canvas = $("#analysis-pca");
    if (!canvas || !state.analysis.data) { toast("Noch keine Projektion", true); return; }
    const link = document.createElement("a");
    link.href = canvas.toDataURL("image/png");
    link.download = `topolab-${state.analysis.data.layer_id || "layer"}-${state.analysis.colorMode}.png`;
    document.body.appendChild(link); link.click(); link.remove();
  });
}

/* ------------------------------------------------------------------- test */
const TEST_TYPE_ALIASES = {
  circle: "circle", kreis: "circle", ring: "circle",
  sphere: "sphere", kugel: "sphere",
  torus: "torus", "n-torus": "ntorus", ntorus: "ntorus",
  cylinder: "cylinder", zylinder: "cylinder",
  trefoil: "trefoil", knoten: "trefoil", knot: "trefoil",
  mobius: "mobius", "möbius": "mobius",
  hopf: "hopf", "hopf-link": "hopf", "link": "hopf",
  chain: "chain", kette: "chain", "torus-chain": "chain",
  borromean: "borromean", borromäisch: "borromean", "borromean-rings": "borromean",
  pants: "pants", hose: "pants", hosen: "pants", "pair-of-pants": "pants",
  genus: "genus", "genus-g": "genus", fläche: "genus",
  torusknot: "torusknot", "torus-knot": "torusknot", torusknoten: "torusknot",
};

function presetCompositionText(composition) {
  return (composition || []).map((row) => {
    const count = row.count_min === row.count_max ? String(row.count_min) : `${row.count_min}-${row.count_max}`;
    const type = row.type === "ntorus" ? "ntorus" : row.type;
    const spec = state.shapes?.specs?.[type];
    const n = row.n_max ?? row.n ?? spec?.n_default ?? 2;
    const nPart = spec && spec.n_max > spec.n_min ? ` n=${n}` : "";
    return `${count} ${type}${row.mode === "volume" ? " volume" : ""}${nPart}`;
  }).join(", ");
}

function parseTestComposition(text) {
  const rows = [];
  for (const part of text.split(/[,\n;]+/)) {
    const trimmed = part.trim();
    if (!trimmed) continue;
    const match = trimmed.match(/^(\d+)(?:\s*-\s*(\d+))?\s+([a-zäöüß-]+)(?:\s+(surface|volume|fläche|volumen))?(?:\s+n=(\d+))?$/i);
    if (!match) throw new Error(`Kann nicht lesen: „${trimmed}“`);
    const type = TEST_TYPE_ALIASES[match[3].toLowerCase()];
    if (!type) throw new Error(`Unbekannter Typ: ${match[3]}`);
    const cmin = parseInt(match[1], 10);
    const cmax = match[2] ? parseInt(match[2], 10) : cmin;
    const modeRaw = (match[4] || "surface").toLowerCase();
    const spec = state.shapes?.specs?.[type] || {};
    const nValue = clamp(toInt(match[5], spec.n_default ?? 2), spec.n_min ?? 1, spec.n_max ?? 7);
    rows.push({
      type, n: nValue, n_min: nValue, n_max: nValue, count_min: cmin, count_max: cmax,
      size_min: 0.55, size_max: 1.15,
      mode: modeRaw === "volume" || modeRaw === "volumen" ? "volume" : "surface",
    });
  }
  if (!rows.length) throw new Error("Leere Test-Komposition");
  return rows;
}

function buildTestPresets() {
  const select = $("#test-preset");
  if (!select) return;
  select.innerHTML = `<option value="">eigene Komposition</option>` +
    PRESETS.map((p) => `<option value="${p.id}">${esc(p.label)} · ${esc(p.hint)}</option>`).join("");
  select.addEventListener("change", () => {
    const preset = PRESETS.find((p) => p.id === select.value);
    if (preset) {
      $("#test-composition").value = presetCompositionText(preset.data.composition);
    }
  });
}

function testSeed() {
  const input = $("#test-seed");
  if (input) input.value = String(Math.floor(Math.random() * 1e9));
}

function renderTestExamples(examples) {
  const grid = $("#test-grid");
  if (!grid) return;
  if (!examples?.length) { grid.innerHTML = `<div class="empty-small">Keine Beispiele.</div>`; return; }
  grid.innerHTML = examples.map((sample) => {
    const target = sample.betti;
    const pred = sample.pred_rounded;
    const err = pred ? pred.reduce((sum, value, idx) => sum + Math.abs(value - target[idx]), 0) : null;
    return `<article class="batch-card" data-slot="${sample.slot}">
      <canvas data-slot="${sample.slot}"></canvas>
      <div class="batch-body">
        <div class="batch-comp">${esc(compositionSummary(sample.composition) || "leer")}</div>
        <div class="batch-betti"><span>Ziel</span><b>[${target.join(",")}]</b></div>
        <div class="batch-betti pred"><span>Netz</span><b>${pred ? `[${pred.join(",")}]` : "–"}</b></div>
        <div class="batch-err ${err == null ? "" : err === 0 ? "ok" : "no"}">${err == null ? "–" : err === 0 ? "ok" : `Δ ${err}`}</div>
      </div>
    </article>`;
  }).join("");
  $$("#test-grid canvas").forEach((canvas) => {
    const slot = toInt(canvas.dataset.slot, 0);
    const sample = examples.find((item) => item.slot === slot);
    if (sample) drawMiniSample(canvas, sample);
  });
}

async function generateTest() {
  if (!state.config) return;
  let composition;
  try { composition = parseTestComposition($("#test-composition").value); }
  catch (err) { toast(err.message, true); return; }
  const count = clamp(toInt($("#test-count").value, 24), 1, 128);
  const npoints = clamp(toInt($("#test-npoints").value, 128), 32, 4096);
  const seed = clamp(toInt($("#test-seed").value, 12345), 0, 2147483647);
  const data = JSON.parse(JSON.stringify(state.config.data));
  data.composition = composition;
  data.auto_mix = false;
  data.n_points = npoints;
  data.dataset_size = count;
  data.seed = seed;
  const status = $("#test-status");
  const button = $("#test-generate");
  const began = performance.now();
  beginStartup("dataset", `Generiere ${count} Test-Beispiele …`);
  status.textContent = "generiere …";
  button.disabled = true;
  try {
    const res = await fetch("/api/test/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ data, count, seed, augment: $("#test-augment").checked }),
    });
    if (!res.ok) {
      let detail = res.statusText;
      try { const err = await res.json(); detail = err.detail || detail; } catch (_) { /* ignore */ }
      throw new Error(detail);
    }
    const result = await res.json();
    state.test.data = result;
    $("#test-result-panel").style.display = "block";
    const correct = result.confusion?.exact_correct ?? 0;
    const total = result.confusion?.exact_total ?? result.count;
    $("#test-metrics").textContent = `${correct} von ${total} richtig · ${(100 * correct / Math.max(1, total)).toFixed(1)}% · MAE ${result.metrics.mae.map((v) => v.toFixed(2)).join(" / ")} · N=${result.n_points}`;
    renderConfusion($("#test-confusion"), result.confusion);
    renderTestExamples(result.examples);
    status.textContent = `${result.count} Beispiele · N=${result.n_points} · Seed ${result.seed}`;
    toast(`Unseen-Test fertig · ${result.count} Beispiele`);
  } catch (err) {
    status.textContent = err.message || "Test fehlgeschlagen";
    toast(err.message || "Test fehlgeschlagen", true);
  } finally {
    button.disabled = false;
    finishStartup(began);
  }
}

function bindTestControls() {
  buildTestPresets();
  testSeed();
  $("#test-generate").addEventListener("click", generateTest);
  $("#test-reroll").addEventListener("click", testSeed);
}

/* ----------------------------------------------------------------- models */
function updateModelDetails() {
  const details = $("#model-details");
  if (!details) return;
  const snapshot = state.snapshot;
  const config = state.config;
  if (!snapshot?.arch) {
    details.innerHTML = `<div class="empty-small">Noch kein Checkpoint geladen – Training starten oder Netz laden.</div>`;
    return;
  }
  const arch = snapshot.arch;
  const items = [
    ["Modus", arch.mode],
    ["Architektur", (arch.widths || []).join(" → ")],
    ["Encoder", arch.mode === "deepsets" ? `Breite ${arch.encoder_width}` : "flach"],
    ["Aktivierung", arch.activation],
    ["Parameter", fmtInt(arch.params)],
    ["Backend", arch.backend],
    ["Step / Epoche", `${snapshot.step} / ${snapshot.epoch}`],
    ["Datensatz", `${snapshot.dataset_total} Beispiele · N=${config?.data?.n_points}`],
    ["Punkte / Beispiel", fmtInt(config?.data?.n_points)],
    ["Config", compositionSummary((config?.data?.composition || []).flatMap((row) => [{ kind: row.type, short: row.type, n: row.n }]))],
  ];
  details.innerHTML = items.map(([label, value]) => `<div class="md-item"><span>${esc(label)}</span><b>${esc(String(value ?? "–"))}</b></div>`).join("");
}

function matrixBlockHTML(labels, matrix, title, correct, total) {
  const max = Math.max(1, ...matrix.flat());
  const head = [`<div class="cm-corner"></div>`, ...labels.map((label) => `<div class="cm-head">${label}</div>`)].join("");
  const rows = matrix.map((row, trueLabel) => {
    const cells = row.map((count, predLabel) => {
      const v = Math.max(0, Math.min(1, count / max));
      const cls = trueLabel === predLabel ? "diag" : "off";
      return `<div class="cm-cell ${count ? cls : ""}" style="--v:${v.toFixed(3)}" title="wahr ${labels[trueLabel]} → vorhergesagt ${labels[predLabel]}: ${count}">${count || ""}</div>`;
    }).join("");
    return `<div class="cm-head">${labels[trueLabel]}</div>${cells}`;
  }).join("");
  return `<div class="confusion-block">
    <div class="confusion-title"><span>${esc(title)} · wahr ↓ / vorhergesagt →</span><b>${correct}/${total}</b></div>
    <div class="confusion-matrix" style="grid-template-columns:28px repeat(${labels.length},minmax(0,1fr))">${head}${rows}</div>
  </div>`;
}

function renderTrainingDiagnosis(confusion) {
  const text = $("#diagnosis-text");
  const container = $("#training-confusion");
  const exact = $("#diagnosis-exact");
  if (!text || !container) return;
  if (!confusion) {
    text.textContent = "Noch keine Vorhersagen – Training starten.";
    container.innerHTML = "";
    if (exact) exact.textContent = "–";
    return;
  }
  const labels = ["b₀", "b₁", "b₂"];
  const total = confusion.total || 0;
  const errors = (confusion.correct || [0, 0, 0]).map((value) => total - value);
  const order = [0, 1, 2].sort((a, b) => errors[b] - errors[a]);
  let top = { count: 0, dim: 0, t: 0, p: 0 };
  (confusion.matrices || []).forEach((matrix, dim) => {
    matrix.forEach((row, t) => row.forEach((count, p) => {
      if (t !== p && count > top.count) top = { count, dim, t, p };
    }));
  });
  const pct = (100 * confusion.exact_correct / Math.max(1, confusion.exact_total)).toFixed(1);
  if (exact) exact.textContent = `${confusion.exact_correct}/${confusion.exact_total} · ${pct}%`;
  const dimLine = labels.map((label, idx) => `<span class="${errors[idx] ? "err" : "ok"}">${label} ${confusion.correct[idx]}/${total}</span>`).join(" · ");
  const worst = errors[order[0]] === 0
    ? "keine Fehler – alle Dimensionen perfekt."
    : `Die meisten Probleme: <b>${labels[order[0]]}</b> (${errors[order[0]]} Fehler), dann ${labels[order[1]]} (${errors[order[1]]}), ${labels[order[2]]} (${errors[order[2]]}).`;
  const confusionLine = top.count > 0
    ? `Häufigste Verwechslung: <b>${labels[top.dim]} ${top.t} → ${top.p}</b> (${top.count}×).`
    : "Keine Verwechslungen.";
  text.innerHTML = `<b>Exact:</b> ${confusion.exact_correct} von ${confusion.exact_total} richtig (${pct}%).<br>${dimLine}.<br>${worst}<br>${confusionLine}<br><span style="color:var(--dim)">Achsen der Matrix: Zeilen = wahrer Betti-Wert, Spalten = vorhergesagt. Werte > 3 sind Betti-Zahlen (z. B. b₁ = 7), keine Raumdimensionen.</span>`;
  if (confusion.overall) {
    container.innerHTML = matrixBlockHTML(
      confusion.overall.labels, confusion.overall.matrix,
      "Alle Betti-Werte gepoolt", confusion.overall.correct, confusion.overall.total,
    );
  } else {
    container.innerHTML = "";
  }
}

function markPausedLocally() {
  state.pauseRequested = true;
  if (!state.snapshot) return;
  state.snapshot = {
    ...state.snapshot,
    running: false,
    status: "paused",
    starting: false,
    sps: 0,
  };
  renderStatus(state.snapshot);
}

function layerEditorInputDim() {
  const encoder = $("#encoder")?.value || "deepsets";
  const encWidth = toInt($("#encoder-width")?.value, 64);
  const nPoints = toInt($("#n-points")?.value, 128);
  return encoder === "deepsets" ? 2 * encWidth : nPoints * 3;
}

function readLayerEditor() {
  return $$("#layer-editor .layer-number")
    .map((input) => clamp(toInt(input.value, 128), 8, 2048))
    .slice(0, 8);
}

function readLayerActivations() {
  const fallback = $("#activation")?.value || "relu";
  return $$("#layer-editor .layer-act")
    .map((select) => select.value || fallback)
    .slice(0, 8);
}

function layerActivationOptions(selected) {
  return Object.entries(ACT_LABELS).map(([value, label]) =>
    `<option value="${value}"${value === selected ? " selected" : ""}>${esc(label)}</option>`
  ).join("");
}

function estimateLayerParams(widths) {
  const inputDim = layerEditorInputDim();
  let total = 0;
  let prev = inputDim;
  for (const width of widths) {
    total += prev * width + width;
    prev = width;
  }
  total += prev * 3 + 3;
  const encoder = $("#encoder")?.value || "deepsets";
  if (encoder === "deepsets") {
    const enc = toInt($("#encoder-width")?.value, 64);
    total += 3 * enc + enc + enc * enc + enc;
  }
  return total;
}

function updateLayerEditorMeta() {
  const widths = readLayerEditor();
  const inputDim = layerEditorInputDim();
  const dim = $("#layer-input-dim");
  const params = $("#layer-param-estimate");
  if (dim) dim.textContent = `Input ${fmtInt(inputDim)} · Output 3`;
  if (params) params.textContent = `≈ ${fmtInt(estimateLayerParams(widths))} Parameter`;
  const add = $("#btn-add-layer");
  if (add) add.disabled = widths.length >= 8;
  const hidden = $("#manual-widths");
  if (hidden) hidden.value = widths.join(", ");
}

function renderLayerEditor(widths, activations = null) {
  const editor = $("#layer-editor");
  if (!editor) return;
  const values = (widths || []).map((w) => clamp(toInt(w, 128), 8, 2048)).slice(0, 8);
  if (!values.length) {
    editor.innerHTML = `<div class="empty-small">Keine Hidden-Layer – das Netz ist linear.</div>`;
    updateLayerEditorMeta();
    return;
  }
  const globalAct = $("#activation")?.value || "relu";
  const acts = (activations || []).slice(0, values.length);
  while (acts.length < values.length) acts.push(globalAct);
  const inputDim = layerEditorInputDim();
  editor.innerHTML = values.map((width, index) => {
    const layerInput = index === 0 ? inputDim : values[index - 1];
    const pct = Math.max(4, Math.min(100, (Math.log(width / 8) / Math.log(2048 / 8)) * 100));
    const act = ACT_LABELS[acts[index]] ? acts[index] : globalAct;
    return `<div class="layer-card" data-layer-index="${index}">
      <div class="layer-card-head"><strong>Layer ${index + 1}</strong><small>${fmtInt(layerInput)} → ${fmtInt(width)}</small>
        <div class="layer-card-actions"><button class="layer-copy" type="button" title="Layer kopieren und danach einfügen">+</button><button class="layer-del" type="button" title="Layer entfernen" ${values.length <= 1 ? "disabled" : ""}>−</button></div>
      </div>
      <div class="layer-width-row">
        <input class="layer-range" type="range" min="8" max="2048" step="8" value="${width}" />
        <input class="layer-number" type="number" min="8" max="2048" step="8" value="${width}" />
      </div>
      <div class="layer-bar"><i style="width:${pct}%"></i></div>
      <div class="layer-card-foot"><span>${fmtInt(width)} Neuronen</span><label class="layer-act-row"><span>σ</span><select class="layer-act">${layerActivationOptions(act)}</select></label></div>
    </div>`;
  }).join("");
  updateLayerEditorMeta();
}

function updateLayerCard(card, value) {
  const width = clamp(toInt(value, 128), 8, 2048);
  const range = $(".layer-range", card);
  const number = $(".layer-number", card);
  if (range) range.value = width;
  if (number) number.value = width;
  const pct = Math.max(4, Math.min(100, (Math.log(width / 8) / Math.log(2048 / 8)) * 100));
  const bar = $(".layer-bar i", card);
  if (bar) bar.style.width = `${pct}%`;
  const foot = $(".layer-card-foot", card);
  if (foot) foot.textContent = `${fmtInt(width)} Neuronen`;
  updateLayerEditorMeta();
}

function bindLayerEditor() {
  $("#btn-add-layer")?.addEventListener("click", () => {
    const widths = readLayerEditor();
    if (widths.length >= 8) return;
    const acts = readLayerActivations();
    widths.push(128);
    acts.push($("#activation")?.value || "relu");
    renderLayerEditor(widths, acts);
    setArchMode("manual");
    pushConfig();
  });
  $("#layer-editor")?.addEventListener("input", (ev) => {
    const card = ev.target.closest(".layer-card");
    if (!card) return;
    if (ev.target.matches(".layer-range, .layer-number")) {
      updateLayerCard(card, ev.target.value);
      pushConfigSoon();
    }
  });
  $("#layer-editor")?.addEventListener("change", (ev) => {
    if (ev.target.matches(".layer-range, .layer-number, .layer-act")) {
      if (ev.target.matches(".layer-act")) updateLayerEditorMeta();
      pushConfigSoon.flush();
    }
  });
  $("#layer-editor")?.addEventListener("click", (ev) => {
    const copy = ev.target.closest(".layer-copy");
    const del = ev.target.closest(".layer-del");
    if (!copy && !del) return;
    const card = (copy || del).closest(".layer-card");
    const index = toInt(card?.dataset.layerIndex, 0);
    const widths = readLayerEditor();
    const acts = readLayerActivations();
    if (copy) {
      if (widths.length >= 8) return;
      widths.splice(index + 1, 0, widths[index]);
      acts.splice(index + 1, 0, acts[index]);
    } else {
      if (widths.length <= 1) return;
      widths.splice(index, 1);
      acts.splice(index, 1);
    }
    renderLayerEditor(widths, acts);
    pushConfig();
  });
  $("#arch-presets")?.addEventListener("click", (ev) => {
    const btn = ev.target.closest("button[data-arch]");
    if (!btn) return;
    const widths = btn.dataset.arch.split(",").map((v) => toInt(v, 128));
    renderLayerEditor(widths, widths.map(() => $("#activation")?.value || "relu"));
    setArchMode("manual");
    pushConfig();
  });
  // Dependent input dimension (encoder / encoder width / N points).
  ["encoder", "encoder-width", "n-points"].forEach((id) => {
    const el = document.getElementById(id);
    if (!el) return;
    el.addEventListener("input", () => renderLayerEditor(readLayerEditor(), readLayerActivations()));
    el.addEventListener("change", () => renderLayerEditor(readLayerEditor(), readLayerActivations()));
  });
}

/* --------------------------------------------------------------- controls */
function bindControls() {
  $("#btn-start").addEventListener("click", async () => {
    const running = state.snapshot?.running;
    if (running) {
      // Optimistic pause: the UI reacts before the server is allowed to finish
      // its current model step. The final full snapshot follows shortly.
      markPausedLocally();
      try {
        const res = await api("/api/session/pause", {});
        if (res && res.type !== "ack") applySnapshot(res);
      } catch (err) {
        toast(err.message, true);
      }
      return;
    }
    const startupBegan = performance.now();
    state.pauseRequested = false;
    state.freezeView = false;
    const freeze = $("#view-freeze");
    if (freeze) freeze.checked = false;
    activateTab("train");
    beginStartup("model", "Training wird vorbereitet …");
    try {
      const res = await api("/api/session/start", {});
      applySnapshot(res);
    } catch (err) {
      toast(err.message, true);
    } finally {
      finishStartup(startupBegan);
    }
  });

  $("#mini-loss").addEventListener("click", () => activateTab("train"));
  $("#btn-reset").addEventListener("click", async () => {
    const startupBegan = performance.now();
    beginStartup("model", "Modell und Datensatz werden neu erzeugt …");
    try {
      const res = await api("/api/session/reset", {});
      state.history = [];
      state.lastStep = -1;
      state.logs = [];
      applySnapshot(res);
      renderSampleLog();
      toast("Training und Modell zurückgesetzt");
    } catch (err) {
      toast(err.message, true);
    } finally {
      finishStartup(startupBegan);
    }
  });

  $("#btn-preview").addEventListener("click", async () => {
    try {
      const res = await api("/api/preview", {});
      applySnapshot(res);
    } catch (err) {
      toast(err.message, true);
    }
  });

  $("#btn-add-shape").addEventListener("click", () => {
    const row = { type: "torus", count_min: 1, count_max: 1, size_min: 0.6, size_max: 1.0, mode: "surface", n: 2 };
    const list = $("#composition-list");
    const count = $$(".comp-row", list).length;
    const node = makeCompRow(row, count);
    list.appendChild(node);
    updateCompSummary();
    pushConfig();
  });

  $("#composition-list").addEventListener("change", (ev) => {
    const row = ev.target.closest(".comp-row");
    if (row) {
      if (ev.target.matches(".comp-type")) {
        const spec = state.shapes?.specs?.[ev.target.value] || {};
        const hasN = (spec.n_max ?? 2) > (spec.n_min ?? 1);
        row.classList.toggle("has-n", hasN);
        const mode = $(".comp-mode", row);
        if (mode) {
          const vol = $('option[value="volume"]', mode);
          if (vol) vol.disabled = spec.supports_volume === false;
          if (spec.supports_volume === false) mode.value = "surface";
        }
        const nMin = $(".comp-nmin", row);
        const nMax = $(".comp-nmax", row);
        if (nMin && nMax) {
          const lo = spec.n_min ?? 1;
          const hi = spec.n_max ?? 7;
          const defaultValue = clamp(spec.n_default ?? lo, lo, hi);
          nMin.min = String(lo); nMin.max = String(hi);
          nMax.min = String(lo); nMax.max = String(hi);
          nMin.value = String(defaultValue);
          nMax.value = String(defaultValue);
          const label = $(".comp-npair span", row);
          if (label) label.textContent = spec.n_label || "n";
          const pair = $(".comp-npair", row);
          if (pair) pair.title = `${spec.n_label || "n"}-Bereich`;
        }
      }
      updateCompSummary();
      pushConfigSoon();
    }
  });
  $("#composition-list").addEventListener("input", (ev) => {
    if (ev.target.closest(".comp-row")) {
      updateCompSummary();
      pushConfigSoon();
    }
  });
  $("#composition-list").addEventListener("click", (ev) => {
    const del = ev.target.closest(".row-del");
    if (!del) return;
    const row = del.closest(".comp-row");
    if (row) row.remove();
    if (!$$("#composition-list .comp-row").length) {
      const list = $("#composition-list");
      list.appendChild(makeCompRow({ type: "torus", count_min: 1, count_max: 1, size_min: 0.7, size_max: 1.0, mode: "surface", n: 2 }, 0));
    }
    updateCompSummary();
    pushConfig();
  });

  $("#auto-mix").addEventListener("change", () => {
    updateAutoMixUI();
    updateCompSummary();
    pushConfig();
  });

  $("#n-points").addEventListener("input", () => { updateInDim(); pushConfigSoon(); });
  $("#n-points").addEventListener("change", () => pushConfigSoon.flush());
  $("#dataset-size").addEventListener("input", () => pushConfigSoon());
  $("#dataset-size").addEventListener("change", () => pushConfigSoon.flush());
  $("#seed").addEventListener("change", () => pushConfigSoon.flush());

  $$("#arch-mode button").forEach((btn) => {
    btn.addEventListener("click", () => {
      setArchMode(btn.dataset.value);
      pushConfig();
    });
  });
  $("#encoder").addEventListener("change", () => {
    updateEncoderUI();
    pushConfig();
  });
  ["encoder-width", "layers-min", "layers-max", "width-min", "width-max", "manual-widths", "activation"].forEach((id) => {
    const el = document.getElementById(id);
    el.addEventListener("input", () => pushConfigSoon());
    el.addEventListener("change", () => pushConfigSoon.flush());
  });

  bindSlider("#rot-jitter", "#rot-val", true);
  bindSlider("#scale-jitter", "#scale-val", true);
  bindSlider("#deform", "#deform-val", true);
  bindSlider("#stretch", "#stretch-val", true);
  bindSlider("#noise", "#noise-val", true);
  bindSlider("#new-ratio", "#new-ratio-val", true);
  $("#refresh-rate").addEventListener("input", () => pushConfigSoon());
  $("#refresh-rate").addEventListener("change", () => pushConfigSoon.flush());
  $("#start-buffer-max").addEventListener("change", () => {
    $("#dataset-size").value = $("#start-buffer-max").value;
    pushConfig();
  });
  $("#start-new-ratio").addEventListener("change", () => {
    const percent = clamp(toFloat($("#start-new-ratio").value, 20), 0, 100);
    $("#new-ratio").value = percent / 100;
    $("#new-ratio-val").textContent = `${Math.round(percent)}%`;
    pushConfig();
  });

  $("#val-augment").addEventListener("change", () => pushConfig());

  ["optimizer", "loss", "lr", "batch-size", "val-every", "val-size", "steps-per-sec", "weight-decay", "grad-clip"].forEach((id) => {
    const el = document.getElementById(id);
    el.addEventListener("input", () => pushConfigSoon());
    el.addEventListener("change", () => pushConfigSoon.flush());
  });

  $("#batch-size").addEventListener("input", () => {
    $("#batch-size-quick").value = $("#batch-size").value;
  });
  $("#batch-size").addEventListener("change", () => {
    $("#batch-size-quick").value = $("#batch-size").value;
  });
  $("#batch-size-quick").addEventListener("input", () => {
    $("#batch-size").value = $("#batch-size-quick").value;
    pushConfigSoon();
  });
  $("#batch-size-quick").addEventListener("change", () => {
    $("#batch-size").value = $("#batch-size-quick").value;
    pushConfigSoon.flush();
  });

  $("#btn-save-model").addEventListener("click", saveModel);
  $("#model-file").addEventListener("change", (ev) => {
    const file = ev.target.files?.[0];
    if (file) loadModelFile(file);
    ev.target.value = "";
  });
  $("#btn-batch-live").addEventListener("click", focusLive);
  $("#preset-grid").addEventListener("click", (ev) => {
    const btn = ev.target.closest(".preset-btn");
    if (btn) applyPreset(btn.dataset.id, { goTraining: false, reset: false });
  });
  $("#start-presets")?.addEventListener("click", (ev) => {
    const card = ev.target.closest(".start-card");
    if (card) applyPreset(card.dataset.id, { goTraining: true, reset: true });
  });
  $("#torus-gallery")?.addEventListener("click", (ev) => {
    const card = ev.target.closest(".torus-card");
    if (!card || card.classList.contains("empty")) return;
    const count = toInt(card.dataset.count, 1);
    const { points } = torusMixInputs();
    applyDataset(`Torus-Mix ${count}× T²`, torusMixData(count, count, points), { goTraining: true, reset: true });
  });
  $("#torus-load-mix")?.addEventListener("click", () => {
    const { max, points } = torusMixInputs();
    applyDataset(`Torus-Mix 1–${max}`, torusMixData(1, max, points), { goTraining: true, reset: true });
  });
  $("#torus-regenerate")?.addEventListener("click", () => {
    state.torusMix.seed = (state.torusMix.seed + 7919) & 0x7fffffff;
    refreshTorusMix();
  });
  ["torus-max", "torus-points"].forEach((id) => {
    $(`#${id}`)?.addEventListener("change", refreshTorusMix);
  });
  window.addEventListener("resize", debounce(renderTorusGallery, 150));
  $("#start-open-data")?.addEventListener("click", () => activateTab("data"));
  $("#batch-grid").addEventListener("click", (ev) => {
    const card = ev.target.closest(".batch-card");
    if (!card) return;
    focusSlot(toInt(card.dataset.slot, 0));
  });
  buildPresets();
  buildStartPresets();
  bindTabs();
  bindAnalysisControls();
  bindTestControls();
  bindMechanismControls();
  bindLayerEditor();
  bindBatchLazyRendering();

  $("#view-rotate").addEventListener("change", (ev) => {
    setViewerAutoRotate(ev.target.checked);
  });
  $("#view-freeze")?.addEventListener("change", (ev) => {
    state.freezeView = ev.target.checked;
    if (!state.freezeView && state.activeTab === "train") activateTab("train");
    toast(state.freezeView ? "Ansicht eingefroren" : "Ansicht folgt wieder dem Training", false, 1400);
  });
  $("#view-grid").addEventListener("change", (ev) => {
    setViewerGrid(ev.target.checked);
  });
  $("#view-glow").addEventListener("input", (ev) => {
    setViewerPointScale(toFloat(ev.target.value, 1.25));
  });

  const lossCanvas = $("#loss-chart");
  const lossTooltip = $("#chart-tooltip");
  if (lossCanvas && lossTooltip) {
    lossCanvas.addEventListener("mousemove", (ev) => {
      const geom = state.chartGeom;
      const hist = state.history.slice(-3000);
      if (!geom || !hist.length) return;
      const rect = lossCanvas.getBoundingClientRect();
      const mx = ev.clientX - rect.left;
      const t = clamp((mx - geom.padL) / Math.max(1, geom.plotW), 0, 1);
      const targetStep = geom.xMin + t * (geom.xMax - geom.xMin);
      let best = hist[0];
      for (const entry of hist) {
        if (Math.abs(entry[0] - targetStep) < Math.abs(best[0] - targetStep)) best = entry;
      }
      state.chartHover = best[0];
      state.chartDirty = true;
      const wrap = lossCanvas.parentElement;
      const wr = wrap.getBoundingClientRect();
      let left = ev.clientX - wr.left + 12;
      if (left + 178 > wr.width) left = ev.clientX - wr.left - 186;
      let top = ev.clientY - wr.top - 8;
      top = clamp(top, 4, wr.height - 86);
      lossTooltip.innerHTML = `<div class="tt-row"><span>Step</span><b>${best[0]}</b></div>` +
        `<div class="tt-row"><span>Train</span><b>${fmtLoss(best[1])}</b></div>` +
        `<div class="tt-row"><span>Val</span><b>${fmtLoss(best[2])}</b></div>` +
        `<div class="tt-row"><span>MAE</span><b>${fmt(best[3], 3)}</b></div>` +
        `<div class="tt-row"><span>Exact</span><b>${(100 * best[4]).toFixed(1)}%</b></div>`;
      lossTooltip.style.left = `${left}px`;
      lossTooltip.style.top = `${top}px`;
      lossTooltip.classList.remove("hidden");
    });
    lossCanvas.addEventListener("mouseleave", () => {
      state.chartHover = null;
      state.chartDirty = true;
      lossTooltip.classList.add("hidden");
    });
  }

  $("#chart-log").addEventListener("click", () => {
    state.chart.log = !state.chart.log;
    $("#chart-log").classList.toggle("active", state.chart.log);
    state.chartDirty = true;
  });
  $("#chart-smooth").addEventListener("click", () => {
    state.chart.smooth = !state.chart.smooth;
    $("#chart-smooth").classList.toggle("active", state.chart.smooth);
    state.chartDirty = true;
  });
  $("#chart-exact")?.addEventListener("click", () => {
    state.chart.exact = !state.chart.exact;
    $("#chart-exact").classList.toggle("active", state.chart.exact);
    $(".lg.exact")?.classList.toggle("hidden", !state.chart.exact);
    state.chartDirty = true;
  });

  window.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") $("#toast")?.classList.remove("show");
  });
}

function bindSlider(inputSel, labelSel, percent) {
  const input = $(inputSel);
  const label = $(labelSel);
  if (!input) return;
  const update = () => {
    label.textContent = percent ? `${Math.round(toFloat(input.value, 0) * 100)}%` : input.value;
    pushConfigSoon();
  };
  input.addEventListener("input", update);
  input.addEventListener("change", () => pushConfigSoon.flush());
}

/* ------------------------------------------------------------- betti setup */
function buildBettiCompare() {
  const wrap = $("#betti-compare");
  wrap.innerHTML = "";
  ["b₀", "b₁", "b₂"].forEach((label, idx) => {
    const row = document.createElement("div");
    row.className = `betti-row b${idx}`;
    row.dataset.i = String(idx);
    row.innerHTML = `
      <div class="betti-label">${label}</div>
      <div class="betti-track"><div class="betti-fill"></div><div class="betti-target"></div></div>
      <div class="betti-values"><span class="t">–</span><span class="p">–</span><span class="e">–</span></div>
    `;
    wrap.appendChild(row);
  });
}

function updateBettiCompare(target, pred) {
  $$("#betti-compare .betti-row").forEach((row, idx) => {
    const t = target ? target[idx] : null;
    const p = pred ? pred[idx] : null;
    const max = Math.max(Number(t) || 0, Number(p) || 0, 1);
    const fill = $(".betti-fill", row);
    const marker = $(".betti-target", row);
    const tEl = $(".t", row);
    const pEl = $(".p", row);
    const eEl = $(".e", row);
    fill.style.width = p == null ? "0%" : `${clamp((p / max) * 100, 0, 100)}%`;
    marker.style.left = t == null ? "-10px" : `${clamp((t / max) * 100, 0, 100)}%`;
    tEl.textContent = t == null ? "–" : t;
    pEl.textContent = p == null ? "–" : p;
    if (t == null || p == null) {
      eEl.textContent = "–";
      eEl.className = "e";
    } else {
      const d = p - t;
      eEl.textContent = d === 0 ? "ok" : (d > 0 ? `+${d}` : String(d));
      eEl.className = `e ${d === 0 ? "ok" : "no"}`;
    }
  });
}

/* ---------------------------------------------------------------- snapshot */
function appendHistory(entries) {
  if (!Array.isArray(entries)) return;
  for (const entry of entries) {
    if (!Array.isArray(entry) || entry.length < 5) continue;
    const step = Number(entry[0]);
    if (!Number.isFinite(step) || step <= state.lastStep) continue;
    state.history.push(entry);
    state.lastStep = step;
  }
  if (state.history.length > 16000) state.history.splice(0, state.history.length - 16000);
}

function applySnapshot(snapshot, opts = {}) {
  if (!snapshot) return;
  if (snapshot.reset) {
    state.history = [];
    state.lastStep = -1;
    state.logs = [];
    state.focusSlot = null;
  }
  if (snapshot.step < state.lastStep && !snapshot.reset) {
    state.history = [];
    state.lastStep = -1;
  }
  appendHistory(snapshot.history);
  if (snapshot.step > state.lastStep) state.lastStep = snapshot.step;
  renderMiniLoss();

  if (state.pauseRequested && snapshot.running) {
    snapshot = { ...snapshot, running: false, status: "paused", starting: false, sps: 0 };
  }
  if (!snapshot.running && state.pauseRequested) {
    state.pauseRequested = false;
  }
  if (snapshot.reset) state.pauseRequested = false;
  state.snapshot = snapshot;
  if (snapshot.backend) state.backend = snapshot.backend;

  if (snapshot.starting) {
    state.startupFromServer = true;
    showStartup(
      snapshot.stage_key || "model",
      snapshot.stage || "Training wird vorbereitet …",
    );
  } else if (snapshot.startup_finished) {
    finishStartup(state.startupBegan);
  }

  renderStatus(snapshot);
  renderArch(snapshot.arch, snapshot.needs_restart);
  renderTrainingDiagnosis(snapshot.confusion);
  const modelN = snapshot.arch?.n_points || state.config?.data?.n_points;
  const testN = $("#test-npoints");
  if (testN && modelN) {
    testN.value = modelN;
    testN.disabled = true;
    testN.title = "Wird durch das trainierte Netz fixiert";
  }

  if (snapshot.error && snapshot.error !== state.lastError) {
    toast(snapshot.error, true, 5000);
    state.lastError = snapshot.error;
  }
  if (!snapshot.error) state.lastError = null;

  state.datasetCache = Array.isArray(snapshot.dataset) ? snapshot.dataset : [];
  if (
    state.focusSlot != null
    && !state.datasetCache.some((item) => item.slot === state.focusSlot)
  ) {
    state.focusSlot = null;
  }
  const trainVisible = state.activeTab === "train";
  if (trainVisible && !state.freezeView) {
    renderDataset(state.datasetCache, snapshot);
    let hero = snapshot.sample;
    let allowLog = true;
    if (state.focusSlot != null) {
      const focused = state.datasetCache.find((item) => item.slot === state.focusSlot);
      if (focused) {
        hero = focused;
        allowLog = false;
      }
    }
    if (hero) {
      const heroKey = String(hero.id);
      if (heroKey !== state.sampleId) {
        state.sampleId = heroKey;
        renderSample(hero, snapshot, { log: allowLog, focus: state.focusSlot != null });
      } else {
        updatePredictionOnly(hero);
      }
    }
    if (snapshot.reset) {
      renderSampleLog();
    }
    state.chartDirty = true;
  }
  updateModelDetails();
  if (state.activeTab === "analysis") {
    populateAnalysisSamples();
    renderConfusion($("#confusion-grid"), snapshot.confusion);
    if ((snapshot.dataset?.length || 0) > 0) {
      if (state.analysis.auto && !state.analysis.cycle.active && !snapshot.starting) refreshAnalysis(false, true);
      if (snapshot.running && !snapshot.starting) scheduleMechanismRefresh(false);
      if (state.analysis.subtab === "model") refreshModelSummary(false);
    } else {
      if (state.analysis.cycle.active) setAnalysisCycle(false);
      state.analysis.data = null;
      state.analysis.catalog = null;
      setAnalysisStatus("Trainingsbuffer leer");
      renderAnalysisOverview();
      renderErrorExplorer();
    }
  }
}


function renderMiniLoss() {
  const btn = $("#mini-loss");
  const canvas = $("#mini-loss-canvas");
  if (!btn || !canvas) return;
  const show = state.activeTab !== "train" && state.history.length > 1;
  btn.classList.toggle("hidden", !show);
  if (!show) return;
  const { ctx, w, h } = fitCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  const history = state.history.slice(-120);
  const values = [];
  history.forEach((entry) => {
    if (Number.isFinite(Number(entry[1]))) values.push(Number(entry[1]));
    if (Number.isFinite(Number(entry[2]))) values.push(Number(entry[2]));
  });
  if (values.length < 2) return;
  const lo = Math.max(1e-9, Math.min(...values));
  const hi = Math.max(lo * 1.08, ...values);
  const x = (idx) => 3 + (idx / Math.max(1, history.length - 1)) * (w - 6);
  const y = (value) => h - 3 - ((Math.log(Math.max(value, lo)) - Math.log(lo)) / Math.max(1e-9, Math.log(hi) - Math.log(lo))) * (h - 6);
  ctx.strokeStyle = "rgba(148,163,184,.12)";
  ctx.beginPath(); ctx.moveTo(0, h - 3); ctx.lineTo(w, h - 3); ctx.stroke();
  const draw = (key, color) => {
    ctx.beginPath();
    let started = false;
    history.forEach((entry, idx) => {
      const value = Number(entry[key]);
      if (!Number.isFinite(value) || value <= 0) { started = false; return; }
      const px = x(idx), py = y(value);
      if (!started) { ctx.moveTo(px, py); started = true; } else ctx.lineTo(px, py);
    });
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.2;
    ctx.stroke();
  };
  draw(1, "#22d3ee");
  draw(2, "#f472b6");
  const last = history[history.length - 1];
  btn.title = `Mini-Loss · Train ${fmtLoss(last?.[1])} · Val ${fmtLoss(last?.[2])} · Klick öffnet Training`;
}

function renderStatus(s) {
  const running = !!s.running;
  const hasError = !!s.error;
  let status = s.status || (running ? "running" : "idle");
  if (hasError) status = "error";
  const pill = $("#status-pill");
  pill.className = `status-pill ${status}`;
  const labels = {
    running: "Läuft", paused: "Pausiert", idle: "Bereit",
    starting: "Startet …", error: "Fehler",
  };
  $("#status-text").textContent = labels[status] || status;
  $("#foot-status").textContent = labels[status] || status;
  $("#run-state").textContent = labels[status] || status;

  $("#top-step").textContent = fmtInt(s.step || 0);
  $("#top-sps").textContent = running ? fmt(s.sps, 1) : "0";
  $("#m-sps").textContent = running ? fmt(s.sps, 1) : "0";
  $("#m-train").textContent = fmtLoss(s.train_loss);
  $("#m-val").textContent = fmtLoss(s.val_loss);
  $("#m-mae").textContent = s.mae ? fmt(s.mae.reduce((a, b) => a + b, 0) / 3, 3) : "–";
  $("#m-mae").title = s.mae ? `b₀ ${fmt(s.mae[0], 3)} · b₁ ${fmt(s.mae[1], 3)} · b₂ ${fmt(s.mae[2], 3)}` : "";
  $("#m-exact").textContent = s.exact == null ? "–" : `${(s.exact * 100).toFixed(1)}%`;
  $("#m-params").textContent = s.arch?.params != null ? fmtInt(s.arch.params) : "–";
  $("#best-val").textContent = `best ${fmtLoss(s.best_val)}`;
  $("#m-train-sub").textContent = (state.config?.train?.loss || "mse").toUpperCase();
  $("#m-val-sub").textContent = `alle ${state.config?.train?.val_every ?? "–"}`;

  const exactMetric = $("#m-exact").closest(".metric");
  if (exactMetric) {
    exactMetric.classList.toggle("good", s.exact != null && s.exact >= 0.9);
    exactMetric.classList.toggle("bad", s.exact != null && s.exact < 0.35 && (s.step || 0) > 50);
  }

  const btn = $("#btn-start");
  const label = $("#btn-start-label");
  const ico = $("#btn-start-ico");
  btn.classList.toggle("running", running);
  btn.disabled = !!s.starting;
  if (s.starting) {
    label.textContent = "Startet …";
    ico.textContent = "◌";
  } else if (running) {
    label.textContent = "Pause";
    ico.textContent = "❚❚";
  } else if (s.needs_restart) {
    label.textContent = "Neu starten";
    ico.textContent = "▶";
  } else if (s.status === "paused") {
    label.textContent = "Fortsetzen";
    ico.textContent = "▶";
  } else {
    label.textContent = "Training starten";
    ico.textContent = "▶";
  }

  $("#restart-chip").classList.toggle("hidden", !s.needs_restart);
  if (s.needs_restart !== state.lastNeedsRestart) {
    if (s.needs_restart) toast("Änderung erfordert einen Neustart des Modells");
    state.lastNeedsRestart = s.needs_restart;
  }
}

function renderArch(arch, needsRestart) {
  const strip = $("#arch-strip");
  const visual = $("#arch-visual");
  if (!arch) {
    strip.innerHTML = `<span class="empty-small">Architektur wird beim Start gezogen</span>`;
    visual.innerHTML = `<span class="empty-small">–</span>`;
    $("#arch-act").textContent = "–";
    $("#arch-backend").textContent = "–";
    $("#arch-params").textContent = "–";
    $("#param-count").textContent = "–";
    $("#foot-arch").textContent = "–";
    return;
  }
  const mode = arch.mode || "flatten";
  const widths = arch.widths || [];
  const hidden = widths.slice(1, -1);
  const act = ACT_LABELS[arch.activation] || arch.activation;
  const encw = arch.encoder_width || 0;
  const modeLabel = mode === "deepsets" ? "DeepSets" : "Flach";
  $("#arch-act").textContent = act;
  $("#arch-backend").textContent = `${arch.backend}${needsRestart ? " · Neustart nötig" : ""}`;
  $("#arch-params").textContent = `${fmtInt(arch.params)} Parameter`;
  $("#param-count").textContent = fmtInt(arch.params);
  $("#foot-arch").textContent = `${modeLabel} · ${hidden.length} hidden · ${act}`;

  const boxes = [];
  if (mode === "deepsets") {
    strip.innerHTML = `
      <span class="arch-pill">3 / Punkt</span>
      <span class="arch-pill">enc ${fmtInt(encw)}</span>
      <span class="arch-pill act">mean+max</span>
      ${hidden.map((w) => `<span class="arch-pill">${fmtInt(w)}</span>`).join("")}
      <span class="arch-pill out">out ${fmtInt(widths[widths.length - 1])}</span>
    `;
    boxes.push({ w: 3, label: "point" });
    boxes.push({ w: encw, label: "enc" });
    boxes.push({ w: 2 * encw, label: "pool" });
    hidden.forEach((w) => boxes.push({ w, label: "dense" }));
    boxes.push({ w: widths[widths.length - 1], label: "out", out: true });
  } else {
    strip.innerHTML = `
      <span class="arch-pill">in ${fmtInt(widths[0])}</span>
      ${hidden.map((w) => `<span class="arch-pill">${fmtInt(w)}</span>`).join("")}
      <span class="arch-pill act">${esc(act)}</span>
      <span class="arch-pill out">out ${fmtInt(widths[widths.length - 1])}</span>
    `;
    boxes.push({ w: widths[0], label: "in" });
    hidden.forEach((w) => boxes.push({ w, label: "dense" }));
    boxes.push({ w: widths[widths.length - 1], label: "out", out: true });
  }

  visual.innerHTML = "";
  boxes.forEach((b, idx) => {
    if (idx > 0) {
      const sep = document.createElement("span");
      sep.className = "arch-sep";
      sep.textContent = "›";
      visual.appendChild(sep);
    }
    const box = document.createElement("div");
    box.className = `arch-layer${b.out ? " out" : ""}`;
    box.innerHTML = `${fmtInt(b.w)}<small>${b.label}</small>`;
    visual.appendChild(box);
  });
}

function renderChips(composition) {
  const wrap = $("#composition-chips");
  if (!wrap) return;
  if (!composition || !composition.length) {
    wrap.innerHTML = `<span class="chip"><i></i>keine Probe</span>`;
    return;
  }
  wrap.innerHTML = composition.map((c) => {
    const color = typeColor(c.kind);
    const mode = c.mode === "volume" ? "vol" : "fl";
    const short = c.kind === "ntorus"
      ? `n-T${c.n === 1 ? "¹" : "²"}`
      : c.short;
    return `<span class="chip"><i style="background:${color};box-shadow:0 0 8px ${color}"></i>${esc(short)} <b>${mode}</b> <span class="chip-betti">(${c.betti.join(",")})</span></span>`;
  }).join("");
}

function renderSample(sample, snapshot, opts = {}) {
  renderChips(sample.composition);
  viewerSetSample(sample);

  const target = sample.betti;
  const pred = sample.pred_rounded;
  const predText = pred ? `[${pred.join(", ")}]` : "–";
  $("#theory-betti").textContent = `[${target.join(", ")}]`;
  $("#pred-betti").textContent = predText;
  for (let i = 0; i < 3; i++) {
    const t = $(`#mini-b${i}`);
    const p = $(`#mini-p${i}`);
    if (t) t.textContent = target[i];
    if (p) p.textContent = pred ? pred[i] : "–";
  }
  updateBettiCompare(target, pred);
  updatePredictionOnly(sample);

  const n = sample.points.length / 3;
  const sourceN = sample.source_points || n;
  const pointText = sourceN > n ? `${fmtInt(n)} von ${fmtInt(sourceN)}` : fmtInt(n);
  $("#viewer-caption").textContent = `${pointText} Punkte · ${sample.instances} Instanz${sample.instances === 1 ? "" : "en"}${viewerFallback ? " · 2D-Projektion" : " · ziehen = drehen · Mausrad = zoomen"}`;
  $("#foot-sample").textContent = opts.focus
    ? `Beispiel ${Number(sample.slot) + 1}`
    : `Probe · ${sample.id}`;
  $("#sample-title").textContent = opts.focus
    ? `Fokus · Beispiel ${Number(sample.slot) + 1}`
    : `Probe #${sample.id}`;

  if (pred && opts.log !== false) {
    const err = pred.reduce((acc, v, i) => acc + Math.abs(v - target[i]), 0);
    state.logs.unshift({
      step: snapshot?.step ?? state.snapshot?.step ?? 0,
      target: target.slice(),
      pred: pred.slice(),
      error: err,
    });
    if (state.logs.length > 6) state.logs.length = 6;
    renderSampleLog();
  }
}

function updatePredictionOnly(sample) {
  const target = sample.betti;
  const pred = sample.pred_rounded;
  if (!pred) {
    $("#pred-error").textContent = "wartet";
    $("#pred-error").classList.remove("good");
    return;
  }
  const err = pred.reduce((acc, v, i) => acc + Math.abs(v - target[i]), 0);
  $("#pred-error").textContent = err === 0 ? "perfekt" : `Δ ${err}`;
  $("#pred-error").style.color = err === 0 ? "var(--lime)" : "";
  updateBettiCompare(target, pred);
}

function renderSampleLog() {
  const wrap = $("#sample-log");
  if (!wrap) return;
  if (!state.logs.length) {
    wrap.innerHTML = `<div class="empty-small">Noch keine Proben</div>`;
    return;
  }
  wrap.innerHTML = state.logs.map((row) => {
    const t = row.target.join(",");
    const p = row.pred.join(",");
    return `<div class="log-row">
      <span>#${row.step}</span>
      <b>${t} <span class="log-pred">→ ${p}</span></b>
      <span class="${row.error === 0 ? "log-ok" : "log-bad"}">${row.error === 0 ? "ok" : `Δ${row.error}`}</span>
    </div>`;
  }).join("");
}

/* ------------------------------------------------------------------- batch */
function compositionSummary(composition) {
  const counts = new Map();
  for (const item of composition || []) {
    let label = item.kind === "ntorus"
      ? `n-T${item.n === 1 ? "¹" : "²"}`
      : (item.short || item.label || item.kind);
    if (item.mode === "volume") label += " vol";
    counts.set(label, (counts.get(label) || 0) + 1);
  }
  return [...counts.entries()]
    .map(([label, count]) => (count > 1 ? `${count}× ${label}` : label))
    .join(" · ");
}

function ensureBatchCards(grid, count) {
  const empty = $(".empty-small", grid);
  if (empty) empty.remove();
  const cards = $$(".batch-card", grid);
  while (cards.length > count) {
    cards.pop().remove();
  }
  while (cards.length < count) {
    const card = document.createElement("article");
    card.className = "batch-card";
    card.innerHTML = `
      <canvas></canvas>
      <div class="batch-body">
        <div class="batch-comp"></div>
        <div class="batch-betti"><span>Ziel</span><b class="b-target">–</b></div>
        <div class="batch-betti pred"><span>Netz</span><b class="b-pred">–</b></div>
        <div class="batch-err">wartet</div>
      </div>`;
    grid.appendChild(card);
    cards.push(card);
    if (batchObserver) batchObserver.observe(card);
  }
  return cards;
}

function renderDataset(batch, snapshot) {
  const grid = $("#batch-grid");
  if (!grid) return;
  const total = snapshot?.dataset_total ?? batch.length;
  const truncated = !!snapshot?.dataset_truncated;
  const bufferMax = snapshot?.dataset_size ?? state.config?.data?.dataset_size ?? "–";
  const newRatio = snapshot?.new_ratio ?? state.config?.data?.new_ratio ?? 0.2;
  const refreshRate = snapshot?.refresh_rate ?? state.config?.data?.refresh_rate ?? 0.01;
  const batchSize = state.config?.train?.batch_size ?? "–";
  const activeCount = Array.isArray(snapshot?.dataset_active) ? snapshot.dataset_active.length : 0;
  const shown = batch.length;
  let info = `Buffer ${total}/${bufferMax} · Batch ${activeCount}/${batchSize} · ${Math.round(newRatio * 100)}% neu · ${Math.round(refreshRate * 100)}% Refresh`;
  if (truncated) info += ` · ${shown} gezeigt`;
  $("#batch-info").textContent = info;
  $("#batch-hint").textContent = truncated
    ? `Der Replay-Buffer enthält ${total} Beispiele; aus Performance-Gründen werden ${shown} gezeigt. Kartenfarbe: grün = exakt, gelb = dazwischen, rot = größter Fehler im gezeigten Buffer; die aktive Batch ist zusätzlich markiert.`
    : "Replay-Buffer: neue Beispiele werden gespeichert und random wieder eingemischt. Kartenfarbe: grün = exakt, gelb = dazwischen, rot = größter Fehler im gezeigten Buffer; Klick pinnt den Fokus.";
  $("#btn-batch-live").classList.toggle("active", state.focusSlot == null);
  if (!batch.length) {
    grid.innerHTML = `<div class="empty-small">Noch kein Datensatz – Training starten.</div>`;
    renderBufferHeatmap(null);
    return;
  }
  const cards = ensureBatchCards(grid, batch.length);
  const now = performance.now();
  const drawMinis = now - state.lastMiniDraw >= 450;
  if (drawMinis) state.lastMiniDraw = now;
  const errors = batch.map((sample) => {
    if (!sample?.pred_rounded || !Array.isArray(sample.betti)) return null;
    return sample.pred_rounded.reduce((sum, value, idx) => sum + Math.abs(value - sample.betti[idx]), 0);
  });
  const maxError = Math.max(0, ...errors.filter((value) => value != null));
  const gridRect = grid.getBoundingClientRect();
  const viewTop = Math.max(0, gridRect.top);
  const viewBottom = Math.min(window.innerHeight, gridRect.bottom);
  cards.forEach((card, index) => {
    const sample = batch[index];
    if (!sample) return;
    const rect = card.getBoundingClientRect();
    const visible = rect.right > 0 && rect.left < window.innerWidth
      && rect.bottom >= viewTop - 120 && rect.top <= viewBottom + 120;
    card._lazyVisible = visible;
    if (!visible) {
      card._miniStale = true;
      return;
    }
    const target = sample.betti;
    const pred = sample.pred_rounded;
    const err = errors[index];
    const summary = compositionSummary(sample.composition) || "leer";
    const detail = (sample.composition || [])
      .map((item) => `${item.label} (${item.mode}) b=(${item.betti.join(",")})`)
      .join("\n");
    card.dataset.slot = String(sample.slot ?? index);
    card.title = detail;
    card.classList.toggle("selected", state.focusSlot === sample.slot);
    card.classList.toggle("active", !!sample.active);
    const comp = $(".batch-comp", card);
    comp.textContent = summary;
    comp.title = detail;
    $(".b-target", card).textContent = `[${target.join(",")}]`;
    $(".b-pred", card).textContent = pred ? `[${pred.join(",")}]` : "–";
    const error = $(".batch-err", card);
    error.textContent = err == null ? "wartet" : err === 0 ? "ok" : `Δ ${err}`;
    error.className = `batch-err ${err == null ? "" : err === 0 ? "ok" : "no"}`;
    if (err == null) {
      card.dataset.errorState = "waiting";
      card.classList.remove("worst");
      card.style.removeProperty("--err-color");
      card.style.removeProperty("--err-bg");
      card.style.removeProperty("--err-border");
      card.style.borderColor = "";
      card.style.background = "";
    } else {
      const t = maxError <= 0 ? 0 : clamp(err / maxError, 0, 1);
      const color = rampColor(["#22c55e", "#fbbf24", "#ef4444"], t);
      const [r, g, b] = hexRgb(color);
      card.dataset.errorState = err === 0 ? "perfect" : "graded";
      card.classList.toggle("worst", err > 0 && t >= 0.999);
      card.style.setProperty("--err-color", color);
      card.style.setProperty("--err-bg", `rgba(${r}, ${g}, ${b}, ${(0.13 + 0.32 * t).toFixed(3)})`);
      card.style.setProperty("--err-border", `rgba(${r}, ${g}, ${b}, ${(0.42 + 0.45 * t).toFixed(3)})`);
      card.style.borderColor = `rgba(${r}, ${g}, ${b}, ${(0.42 + 0.45 * t).toFixed(3)})`;
      const bgAlpha = err === 0 ? 0.23 : 0.13 + 0.32 * t;
      card.style.background = `linear-gradient(150deg, rgba(${r}, ${g}, ${b}, ${bgAlpha.toFixed(3)}), rgba(2, 6, 14, 0.34))`;
      card.title = `${detail}\nFehler Δ ${err}${maxError ? ` (${Math.round(100 * t)}% des Maximums)` : ""}`;
    }
    const canvas = $("canvas", card);
    if (canvas && (drawMinis || !canvas.width || card._miniStale)) {
      drawMiniSample(canvas, sample);
      card._miniStale = false;
    }
  });
  renderBufferHeatmap(snapshot);
}


function heatmapDatasetKey(sample, index) {
  if (sample?.uid != null) return `u:${sample.uid}`;
  if (sample?.id != null) return `i:${sample.id}`;
  return `s:${sample?.slot ?? index}`;
}

function ensureHeatmapCells(wrap, size) {
  const heat = state.heatmap;
  if (heat.size === size && heat.cells.length === size) return;
  wrap.innerHTML = "";
  heat.size = size;
  heat.cells = [];
  heat.cellUid = Array(size).fill(null);
  heat.uidCell.clear();
  heat.items = Array(size).fill(null);
  heat.seen = new Set();
  heat.newUntil.clear();
  heat.initialized = false;
  for (let idx = 0; idx < size; idx += 1) {
    const cell = document.createElement("button");
    cell.type = "button";
    cell.className = "heat-cell empty";
    cell.dataset.index = String(idx);
    wrap.appendChild(cell);
    heat.cells.push(cell);
  }
}

function bufferHeatColor(error, maxError) {
  if (error == null) return { color: "#64748b", t: 0 };
  const t = maxError <= 0 ? 0 : clamp(error / maxError, 0, 1);
  return { color: rampColor(["#22c55e", "#fbbf24", "#ef4444"], t), t };
}

function renderBufferHeatmap(snapshot) {
  const wrap = $("#buffer-heatmap");
  if (!wrap) return;
  const dataset = snapshot?.dataset || [];
  const size = Math.max(1, Math.min(256, Number(snapshot?.dataset_size || state.config?.data?.dataset_size || 200)));
  ensureHeatmapCells(wrap, size);
  const heat = state.heatmap;
  if (!dataset.length) {
    heat.cells.forEach((cell) => {
      cell.className = "heat-cell empty";
      cell.style.background = "";
      cell.style.borderColor = "";
      cell.title = "freier Buffer-Slot";
      cell.dataset.slot = "";
    });
    const status = $("#heatmap-status");
    if (status) status.textContent = "leer";
    const info = $("#heatmap-info");
    if (info) info.textContent = "Training starten, um den Buffer zu füllen.";
    return;
  }
  const currentKeys = new Set(dataset.map((sample, index) => heatmapDatasetKey(sample, index)));
  const now = performance.now();
  for (let cell = 0; cell < heat.cellUid.length; cell += 1) {
    const key = heat.cellUid[cell];
    if (key && !currentKeys.has(key)) {
      heat.uidCell.delete(key);
      heat.cellUid[cell] = null;
      heat.items[cell] = null;
    }
  }
  const errors = dataset.map((sample) => {
    if (!sample?.pred_rounded || !Array.isArray(sample.betti)) return null;
    return sample.pred_rounded.reduce((sum, value, dim) => sum + Math.abs(value - sample.betti[dim]), 0);
  });
  const maxError = Math.max(0, ...errors.filter((value) => value != null));
  let fresh = 0;
  dataset.forEach((sample, index) => {
    const key = heatmapDatasetKey(sample, index);
    let cell = heat.uidCell.get(key);
    if (cell == null) {
      cell = heat.cellUid.indexOf(null);
      if (cell < 0) {
        cell = index % size;
        const oldKey = heat.cellUid[cell];
        if (oldKey) heat.uidCell.delete(oldKey);
      }
      heat.uidCell.set(key, cell);
      heat.cellUid[cell] = key;
      if (heat.initialized && !heat.seen.has(key)) {
        heat.newUntil.set(key, now + 1700);
        fresh += 1;
      }
      heat.seen.add(key);
    }
    heat.items[cell] = { ...sample, _heatIndex: index };
  });
  let maxVisibleError = 0;
  heat.cells.forEach((cell, index) => {
    const key = heat.cellUid[index];
    const sample = heat.items[index];
    if (!key || !sample) {
      cell.className = "heat-cell empty";
      cell.style.background = "";
      cell.style.borderColor = "";
      cell.title = "freier Buffer-Slot";
      cell.dataset.slot = "";
      cell.dataset.key = "";
      return;
    }
    const error = errors[sample._heatIndex];
    const { color, t } = bufferHeatColor(error, maxError);
    const [r, g, b] = hexRgb(color);
    const active = !!sample.active;
    const isNew = (heat.newUntil.get(key) || 0) > now;
    const alpha = error === 0 ? 0.72 : error == null ? 0.08 : 0.3 + 0.58 * t;
    const borderAlpha = error == null ? 0.16 : 0.35 + 0.55 * t;
    cell.className = `heat-cell${error === 0 ? " perfect" : ""}${error != null && error > 0 && t >= 0.999 ? " worst" : ""}${active ? " is-active" : ""}${isNew ? " is-new" : ""}`;
    cell.dataset.slot = String(sample.slot ?? sample._heatIndex);
    cell.dataset.key = key;
    cell.dataset.errorState = error == null ? "waiting" : error === 0 ? "perfect" : "graded";
    cell.style.background = `rgba(${r}, ${g}, ${b}, ${alpha.toFixed(3)})`;
    cell.style.borderColor = `rgba(${r}, ${g}, ${b}, ${borderAlpha.toFixed(3)})`;
    cell.title = `#${(sample.slot ?? sample._heatIndex) + 1} · ${compositionSummary(sample.composition) || "leer"} · Ziel [${(sample.betti || []).join(",")}] · Netz [${(sample.pred_rounded || []).join(",") || "–"}] · Δ ${error == null ? "–" : error}${active ? " · aktive Batch" : ""}${isNew ? " · neu" : ""}`;
    if (error != null) maxVisibleError = Math.max(maxVisibleError, error);
  });
  const activeCount = dataset.filter((sample) => sample.active).length;
  const currentNew = [...heat.newUntil.entries()].filter(([, until]) => until > now).length;
  const status = $("#heatmap-status");
  if (status) status.textContent = `${dataset.length}/${size} · ${activeCount} aktiv`;
  const info = $("#heatmap-info");
  if (info) {
    const newRatio = snapshot?.new_ratio ?? state.config?.data?.new_ratio ?? 0.2;
    const refresh = snapshot?.refresh_rate ?? state.config?.data?.refresh_rate ?? 0.01;
    info.textContent = `${Math.round(newRatio * 100)}% neu/Batch · ${Math.round(refresh * 100)}% Refresh · ${currentNew ? `${currentNew} neu markiert` : "keine neuen Zellen"}${maxVisibleError ? ` · max Δ ${maxVisibleError}` : ""}`;
  }
  heat.initialized = true;
}

function bindBatchLazyRendering() {
  const grid = $("#batch-grid");
  if (!grid) return;
  let timer = null;
  const schedule = () => {
    if (timer) return;
    timer = setTimeout(() => {
      timer = null;
      if (state.activeTab !== "train" || !state.snapshot) return;
      renderDataset(state.datasetCache, state.snapshot);
    }, 90);
  };
  batchObserver = new IntersectionObserver((entries) => {
    let changed = false;
    entries.forEach((entry) => {
      entry.target._lazyVisible = entry.isIntersecting;
      if (entry.isIntersecting) entry.target._miniStale = true;
      changed = true;
    });
    if (changed) schedule();
  }, { root: null, rootMargin: "120px 0px", threshold: 0 });
  $$(".batch-card", grid).forEach((card) => batchObserver.observe(card));
  grid.addEventListener("scroll", schedule, { passive: true });
  window.addEventListener("scroll", schedule, { passive: true });
  document.addEventListener("scroll", schedule, { passive: true, capture: true });
  window.addEventListener("wheel", schedule, { passive: true });
  window.addEventListener("resize", schedule);
  $("#buffer-heatmap")?.addEventListener("click", (event) => {
    const cell = event.target.closest(".heat-cell");
    if (!cell || cell.classList.contains("empty")) return;
    const slot = toInt(cell.dataset.slot, -1);
    if (slot >= 0) focusSlot(slot);
  });
}

function drawMiniSample(canvas, sample) {
  const width = Math.max(48, canvas.clientWidth || 102);
  const height = Math.max(48, canvas.clientHeight || 102);
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const bw = Math.round(width * dpr);
  const bh = Math.round(height * dpr);
  if (canvas.width !== bw || canvas.height !== bh) {
    canvas.width = bw;
    canvas.height = bh;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);
  const count = Math.floor((sample.points?.length || 0) / 3);
  if (!count) return;
  const cx = width / 2;
  const cy = height / 2;
  const base = Math.min(width, height);
  const yaw = 0.7;
  const pitch = -0.36;
  const cyaw = Math.cos(yaw);
  const syaw = Math.sin(yaw);
  const cp = Math.cos(pitch);
  const sp = Math.sin(pitch);
  const cam = 3.15;
  const projected = new Array(count);
  for (let i = 0; i < count; i++) {
    const x = sample.points[i * 3];
    const y = sample.points[i * 3 + 1];
    const z = sample.points[i * 3 + 2];
    const x1 = x * cyaw - z * syaw;
    const z1 = x * syaw + z * cyaw;
    const y1 = y * cp - z1 * sp;
    const z2 = y * sp + z1 * cp;
    const persp = 1.0 / Math.max(0.55, cam - z2 * 0.8);
    const scale = base * 0.68 * persp;
    const label = sample.labels?.[i] ?? 0;
    const kind = sample.composition?.[label]?.kind;
    projected[i] = {
      x: cx + x1 * scale,
      y: cy - y1 * scale,
      z: z2,
      persp,
      lab: label,
      color: typeColor(kind),
    };
  }
  projected.sort((a, b) => a.z - b.z);
  ctx.save();
  ctx.globalCompositeOperation = "lighter";
  for (const point of projected) {
    const sprite = pointSprite(point.color || PALETTE[point.lab % PALETTE.length]);
    const radius = Math.max(0.85, base * 0.026 * point.persp * 1.9);
    const alpha = clamp(0.34 + 0.66 * (1 - (point.z + 1.4) / 2.8), 0.2, 1);
    ctx.globalAlpha = alpha;
    ctx.drawImage(sprite, point.x - radius, point.y - radius, radius * 2, radius * 2);
  }
  ctx.restore();
}

function focusSlot(slot) {
  if (state.focusSlot === slot) {
    focusLive();
    return;
  }
  state.focusSlot = slot;
  const item = state.datasetCache.find((sample) => sample.slot === slot);
  if (item) {
    state.sampleId = String(item.id);
    renderSample(item, state.snapshot, { log: false, focus: true });
  }
  renderDataset(state.datasetCache, state.snapshot);
}

function focusLive() {
  state.focusSlot = null;
  if (state.snapshot?.sample) {
    state.sampleId = String(state.snapshot.sample.id);
    renderSample(state.snapshot.sample, state.snapshot, { log: true });
  }
  renderDataset(state.datasetCache, state.snapshot);
}

/* ------------------------------------------------------------------- chart */
function fitCanvas(canvas) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, canvas.clientWidth);
  const h = Math.max(1, canvas.clientHeight);
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function niceTick(v) {
  if (!Number.isFinite(v)) return "–";
  const a = Math.abs(v);
  if (a === 0) return "0";
  if (a >= 1000 || a < 0.001) return v.toExponential(1);
  if (a >= 100) return v.toFixed(0);
  if (a >= 1) return v.toFixed(1);
  return v.toFixed(3);
}

function drawChart() {
  const canvas = $("#loss-chart");
  const empty = $("#chart-empty");
  if (!canvas) return;
  const { ctx, w, h } = fitCanvas(canvas);
  ctx.clearRect(0, 0, w, h);

  const hist = state.history.slice(-3000);
  if (!hist.length) {
    empty.classList.remove("hidden");
    return;
  }
  empty.classList.add("hidden");

  const train = [];
  const val = [];
  const exact = [];
  let ema = null;
  for (const entry of hist) {
    const step = entry[0];
    const tr = Number(entry[1]);
    const va = entry[2] == null ? null : Number(entry[2]);
    if (state.chart.smooth) {
      ema = ema == null ? tr : ema + 0.12 * (tr - ema);
    }
    train.push([step, Math.max(state.chart.smooth ? ema : tr, 1e-9)]);
    if (va != null && Number.isFinite(va)) val.push([step, Math.max(va, 1e-9)]);
    const ex = entry[4] == null ? null : Number(entry[4]);
    if (ex != null && Number.isFinite(ex)) exact.push([step, clamp(ex, 0, 1)]);
  }

  const all = train.map((d) => d[1]).concat(val.map((d) => d[1]));
  let min = Math.min(...all);
  let max = Math.max(...all);
  if (!Number.isFinite(min) || !Number.isFinite(max)) return;
  if (min === max) {
    min *= 0.7;
    max *= 1.3;
  }
  const log = state.chart.log;
  if (log) {
    min = Math.max(min, 1e-9);
    max = Math.max(max, min * 10);
  }
  const y0 = log ? Math.log10(min) : min;
  const y1 = log ? Math.log10(max) : max;
  const yPad = (y1 - y0) * 0.12 || 0.1;
  const lo = y0 - yPad;
  const hi = y1 + yPad;
  const steps = train.map((d) => d[0]);
  const xMin = Math.min(...steps);
  const xMax = Math.max(...steps);
  const xSpan = Math.max(1, xMax - xMin);

  const showExact = state.chart.exact && exact.length > 0;
  const padL = 38;
  const padR = showExact ? 34 : 7;
  const padT = 8;
  const padB = 18;
  const plotW = Math.max(1, w - padL - padR);
  const plotH = Math.max(1, h - padT - padB);
  const px = (step) => padL + ((step - xMin) / xSpan) * plotW;
  const py = (v) => {
    const t = ((log ? Math.log10(v) : v) - lo) / Math.max(1e-9, hi - lo);
    return padT + (1 - t) * plotH;
  };
  const pyExact = (v) => padT + (1 - v) * plotH;
  state.chartGeom = { px, py, pyExact, xMin, xMax, padL, padR, plotW, w, h, padB };

  ctx.save();
  ctx.strokeStyle = "rgba(148,163,184,0.10)";
  ctx.lineWidth = 1;
  ctx.font = "9px ui-monospace, monospace";
  ctx.fillStyle = "rgba(148,163,184,0.62)";
  for (let i = 0; i <= 4; i++) {
    const t = i / 4;
    const y = padT + t * plotH;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(w - padR, y);
    ctx.stroke();
    const value = log ? 10 ** (hi - t * (hi - lo)) : hi - t * (hi - lo);
    ctx.fillText(niceTick(value), 2, y + 3);
    if (showExact) {
      ctx.textAlign = "right";
      ctx.fillStyle = "rgba(163,230,53,0.75)";
      ctx.fillText(`${Math.round((1 - t) * 100)}%`, w - 4, y + 3);
      ctx.textAlign = "left";
      ctx.fillStyle = "rgba(148,163,184,0.62)";
    }
  }
  for (let i = 0; i <= 2; i++) {
    const t = i / 2;
    const x = padL + t * plotW;
    ctx.strokeStyle = "rgba(148,163,184,0.045)";
    ctx.beginPath();
    ctx.moveTo(x, padT);
    ctx.lineTo(x, h - padB);
    ctx.stroke();
    ctx.fillStyle = "rgba(148,163,184,0.5)";
    const label = Math.round(xMin + t * xSpan);
    const align = i === 0 ? "left" : i === 2 ? "right" : "center";
    ctx.textAlign = align;
    ctx.fillText(String(label), x, h - 4);
  }
  ctx.textAlign = "left";
  ctx.restore();

  const trim = train.length > 2400 ? Math.ceil(train.length / 2400) : 1;
  const trainPts = train.filter((_, i) => i % trim === 0 || i === train.length - 1);

  ctx.save();
  ctx.beginPath();
  ctx.rect(padL, padT, plotW, plotH);
  ctx.clip();

  const grad = ctx.createLinearGradient(0, padT, 0, padT + plotH);
  grad.addColorStop(0, "rgba(34,211,238,0.20)");
  grad.addColorStop(1, "rgba(34,211,238,0.00)");
  ctx.beginPath();
  trainPts.forEach(([step, v], i) => {
    const x = px(step);
    const y = py(v);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.lineTo(px(trainPts[trainPts.length - 1][0]), h - padB);
  ctx.lineTo(px(trainPts[0][0]), h - padB);
  ctx.closePath();
  ctx.fillStyle = grad;
  ctx.fill();

  ctx.beginPath();
  trainPts.forEach(([step, v], i) => {
    const x = px(step);
    const y = py(v);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = "rgba(34,211,238,0.26)";
  ctx.lineWidth = 5;
  ctx.lineJoin = "round";
  ctx.stroke();
  ctx.strokeStyle = "#22d3ee";
  ctx.lineWidth = 1.5;
  ctx.shadowColor = "rgba(34,211,238,0.75)";
  ctx.shadowBlur = 7;
  ctx.stroke();
  ctx.shadowBlur = 0;

  if (val.length) {
    ctx.beginPath();
    val.forEach(([step, v], i) => {
      const x = px(step);
      const y = py(v);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = "rgba(244,114,182,0.92)";
    ctx.lineWidth = 1.4;
    ctx.setLineDash([3, 3]);
    ctx.stroke();
    ctx.setLineDash([]);
    val.forEach(([step, v]) => {
      ctx.beginPath();
      ctx.arc(px(step), py(v), 1.8, 0, Math.PI * 2);
      ctx.fillStyle = "#f472b6";
      ctx.fill();
    });
  }

  if (showExact) {
    const trimExact = exact.length > 2400 ? Math.ceil(exact.length / 2400) : 1;
    const exactPts = exact.filter((_, i) => i % trimExact === 0 || i === exact.length - 1);
    ctx.beginPath();
    exactPts.forEach(([step, v], i) => {
      const x = px(step);
      const y = pyExact(v);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = "rgba(163,230,53,0.28)";
    ctx.lineWidth = 4;
    ctx.lineJoin = "round";
    ctx.stroke();
    ctx.strokeStyle = "#a3e635";
    ctx.lineWidth = 1.4;
    ctx.stroke();
  }

  const last = trainPts[trainPts.length - 1];
  if (last) {
    ctx.beginPath();
    ctx.arc(px(last[0]), py(last[1]), 3.2, 0, Math.PI * 2);
    ctx.fillStyle = "#22d3ee";
    ctx.shadowColor = "rgba(34,211,238,0.9)";
    ctx.shadowBlur = 12;
    ctx.fill();
    ctx.shadowBlur = 0;
  }
  if (state.chartHover != null) {
    const entry = hist.find((item) => item[0] === state.chartHover);
    if (entry) {
      const hx = px(entry[0]);
      ctx.strokeStyle = "rgba(226,232,240,0.35)";
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(hx, padT); ctx.lineTo(hx, h - padB); ctx.stroke();
      ctx.setLineDash([]);
      ctx.beginPath(); ctx.arc(hx, py(Math.max(entry[1], 1e-9)), 3.4, 0, Math.PI * 2);
      ctx.fillStyle = "#67e8f9"; ctx.shadowColor = "rgba(34,211,238,0.9)"; ctx.shadowBlur = 10; ctx.fill(); ctx.shadowBlur = 0;
      if (entry[2] != null) {
        ctx.beginPath(); ctx.arc(hx, py(Math.max(entry[2], 1e-9)), 3.0, 0, Math.PI * 2);
        ctx.fillStyle = "#f472b6"; ctx.shadowColor = "rgba(244,114,182,0.8)"; ctx.shadowBlur = 8; ctx.fill(); ctx.shadowBlur = 0;
      }
      if (showExact && entry[4] != null && Number.isFinite(Number(entry[4]))) {
        ctx.beginPath(); ctx.arc(hx, pyExact(clamp(Number(entry[4]), 0, 1)), 3.0, 0, Math.PI * 2);
        ctx.fillStyle = "#a3e635"; ctx.shadowColor = "rgba(163,230,53,0.8)"; ctx.shadowBlur = 8; ctx.fill(); ctx.shadowBlur = 0;
      }
    }
  }
  ctx.restore();
}

/* ------------------------------------------------------------------- viewer */
let viewer = null;
let viewerFallback = false;
const FALLBACK_SPRITES = new Map();

function pointSprite(hex) {
  if (FALLBACK_SPRITES.has(hex)) return FALLBACK_SPRITES.get(hex);
  const size = 64;
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext("2d");
  const r = parseInt(hex.slice(1, 3), 16);
  const g = parseInt(hex.slice(3, 5), 16);
  const b = parseInt(hex.slice(5, 7), 16);
  const grad = ctx.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
  grad.addColorStop(0, `rgba(${r},${g},${b},1)`);
  grad.addColorStop(0.24, `rgba(${r},${g},${b},0.72)`);
  grad.addColorStop(0.6, `rgba(${r},${g},${b},0.16)`);
  grad.addColorStop(1, `rgba(${r},${g},${b},0)`);
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);
  FALLBACK_SPRITES.set(hex, canvas);
  return canvas;
}

function initFallbackViewer(container) {
  viewerFallback = true;
  container.innerHTML = "";
  const canvas = document.createElement("canvas");
  canvas.className = "fallback-canvas";
  container.appendChild(canvas);
  const ctx = canvas.getContext("2d");
  const v = {
    mode: "2d",
    canvas, ctx,
    sample: null,
    yaw: 0.65,
    pitch: -0.34,
    zoom: 1,
    autoRotate: true,
    showGrid: true,
    pointScale: 1.25,
    sizeScale: 1,
    flash: 0,
    lastTime: performance.now(),
    lastRender: 0,
    width: 1, height: 1, dpr: 1,
  };

  const resize = () => {
    const w = Math.max(1, container.clientWidth);
    const h = Math.max(1, container.clientHeight);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    canvas.style.width = `${w}px`;
    canvas.style.height = `${h}px`;
    v.width = w; v.height = h; v.dpr = dpr;
  };
  resize();
  if (window.ResizeObserver) new ResizeObserver(resize).observe(container);
  window.addEventListener("resize", resize);

  let dragging = false;
  let lastX = 0;
  let lastY = 0;
  canvas.addEventListener("pointerdown", (ev) => {
    dragging = true;
    lastX = ev.clientX;
    lastY = ev.clientY;
    try { canvas.setPointerCapture(ev.pointerId); } catch (_) { /* ignore */ }
  });
  canvas.addEventListener("pointermove", (ev) => {
    if (!dragging) return;
    v.yaw += (ev.clientX - lastX) * 0.008;
    v.pitch = clamp(v.pitch + (ev.clientY - lastY) * 0.008, -1.32, 1.32);
    lastX = ev.clientX;
    lastY = ev.clientY;
  });
  const stopDrag = () => { dragging = false; };
  canvas.addEventListener("pointerup", stopDrag);
  canvas.addEventListener("pointercancel", stopDrag);
  canvas.addEventListener("pointerleave", stopDrag);
  canvas.addEventListener("wheel", (ev) => {
    ev.preventDefault();
    v.zoom = clamp(v.zoom * Math.exp(-ev.deltaY * 0.0012), 0.55, 2.8);
  }, { passive: false });

  v.render = (dt = 0) => {
    const w = v.width;
    const h = v.height;
    ctx.setTransform(v.dpr, 0, 0, v.dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const cx = w / 2;
    const cy = h / 2;
    const base = Math.min(w, h);
    const cyaw = Math.cos(v.yaw);
    const syaw = Math.sin(v.yaw);
    const cp = Math.cos(v.pitch);
    const sp = Math.sin(v.pitch);
    const cam = 3.15;

    const transform = (x, y, z, withDepth = false) => {
      const x1 = x * cyaw - z * syaw;
      const z1 = x * syaw + z * cyaw;
      const y1 = y * cp - z1 * sp;
      const z2 = y * sp + z1 * cp;
      const persp = 1.0 / Math.max(0.55, cam - z2 * 0.8);
      const s = base * 0.62 * v.zoom * persp;
      return withDepth ? [cx + x1 * s, cy - y1 * s, z2, persp] : [cx + x1 * s, cy - y1 * s];
    };

    if (v.showGrid) {
      ctx.save();
      ctx.strokeStyle = "rgba(34,211,238,0.075)";
      ctx.lineWidth = 1;
      const y = -1.18;
      for (let i = -4; i <= 4; i++) {
        const t = i * 0.3;
        let a = transform(t, y, -1.2);
        let b = transform(t, y, 1.2);
        ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
        a = transform(-1.2, y, t);
        b = transform(1.2, y, t);
        ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
      }
      ctx.strokeStyle = "rgba(34,211,238,0.12)";
      ctx.beginPath();
      for (let i = 0; i <= 96; i++) {
        const a = (i / 96) * Math.PI * 2;
        const p = transform(Math.cos(a) * 1.72, -1.18, Math.sin(a) * 1.72);
        if (i === 0) ctx.moveTo(p[0], p[1]); else ctx.lineTo(p[0], p[1]);
      }
      ctx.stroke();
      ctx.restore();
    }

    const sample = v.sample;
    if (!sample || !sample.points?.length) return;
    const n = Math.floor(sample.points.length / 3);
    const pts = sample.points;
    const labels = sample.labels || [];
    const projected = new Array(n);
    for (let i = 0; i < n; i++) {
      const p = transform(pts[i * 3], pts[i * 3 + 1], pts[i * 3 + 2], true);
      projected[i] = {
        x: p[0], y: p[1], z: p[2], persp: p[3], lab: labels[i] || 0,
        color: v.pointColors?.[i] || PALETTE[(labels[i] || 0) % PALETTE.length],
      };
    }
    projected.sort((a, b) => a.z - b.z);

    ctx.save();
    ctx.globalCompositeOperation = "lighter";
    const scale = v.pointScale * v.sizeScale;
    for (const p of projected) {
      const sprite = pointSprite(p.color || PALETTE[p.lab % PALETTE.length]);
      const radius = Math.max(1.1, base * 0.012 * scale * p.persp * (1 + v.flash * 0.4) * 2.0);
      const alpha = clamp(0.34 + 0.66 * (1 - (p.z + 1.4) / 2.8), 0.18, 1);
      ctx.globalAlpha = alpha;
      ctx.drawImage(sprite, p.x - radius, p.y - radius, radius * 2, radius * 2);
    }
    ctx.restore();
  };

  viewer = v;
  if (state.snapshot?.sample) viewerSetSample(state.snapshot.sample);
}

function initViewer() {
  const container = $("#viewport");
  if (!container) return;
  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
  } catch (err) {
    initFallbackViewer(container);
    return;
  }
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setClearColor(0x000000, 0);
  container.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(44, 1, 0.01, 100);
  camera.position.set(2.5, 1.8, 2.9);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.075;
  controls.enablePan = true;
  controls.screenSpacePanning = false;
  controls.minDistance = 1.5;
  controls.maxDistance = 8.0;
  controls.autoRotate = true;
  controls.autoRotateSpeed = 0.55;
  controls.rotateSpeed = 0.62;
  controls.target.set(0, 0, 0);
  renderer.domElement.addEventListener("pointerdown", () => {
    controls.autoRotate = false;
    const rotate = $("#view-rotate");
    if (rotate) rotate.checked = false;
  });

  const grid = new THREE.GridHelper(8, 32, 0x155e75, 0x0f172a);
  grid.position.y = -1.62;
  grid.material.transparent = true;
  grid.material.opacity = 0.22;
  grid.material.depthWrite = false;
  scene.add(grid);

  const material = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    uniforms: {
      uSize: { value: 1.25 },
      uPixelRatio: { value: Math.min(window.devicePixelRatio || 1, 2) },
      uFlash: { value: 0.0 },
    },
    vertexShader: `
      uniform float uSize;
      uniform float uPixelRatio;
      uniform float uFlash;
      attribute vec3 color;
      varying vec3 vColor;
      void main() {
        vColor = color;
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        gl_PointSize = uSize * uPixelRatio * (40.0 / max(0.55, -mv.z)) * (1.0 + 0.38 * uFlash);
        gl_PointSize = clamp(gl_PointSize, 1.0, 22.0);
        gl_Position = projectionMatrix * mv;
      }
    `,
    fragmentShader: `
      uniform float uFlash;
      varying vec3 vColor;
      void main() {
        vec2 p = gl_PointCoord - vec2(0.5);
        float d = length(p);
        float core = smoothstep(0.5, 0.10, d);
        float halo = smoothstep(0.5, 0.0, d);
        float alpha = core * 0.78 + halo * (0.08 + 0.16 * uFlash);
        if (alpha < 0.012) discard;
        vec3 col = vColor * (0.92 + 0.20 * uFlash);
        gl_FragColor = vec4(col, alpha);
        #include <colorspace_fragment>
      }
    `,
  });

  const geometry = new THREE.BufferGeometry();
  const points = new THREE.Points(geometry, material);
  points.frustumCulled = false;
  scene.add(points);

  viewer = {
    mode: "3d",
    renderer, scene, camera, controls, grid, points, material,
    geometry, flash: 0, pointScale: 1.25, sizeScale: 1, lastTime: performance.now(),
  };

  const resize = () => {
    const w = Math.max(1, container.clientWidth);
    const h = Math.max(1, container.clientHeight);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
    material.uniforms.uPixelRatio.value = Math.min(window.devicePixelRatio || 1, 2);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  };
  resize();
  if (window.ResizeObserver) new ResizeObserver(resize).observe(container);
  window.addEventListener("resize", resize);

  if (state.snapshot?.sample) viewerSetSample(state.snapshot.sample);
}

function setViewerAutoRotate(on) {
  if (!viewer) return;
  if (viewer.mode === "3d") viewer.controls.autoRotate = on;
  else viewer.autoRotate = on;
}

function setViewerGrid(on) {
  if (!viewer) return;
  if (viewer.mode === "3d") viewer.grid.visible = on;
  else viewer.showGrid = on;
}

function setViewerPointScale(value) {
  if (!viewer) return;
  viewer.pointScale = value;
  if (viewer.mode === "3d") viewer.material.uniforms.uSize.value = value * (viewer.sizeScale || 1);
}

function viewerSetSample(sample) {
  if (!viewer || !sample || !sample.points?.length) return;
  const count = Math.floor(sample.points.length / 3);
  const sizeScale = count > 1800 ? 0.72 : count > 900 ? 0.86 : 1;
  viewer.flash = 1.0;
  if (viewer.mode === "2d") {
    viewer.sample = sample;
    viewer.pointColors = (sample.labels || []).map((label) =>
      typeColor(sample.composition?.[label]?.kind)
    );
    viewer.sizeScale = sizeScale;
    return;
  }
  const positions = new Float32Array(sample.points);
  const colors = new Float32Array(count * 3);
  const color = new THREE.Color();
  for (let i = 0; i < count; i++) {
    const label = sample.labels?.[i] ?? 0;
    color.set(typeColor(sample.composition?.[label]?.kind));
    colors[i * 3 + 0] = color.r;
    colors[i * 3 + 1] = color.g;
    colors[i * 3 + 2] = color.b;
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  geometry.computeBoundingSphere();
  viewer.points.geometry.dispose();
  viewer.points.geometry = geometry;
  viewer.geometry = geometry;
  viewer.sizeScale = sizeScale;
  viewer.material.uniforms.uSize.value = viewer.pointScale * sizeScale;
}

/* ------------------------------------------------------------------- theory */
function buildTheory() {
  const wrap = $("#theory-body");
  if (!wrap || !state.shapes) return;
  const specs = state.shapes.specs || {};
  const order = state.shapes.order || [];
  wrap.innerHTML = `
    <div class="hint-box" style="margin-bottom:9px">
      Ground Truth kommt aus der parametrischen Form, nicht aus der endlichen Punktmenge.
      ${esc(state.shapes.betti_hint || "")}
    </div>
    ${order.map((key) => {
      const spec = specs[key];
      if (!spec) return "";
      return `<div class="theory-item"><strong>${esc(spec.label)}</strong><br><code>${esc(spec.formula)}</code></div>`;
    }).join("")}
  `;
}

/* --------------------------------------------------------------- websocket */
function connectWS() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  let ws;
  try {
    ws = new WebSocket(`${proto}://${location.host}/ws`);
  } catch (err) {
    setTimeout(connectWS, 1500);
    return;
  }
  state.ws = ws;

  ws.addEventListener("open", () => {
    state.connected = true;
    state.wsRetry = 0;
    $("#backend-badge").classList.remove("offline");
  });

  ws.addEventListener("message", (ev) => {
    let msg;
    try { msg = JSON.parse(ev.data); } catch (_) { return; }
    if (msg.type === "snapshot") {
      applySnapshot(msg);
      return;
    }
    if (msg.type === "init") {
      if (msg.config) state.config = msg.config;
      if (msg.shapes) state.shapes = msg.shapes;
      state.backend = msg.backend || state.backend;
      state.torchAvailable = !!msg.torch_available;
      state.history = Array.isArray(msg.history) ? msg.history : [];
      state.lastStep = state.history.length ? Number(state.history[state.history.length - 1][0]) : -1;
      state.sampleId = -1;
      state.logs = [];
      hydrateForm();
      buildPresets();
      buildStartPresets();
      setBackend(state.backend);
      buildTheory();
      applySnapshot(msg.snapshot, { initial: true });
      renderSampleLog();
      return;
    }
    if (msg.type === "pong") return;
  });

  ws.addEventListener("close", () => {
    state.connected = false;
    $("#backend-badge").classList.add("offline");
    const delay = Math.min(6000, 900 + state.wsRetry * 650);
    state.wsRetry += 1;
    setTimeout(connectWS, delay);
  });

  ws.addEventListener("error", () => {
    try { ws.close(); } catch (_) { /* ignore */ }
  });
}

function setBackend(name) {
  if (!name) return;
  $("#backend-badge").textContent = name;
  $("#backend-badge").title = name.includes("PyTorch")
    ? "PyTorch CPU ist aktiv."
    : "PyTorch nicht verfügbar – portables NumPy-Autograd-Backend aktiv.";
  if (!name.includes("PyTorch")) {
    $("#backend-badge").style.color = "var(--amber)";
    $("#backend-badge").style.borderColor = "rgba(251,191,36,.25)";
  }
}

/* -------------------------------------------------------------------- loop */
function loop(now) {
  requestAnimationFrame(loop);
  if (viewer) {
    const dt = Math.min(0.05, (now - viewer.lastTime) / 1000);
    viewer.lastTime = now;
    viewer.flash = Math.max(0, viewer.flash - dt * 3.2);
    if (viewer.mode === "3d") {
      viewer.material.uniforms.uFlash.value = viewer.flash;
      viewer.controls.update();
      viewer.renderer.render(viewer.scene, viewer.camera);
    } else {
      if (viewer.autoRotate) viewer.yaw += dt * 0.33;
      if (now - viewer.lastRender > 30) {
        viewer.lastRender = now;
        viewer.render(dt);
      }
    }
  }
  if (state.chartDirty) {
    state.chartDirty = false;
    drawChart();
  }
  if (state.activeTab === "train" && now - (state.lastBatchViewportCheck || 0) > 140) {
    state.lastBatchViewportCheck = now;
    const grid = $("#batch-grid");
    if (grid) {
      const key = `${Math.round(window.scrollY)}:${Math.round(grid.scrollTop)}:${window.innerHeight}`;
      if (key !== state.batchViewportKey) {
        state.batchViewportKey = key;
        renderDataset(state.datasetCache, state.snapshot);
      }
    }
  }
  if (state.activeTab === "analysis") {
    const tab = state.analysis.subtab;
    if (tab === "flight" && state.mechanism?.journey?.length) {
      const frames = state.mechanism.journey;
      const dt = Math.min(0.08, (now - (state.flight.last || now)) / 1000);
      state.flight.last = now;
      if (state.flight.playing) {
        state.flight.t = clamp(state.flight.t + (dt * state.flight.speed) / Math.max(1, frames.length - 1), 0, 1);
        if (state.flight.t >= 1) state.flight.playing = false;
      }
      const spin = $("#flight-spin")?.checked;
      if (spin) state.flight.orbit.yaw += dt * 0.18;
      if (state.flight.playing || spin || state.flight.dirty) {
        drawFlight();
        state.flight.dirty = false;
      }
    }
    if (tab === "circuit" && state.circuit.playing) {
      const dt = Math.min(0.08, (now - (state.circuit.last || now)) / 1000);
      state.circuit.last = now;
      state.circuit.reveal = Math.min((state.mechanism?.circuits?.dimensions?.[String(state.circuit.dim)]?.layers || []).length, state.circuit.reveal + dt * 2.4);
      drawCircuit();
      if (state.circuit.reveal >= ((state.mechanism?.circuits?.dimensions?.[String(state.circuit.dim)]?.layers || []).length)) state.circuit.playing = false;
    }
    if (tab === "probe" && state.analysis.data && state.analysis.axes === "3d") {
      const spin = $("#analysis-spin")?.checked;
      if (spin) state.analysis.orbit.yaw += 0.006;
      if (spin || state.analysis.pca3dDirty) {
        drawAnalysisPCA3D(state.analysis.data);
        state.analysis.pca3dDirty = false;
      }
    }
    if (tab === "mechanics" && state.analysis.method === "saliency" && state.analysis.data) {
      const spin = $("#saliency-spin")?.checked;
      if (spin) state.analysis.saliencyOrbit.yaw += 0.006;
      if (spin || state.analysis.saliencyDirty) {
        renderAnalysisSaliency(state.analysis.data);
        state.analysis.saliencyDirty = false;
      }
    }
  }
}

/* -------------------------------------------------------------------- init */
async function init() {
  buildBettiCompare();
  bindControls();
  initViewer();
  requestAnimationFrame(loop);
  try {
    const data = await api("/api/state");
    state.config = data.config;
    state.shapes = data.shapes;
    state.backend = data.backend;
    state.torchAvailable = !!data.torch_available;
    hydrateForm();
    buildPresets();
    buildStartPresets();
    setBackend(state.backend);
    buildTheory();
    state.history = Array.isArray(data.history) ? data.history : [];
    state.lastStep = state.history.length ? Number(state.history[state.history.length - 1][0]) : -1;
    renderMiniLoss();
    applySnapshot(data.snapshot, { initial: true });
    renderSampleLog();
    refreshTorusMix();
  } catch (err) {
    toast(`Server nicht erreichbar: ${err.message}`, true, 6000);
  }
  connectWS();
}

init();
