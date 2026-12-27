// Photo inspection tab.
import { api } from "./api.js";
import { $, el, setupDropzone, showError, modelHead, reportView, cropGallery } from "./ui.js";

const COLOURS = { helmet: "#22c55e", violation: "#ef4444", uncertain: "#f59e0b" };
const LABELS = { helmet: "Helmet", violation: "No helmet", uncertain: "Check" };

let current = null;   // { file, data, photo }
let requestNumber = 0;

function draw(canvas, photo, detections) {
  canvas.width = photo.naturalWidth;
  canvas.height = photo.naturalHeight;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(photo, 0, 0);
  const line = Math.max(2, canvas.width / 450);
  const font = Math.max(12, canvas.width / 75);
  ctx.font = `600 ${font}px Segoe UI, sans-serif`;
  ctx.textBaseline = "middle";
  // Draw problems last so they sit on top in crowded scenes.
  const order = { helmet: 0, uncertain: 1, violation: 2 };
  for (const det of [...detections].sort((a, b) => order[a.status] - order[b.status])) {
    const [x1, y1, x2, y2] = det.box;
    ctx.lineWidth = line;
    ctx.strokeStyle = COLOURS[det.status];
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    if (det.status === "helmet") continue;   // labelling every helmet hides the photo
    const text = `${LABELS[det.status]} ${Math.round(det.score * 100)}%`;
    const top = Math.max(0, y1 - font * 1.4);
    ctx.fillStyle = COLOURS[det.status];
    ctx.fillRect(x1 - line / 2, top, ctx.measureText(text).width + 8, font * 1.4);
    ctx.fillStyle = "#fff";
    ctx.fillText(text, x1 + 3, top + font * 0.72);
  }
}

function crops(photo, detections) {
  const order = { violation: 0, uncertain: 1 };
  return detections
    .filter((d) => d.status !== "helmet")
    .sort((a, b) => order[a.status] - order[b.status] || b.score - a.score)
    .slice(0, 24)
    .map((det, i) => {
      const [x1, y1, x2, y2] = det.box;
      const side = Math.max(x2 - x1, y2 - y1) * 2;
      const canvas = el("canvas", { width: 160, height: 160 });
      canvas.getContext("2d").drawImage(photo,
        (x1 + x2 - side) / 2, (y1 + y2 - side) / 2, side, side, 0, 0, 160, 160);
      return { src: canvas.toDataURL("image/jpeg", 0.85), kind: det.status,
        caption: `${i + 1}. ${LABELS[det.status]} ${Math.round(det.score * 100)}%` };
    });
}

function resultColumn(result, photo) {
  const canvas = el("canvas", { class: "frame", role: "img", "aria-label": `${result.model} detections` });
  draw(canvas, photo, result.detections);
  const column = el("div", {},
    el("div", { class: "card" },
      modelHead(result.model, `confidence ≥ ${result.threshold.toFixed(2)} · ${Math.round(result.inference_ms)} ms`),
      canvas),
    reportView(result.report));
  const gallery = cropGallery("People to follow up", crops(photo, result.detections));
  if (gallery) column.append(gallery);
  return column;
}

function render() {
  const { data, photo } = current;
  const two = data.results.length > 1;
  $("#image-results").replaceChildren(
    el("div", { class: two ? "columns two" : "columns" },
      ...data.results.map((r) => resultColumn(r, photo))));
}

async function analyze(file) {
  const number = ++requestNumber;
  const compare = $("#image-compare").checked;
  showError($("#image-error"), "");
  $("#image-busy").hidden = false;
  $("#image-results").replaceChildren();
  $("#print").hidden = $("#threshold-control").hidden = true;
  try {
    const data = await api.analyzeImage(file, compare);
    const photo = new Image();
    photo.src = data.image;
    await photo.decode();
    if (number !== requestNumber) return;    // a newer upload replaced this one
    current = { file, data, photo };
    $("#threshold").value = data.results[0].threshold;
    $("#threshold-value").textContent = data.results[0].threshold.toFixed(2);
    $("#print").hidden = $("#threshold-control").hidden = false;
    render();
  } catch (error) {
    if (number === requestNumber) showError($("#image-error"), error.message);
  } finally {
    if (number === requestNumber) $("#image-busy").hidden = true;
  }
}

async function changeThreshold() {
  const result = current?.data.results[0];
  if (!result) return;
  const threshold = Number($("#threshold").value);
  try {
    const update = await api.rebuildReport(result.model_key, threshold, result.raw);
    if (result !== current.data.results[0] || threshold !== Number($("#threshold").value)) return;
    Object.assign(result, update, { threshold });
    render();
  } catch (error) {
    showError($("#image-error"), error.message);
  }
}

export function initImageTab() {
  setupDropzone($("#image-drop"), $("#image-input"), analyze);
  $("#image-compare").addEventListener("change", () => { if (current) analyze(current.file); });
  $("#threshold").addEventListener("input", () => {
    $("#threshold-value").textContent = Number($("#threshold").value).toFixed(2);
  });
  $("#threshold").addEventListener("change", changeThreshold);
  $("#print").addEventListener("click", () => window.print());
}
