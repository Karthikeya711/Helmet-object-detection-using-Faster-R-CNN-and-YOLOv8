// Video tab: live YOLOv8n detection.
import { api } from "./api.js";
import { $, el, setupDropzone, showError, stat, reportView, cropGallery, timelineView } from "./ui.js";

let videoId = null;
let generation = 0;   // bumps on every new run so old loops stop quietly

const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function busy(text) {
  $("#video-busy").hidden = !text;
  $("#video-busy-text").textContent = text || "";
}

function buttons({ stop = false, replay = false }) {
  $("#video-stop").hidden = !stop;
  $("#video-replay").hidden = !replay;
}

const snapshots = (events) =>
  events.map((e) => ({ src: e.image, caption: `at ${e.time} s` }));

function summaryBlocks(model) {
  return [reportView(model.report), timelineView(model.timeline),
    cropGallery("Violations captured", snapshots(model.events))].filter(Boolean);
}

// ---------------------------------------------------------------- live

async function runLive(run) {
  const results = $("#video-results");
  const detail = el("span", {}, "");
  const stream = el("img", { class: "frame", alt: "Live detection stream" });
  const counters = el("div", { class: "stats" });
  const after = el("div", {});
  results.replaceChildren(
    el("div", { class: "card" },
      el("div", { class: "model-head" }, el("b", {}, "YOLOv8n · live"), detail), stream),
    counters, after);

  await api.startLive(videoId);
  if (run !== generation) return;
  stream.src = api.streamUrl(videoId);
  buttons({ stop: true });

  while (run === generation) {
    const status = await api.liveStatus(videoId);
    if (run !== generation) return;
    if (status.state === "error") throw new Error(status.error);
    const s = status.stats;
    busy(status.state === "starting" ? "Starting the model…" : "");
    detail.textContent = `${s.fps} FPS capacity · ${s.inference_ms} ms per frame · ${s.skipped} frames skipped · ${s.time.toFixed(1)} s`;
    counters.replaceChildren(
      stat(s.helmets, "Helmets now", "helmet"),
      stat(s.violations, "Bare heads now", "violation"),
      stat(s.uncertain, "To check now", "uncertain"),
      stat(status.report.violations, "Violations so far (est.)", "violation"));
    if (status.state === "done") {
      after.replaceChildren(...summaryBlocks(status));
      buttons({ replay: true });
      return;
    }
    await wait(300);
  }
}

// ---------------------------------------------------------------- control

async function start() {
  if (!videoId) return;
  const run = ++generation;
  showError($("#video-error"), "");
  $("#video-results").replaceChildren();
  buttons({});
  busy("Starting…");
  try {
    await runLive(run);
  } catch (error) {
    if (run !== generation) return;
    busy("");
    buttons({ replay: true });
    showError($("#video-error"), error.message);
  }
}

async function upload(file) {
  const run = ++generation;
  videoId = null;
  showError($("#video-error"), "");
  $("#video-results").replaceChildren();
  buttons({});
  busy("Uploading…");
  try {
    const info = await api.uploadVideo(file);
    if (run !== generation) return;
    videoId = info.id;
    start();
  } catch (error) {
    if (run !== generation) return;
    busy("");
    showError($("#video-error"), error.message);
  }
}

async function stop() {
  generation++;
  busy("");
  buttons({ replay: true });
  try {
    await api.stopVideo(videoId);
    const status = await api.liveStatus(videoId);
    $("#video-results").append(el("p", { class: "note" }, "Stopped early. The report covers only the part analysed."),
      ...summaryBlocks(status));
  } catch (error) {
    showError($("#video-error"), error.message);
  }
}

export function initVideoTab() {
  setupDropzone($("#video-drop"), $("#video-input"), upload);
  $("#video-replay").addEventListener("click", start);
  $("#video-stop").addEventListener("click", stop);
}
