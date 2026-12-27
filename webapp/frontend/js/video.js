// Video tab: live YOLOv8n stream, or a side-by-side replay of both models.
import { api } from "./api.js";
import { $, el, setupDropzone, showError, modelHead, stat, reportView, cropGallery, timelineView } from "./ui.js";

let videoId = null;
let generation = 0;   // bumps on every new run so old loops stop quietly

const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function busy(text, progress) {
  $("#video-busy").hidden = !text;
  $("#video-busy-text").textContent = text || "";
  $("#video-progress").hidden = progress === undefined;
  if (progress !== undefined) $("#video-progress").value = progress;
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

// ---------------------------------------------------------------- comparison

function frameIndex(times, t) {
  let low = 0, high = times.length - 1;
  while (low < high) {
    const mid = (low + high + 1) >> 1;
    if (times[mid] <= t) low = mid; else high = mid - 1;
  }
  return low;
}

function showComparison(run, data) {
  const panes = data.models.map((model) => {
    const image = el("img", { class: "frame", alt: `${model.model} playback` });
    const seconds = model.stats.time || 1;
    const column = el("div", {},
      el("div", { class: "card" },
        modelHead(model.model,
          `confidence ≥ ${model.threshold} · ${model.stats.fps} FPS capacity · ${(model.stats.processed / seconds).toFixed(1)} FPS shown`),
        image),
      el("div", { class: "stats" },
        stat(model.stats.processed, "Frames analysed"),
        stat(model.stats.skipped, "Frames skipped"),
        stat(model.report.violations, "Violations (est.)", "violation")),
      el("p", {}, ""),
      ...summaryBlocks(model));
    return { model, image, column, shown: -1 };
  });

  const play = el("button", { type: "button" }, "Pause");
  const seek = el("input", { type: "range", min: 0, max: data.duration, step: 0.05, value: 0, "aria-label": "Position" });
  const clock = el("output", {}, "");
  let time = 0, playing = true, last = null;

  const paint = () => {
    for (const pane of panes) {
      const times = pane.model.frame_times;
      if (!times.length) continue;
      const index = frameIndex(times, time);
      // Wait for the previous frame to load so a slow browser does not queue requests.
      if (index !== pane.shown && (pane.shown < 0 || pane.image.complete)) {
        pane.image.src = api.frameUrl(videoId, pane.model.model_key, index);
        pane.shown = index;
      }
    }
    seek.value = time;
    clock.textContent = `${time.toFixed(1)} / ${data.duration.toFixed(1)} s`;
  };
  const tick = (now) => {
    if (run !== generation || !play.isConnected) return;
    if (playing && last !== null) time += (now - last) / 1000;
    last = now;
    if (time >= data.duration) { time = data.duration; playing = false; play.textContent = "Replay"; }
    paint();
    requestAnimationFrame(tick);
  };
  play.addEventListener("click", () => {
    if (time >= data.duration) time = 0;
    playing = !playing;
    play.textContent = playing ? "Pause" : "Play";
  });
  seek.addEventListener("input", () => {
    time = Number(seek.value);
    playing = false;
    play.textContent = "Play";
  });

  const note = "Each model was run alone, then both are replayed on one clock at the rate each achieved. "
    + "A picture that jumps means frames were skipped. Smoother is not the same as more accurate: "
    + "compare which bare heads each one catches."
    + (data.truncated ? ` Only the first ${Math.round(data.duration)} seconds were compared.` : "");
  $("#video-results").replaceChildren(
    el("p", { class: "note" }, note),
    el("div", { class: "player" }, play, seek, clock),
    el("div", { class: "columns two" }, ...panes.map((p) => p.column)));
  requestAnimationFrame(tick);
}

async function runCompare(run) {
  await api.startCompare(videoId);
  buttons({ stop: true });
  while (run === generation) {
    const data = await api.compareStatus(videoId);
    if (run !== generation) return;
    if (data.state === "error") throw new Error(data.error);
    if (data.state === "done") {
      busy("");
      buttons({ replay: true });
      showComparison(run, data);
      return;
    }
    busy(`${data.stage}… ${Math.round(data.progress * 100)}%`, data.progress);
    await wait(500);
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
    await ($("#video-compare").checked ? runCompare(run) : runLive(run));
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
    if (!$("#video-compare").checked) {
      const status = await api.liveStatus(videoId);
      $("#video-results").append(el("p", { class: "note" }, "Stopped early. The report covers only the part analysed."),
        ...summaryBlocks(status));
    }
  } catch (error) {
    showError($("#video-error"), error.message);
  }
}

export function initVideoTab() {
  setupDropzone($("#video-drop"), $("#video-input"), upload);
  $("#video-compare").addEventListener("change", start);
  $("#video-replay").addEventListener("click", start);
  $("#video-stop").addEventListener("click", stop);
}
