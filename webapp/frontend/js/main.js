import { api } from "./api.js";
import { $ } from "./ui.js";
import { initImageTab } from "./image.js";
import { initVideoTab } from "./video.js";

function initTabs() {
  const tabs = document.querySelectorAll("[data-tab]");
  for (const tab of tabs) {
    tab.addEventListener("click", () => {
      for (const other of tabs) {
        other.setAttribute("aria-selected", String(other === tab));
        $(`#tab-${other.dataset.tab}`).hidden = other !== tab;
      }
    });
  }
}

async function watchServer() {
  const pill = $("#status");
  let delay = 1500;
  try {
    const health = await api.health();
    pill.className = health.ready ? "pill ready" : "pill";
    pill.textContent = health.ready
      ? `Models ready · ${health.device === "cuda" ? "GPU" : "CPU (slow)"}`
      : "Loading models…";
    if (health.ready) delay = 10000;
  } catch {
    pill.className = "pill down";
    pill.textContent = "Server offline";
  }
  setTimeout(watchServer, delay);
}

initTabs();
initImageTab();
initVideoTab();
watchServer();
// Dropping a file outside a drop zone should not navigate away from the report.
for (const type of ["dragover", "drop"]) window.addEventListener(type, (e) => e.preventDefault());
