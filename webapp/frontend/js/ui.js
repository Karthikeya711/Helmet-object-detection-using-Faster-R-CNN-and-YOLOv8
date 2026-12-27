// Shared page-building helpers: no network calls here.
export const $ = (selector, root = document) => root.querySelector(selector);

export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "class") node.className = value;
    else node.setAttribute(key, value);
  }
  node.append(...children.filter((c) => c !== null && c !== undefined && c !== false));
  return node;
}

function svg(tag, attrs, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  return node;
}

export function setupDropzone(zone, input, onFile) {
  input.addEventListener("change", () => {
    if (input.files[0]) onFile(input.files[0]);
    input.value = "";
  });
  zone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); }
  });
  for (const type of ["dragenter", "dragover"])
    zone.addEventListener(type, (e) => { e.preventDefault(); zone.classList.add("over"); });
  for (const type of ["dragleave", "drop"])
    zone.addEventListener(type, (e) => { e.preventDefault(); zone.classList.remove("over"); });
  zone.addEventListener("drop", (e) => { if (e.dataTransfer.files[0]) onFile(e.dataTransfer.files[0]); });
}

export function showError(node, message) {
  node.textContent = message || "";
  node.hidden = !message;
}

export function modelHead(name, detail) {
  return el("div", { class: "model-head" }, el("b", {}, name), el("span", {}, detail));
}

export function stat(value, label, kind = "") {
  return el("div", { class: `stat ${kind}` }, el("b", {}, String(value)), el("span", {}, label));
}

function complianceRing(value) {
  const length = 2 * Math.PI * 45;
  const ring = svg("svg", { class: "ring", viewBox: "0 0 110 110", role: "img",
    "aria-label": value === null ? "Compliance not available" : `Compliance ${value}%` });
  ring.append(svg("circle", { class: "track", cx: 55, cy: 55, r: 45 }));
  if (value !== null) {
    ring.append(svg("circle", { class: value < 90 ? "value bad" : "value", cx: 55, cy: 55, r: 45,
      "stroke-dasharray": `${(length * value) / 100} ${length}` }));
  }
  ring.append(svg("text", { x: 55, y: 58 }, value === null ? "–" : `${Math.round(value)}%`));
  ring.append(svg("text", { x: 55, y: 75, class: "small" }, "compliance"));
  return ring;
}

export function reportView(report) {
  const title = el("h2", {}, report.title,
    report.severity && el("span", { class: "badge" }, `${report.severity} risk`));
  const stats = el("div", { class: "stats" },
    stat(report.heads, "Heads assessed"),
    stat(report.helmets, "With helmet", "helmet"),
    stat(report.violations, "No helmet", "violation"),
    // Video reports track confirmed heads only, so they have no "to check" figure.
    report.duration === undefined ? stat(report.uncertain, "To check", "uncertain") : "");
  return el("div", {},
    el("div", { class: `verdict ${report.level}` }, title, el("p", {}, report.summary)),
    el("div", { class: "summary" }, complianceRing(report.compliance), stats),
    el("div", { class: "card" }, el("h3", {}, "Recommended actions"),
      el("ul", { class: "list" }, ...report.actions.map((a) => el("li", {}, a)))),
    el("div", { class: "card" }, el("h3", {}, "Limits of this check"),
      el("ul", { class: "list muted" }, ...report.caveats.map((c) => el("li", {}, c)))));
}

export function cropGallery(title, items) {
  if (!items.length) return null;
  return el("div", { class: "card" }, el("h3", {}, title),
    el("div", { class: "crops" }, ...items.map((item) =>
      el("figure", { class: item.kind || "" },
        el("img", { src: item.src, alt: item.caption }),
        el("figcaption", {}, item.caption)))));
}

export function timelineView(points) {
  if (points.length < 2) return null;
  const end = points[points.length - 1].t || 1;
  const peak = Math.max(1, ...points.map((p) => Math.max(p.helmets, p.violations)));
  const chart = svg("svg", { class: "chart", viewBox: "0 0 100 100", preserveAspectRatio: "none",
    role: "img", "aria-label": "Heads with and without helmets over time" });
  chart.append(svg("line", { x1: 0, y1: 99, x2: 100, y2: 99 }));
  for (const [key, cls] of [["helmets", "h"], ["violations", "v"]]) {
    chart.append(svg("polyline", { class: cls,
      points: points.map((p) => `${(100 * p.t) / end},${98 - (94 * p[key]) / peak}`).join(" ") }));
  }
  return el("div", { class: "card" },
    el("h3", {}, "Heads in view over time (green: helmet, red: none)"), chart,
    el("div", { class: "chart-scale" }, el("span", {}, "0 s"), el("span", {}, `peak ${peak}`),
      el("span", {}, `${end} s`)));
}
