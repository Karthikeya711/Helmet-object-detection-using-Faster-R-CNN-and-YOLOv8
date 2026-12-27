// Every call to the backend lives here; other scripts never use fetch directly.
async function request(url, options) {
  let response;
  try {
    response = await fetch(url, options);
  } catch {
    throw new Error("Cannot reach the server. Check that it is still running.");
  }
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : `Request failed (${response.status}).`);
  }
  return response.json();
}

function form(file) {
  const data = new FormData();
  data.append("file", file);
  return data;
}

const post = (url, body) => request(url, { method: "POST", body });

export const api = {
  health: () => request("/api/health"),
  analyzeImage: (file, compare) => post(`/api/images?compare=${compare}`, form(file)),
  rebuildReport: (model_key, threshold, detections) =>
    request("/api/images/report", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_key, threshold, detections }),
    }),
  uploadVideo: (file) => post("/api/videos", form(file)),
  startLive: (id) => post(`/api/videos/${id}/live`),
  liveStatus: (id) => request(`/api/videos/${id}/live`),
  streamUrl: (id) => `/api/videos/${id}/stream?run=${Date.now()}`,
  stopVideo: (id) => post(`/api/videos/${id}/stop`),
  startCompare: (id) => post(`/api/videos/${id}/compare`),
  compareStatus: (id) => request(`/api/videos/${id}/compare`),
  frameUrl: (id, model, number) => `/api/videos/${id}/compare/${model}/${number}`,
};
