/* Auto ML Pipeline UI - plain JavaScript, no build step.
 * The form is generated from GET /api/options, so every option has its help text. */

const S = {
  options: null,       // from /api/options
  datasets: [],
  dataset: null,       // full dataset meta
  task: "classification",
  form: {},            // dotted key -> value
  advanced: false,
  preset: "balanced",
  sideTab: "yaml",
  errors: [],
  poll: null,
  logOffset: 0,
  jobParams: null,
  resultsShownFor: null,
  customize: false,    // "Customize model settings" toggle
  mpJson: {},          // model id -> raw JSON text of extra settings
};

// ---------------------------------------------------------------- helpers
const $ = (sel, el = document) => el.querySelector(sel);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const clone = (x) => JSON.parse(JSON.stringify(x));
const pct = (v, d = 1) => (v == null ? "–" : `${(v * 100).toFixed(d)}%`);
const fmt = (v) => (v == null ? "–" : typeof v === "number" ? (Math.abs(v) >= 1000 ? v.toLocaleString(undefined, { maximumFractionDigits: 1 }) : +v.toFixed(4)) : v);

let tokenPrompt = null;
function askToken() {
  tokenPrompt ||= (async () => {
    for (let i = 0; i < 3; i++) {
      const t = prompt(i ? "Wrong token. Try again:" : "This server needs your access token (ask your admin; they create it with scripts/users.py):");
      if (!t) return false;
      const r = await fetch("/api/auth", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ token: t }) });
      if (r.ok) { document.cookie = `automl_token=${encodeURIComponent(t)}; path=/; SameSite=Strict${location.protocol === "https:" ? "; Secure" : ""}`; return true; }
    }
    return false;
  })().finally(() => setTimeout(() => (tokenPrompt = null), 0));
  return tokenPrompt;
}

async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  if (r.status === 401 && !opts.retried && (await askToken())) return api(path, { ...opts, retried: true });
  const ct = r.headers.get("content-type") || "";
  const body = ct.includes("json") ? await r.json() : await r.text();
  if (!r.ok) throw body;
  return opts.withHeaders ? { body, headers: r.headers } : body;
}
function errText(e) {
  if (!e) return "Unknown error";
  if (typeof e === "string") return e;
  const d = e.detail ?? e;
  if (d && d.errors) return d.errors.join("\n");
  return typeof d === "string" ? d : JSON.stringify(d);
}
function toast(msg) {
  const t = $("#toast");
  t.textContent = msg;
  t.classList.remove("hidden");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => t.classList.add("hidden"), 2600);
}
function setPath(obj, key, val) {
  const parts = key.split(".");
  let o = obj;
  parts.slice(0, -1).forEach((p) => (o = o[p] ??= {}));
  o[parts.at(-1)] = val;
}
function getPath(obj, key) {
  return key.split(".").reduce((o, p) => (o == null ? undefined : o[p]), obj);
}
function timeAgo(iso) {
  if (!iso) return "";
  const s = (Date.now() - new Date(iso)) / 1000;
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  return new Date(iso).toLocaleDateString();
}
function duration(a, b) {
  if (!a) return "";
  const s = Math.max(0, ((b ? new Date(b) : Date.now()) - new Date(a)) / 1000);
  return s < 60 ? `${Math.round(s)}s` : `${Math.floor(s / 60)}m ${Math.round(s % 60)}s`;
}

// ---------------------------------------------------------------- options / form state
const allFields = () => S.options.sections.flatMap((s) => s.fields);
const fieldByKey = (k) => allFields().find((f) => f.key === k);
const taskOk = (f) => !f.tasks || f.tasks.includes(S.task);
function showIfOk(f) {
  if (!f.show_if) return true;
  return Object.entries(f.show_if).every(([k, v]) => (Array.isArray(v) ? v.includes(S.form[k]) : S.form[k] === v));
}
const visible = (f) => taskOk(f) && showIfOk(f) && (!f.advanced || S.advanced);
const choicesFor = (f) => (f.choices_by_task ? f.choices_by_task[S.task] : f.choices) || [];
function defaultFor(f) {
  const d = f.default_by_task ? f.default_by_task[S.task] : f.default;
  return d === undefined ? null : clone(d);
}
function resetFormDefaults(keepData = true) {
  const keep = keepData ? { "data.target": S.form["data.target"], "data.drop_columns": S.form["data.drop_columns"] } : {};
  allFields().forEach((f) => (S.form[f.key] = defaultFor(f)));
  if (keepData) Object.assign(S.form, keep);
  S.form["base.task"] = S.task;
  applyPreset(S.preset, false);
}
function resetTaskDependent() {
  allFields().filter((f) => f.default_by_task).forEach((f) => (S.form[f.key] = defaultFor(f)));
  const p = S.options.presets.find((x) => x.key === S.preset);
  if (p) Object.entries(p.values).forEach(([k, v]) => {
    if (v && typeof v === "object" && !Array.isArray(v) && v[S.task] !== undefined) S.form[k] = clone(v[S.task]);
  });
}
function applyPreset(key, rerender = true) {
  const p = S.options.presets.find((x) => x.key === key);
  if (!p) return;
  S.preset = key;
  Object.entries(p.values).forEach(([k, v]) => {
    const perTask = v && typeof v === "object" && !Array.isArray(v);
    if (perTask && v[S.task] === undefined) return;   // e.g. forecast.models in a classification run
    S.form[k] = perTask ? clone(v[S.task]) : clone(v);
  });
  if (rerender) renderForm();
}
function setTask(task) {
  S.task = task;
  S.form["base.task"] = task;
  if (task === "forecast" && !S.form["forecast.time_column"] && S.dataset) {   // first date-like column
    const d = S.dataset.columns.find((c) => c.looks_like_date && c.name !== S.form["data.target"]);
    S.form["forecast.time_column"] = d ? d.name : null;
  }
  S.form["compare.model_params"] = {};   // different models per task
  S.mpJson = {};
  resetTaskDependent();
}


// ---------------------------------------------------------------- sidebar
async function refreshRuns() {
  let runs = [];
  try { runs = await api("/api/jobs"); } catch { return; }
  const cur = location.hash.split("/")[2];
  const el = $("#runs-list");
  if (!runs.length) { el.innerHTML = `<div class="muted small pad">No runs yet. Upload data to start.</div>`; return; }
  el.innerHTML = runs.map((j) => {
    // the CV (training) score: runs are chosen by it, the exam score is only the final check
    const score = j.cv_score != null ? `CV ${j.sort_metric} ${fmt(j.cv_score)}${j.test_locked ? " 🔒" : ""}` : j.status === "running" ? `${j.progress}%` : "";
    return `<a href="#/job/${j.job_id}" class="${j.job_id === cur ? "active" : ""}">
      <div class="run-name">${esc(j.name)}</div>
      <div class="run-meta"><span class="dot ${j.status}"></span>${esc(j.status)} · ${esc(score)} · ${timeAgo(j.created_at)}</div></a>`;
  }).join("");
}
