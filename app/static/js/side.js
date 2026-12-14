// Side panel of the new-run page: summary, warnings, YAML/JSON/API views, start button.
// Plain script (no modules, no build): shares globals with the other files, loaded in order by index.html.

// ---------------------------------------------------------------- side panel: summary, YAML/JSON/API, start
let validateTimer = null;
function renderSide() {
  const side = $("#side-panel");
  if (!side) return;
  const { params, errors } = buildParams();
  const metric = choicesFor(fieldByKey("compare.sort_metric")).find((c) => c.value === params.compare.sort_metric);
  const models = params.compare.models;
  const body = { dataset_id: S.dataset.dataset_id, name: `${params.data.target} · ${S.task}`, merge_defaults: false, params };
  const curl = `curl -X POST ${location.origin}/api/train \\\n  -H "Content-Type: application/json" \\\n  -d '${JSON.stringify(body)}'`;
  side.innerHTML = `
    <div class="card">
      <h2>Ready to train?</h2>
      <div class="kv" style="margin:10px 0">
        <div>Predict</div><div><b>${esc(params.data.target || "–")}</b></div>
        <div>Type</div><div>${esc(S.task)}</div>
        ${S.task === "forecast" ? `
        <div>Date column</div><div>${esc(params.forecast.time_column || "–")}</div>
        <div>Series</div><div>${esc([].concat(params.forecast.id_column || []).join(" + ") || "one series")}</div>
        <div>How far ahead</div><div>${esc(params.forecast.horizon)} steps</div>
        <div>Models</div><div>${(params.forecast.models || []).length}</div>
        <div>Winner chosen by</div><div>${esc(params.forecast.metric)}</div>
        <div>Known in advance</div><div>${(params.forecast.covariates || []).map(esc).join(", ") || "none"}</div>` : `
        <div>Winner chosen by</div><div>${esc(metric ? metric.label : params.compare.sort_metric)}</div>
        <div>Models</div><div>${models ? models.length : "all"}</div>
        <div>Custom model settings</div><div>${params.compare.model_params ? Object.keys(params.compare.model_params).map(modelLabel).map(esc).join(", ") : "none"}</div>
        <div>Fine-tuning</div><div>${params.tune.enabled ? `${params.tune.n_iter} tries${params.tune.top_n > 1 ? ` × top ${params.tune.top_n}` : ""}${params.tune.time_limit ? `, max ${params.tune.time_limit} min` : ""}` : "off"}</div>
        <div>Team-up</div><div>${esc(params.ensemble.method)}</div>
        <div>Ignored columns</div><div>${(params.data.drop_columns || []).length}</div>
        <div>Exam rows</div><div>${esc({ random: "random", group: `per ${params.data.group_column || "group"}`, time: `newest by ${params.data.time_column || "time"}` }[params.data.split] || "random")}</div>
        ${S.task === "classification" ? `<div>Yes/no cut-off</div><div>${params.threshold.value != null ? params.threshold.value : params.threshold.optimize ? "optimized" : "50%"}</div>` : ""}`}
      </div>
      ${slowWarning(params)}
      <div id="side-errors">${errorList(errors.length ? errors : S.errors)}</div>
      <input id="run-name" type="text" placeholder="Run name (optional)" style="width:100%;margin-bottom:10px">
      <label class="small" style="display:flex;gap:6px;align-items:flex-start;margin-bottom:10px" title="${esc(S.options.result_help.exam_lock)}">
        <input type="checkbox" id="lock-test" ${S.lockTest ? "checked" : ""}><span>Hide the exam score until I pick my final run <span class="muted">(recommended when you try many variants)</span></span></label>
      <button class="btn btn-primary btn-lg" id="start" style="width:100%" ${errors.length ? "disabled" : ""}>▶ Start training</button>
      <div class="small muted" style="margin-top:8px">Runs in the background. You can watch live progress or close the page and come back.</div>
    </div>
    <div class="card">
      <div class="tabs">
        ${["yaml", "json", "api"].map((t) => `<button class="tab ${S.sideTab === t ? "active" : ""}" data-tab="${t}">${t === "api" ? "API call" : t.toUpperCase()}</button>`).join("")}
        <span class="spacer"></span><button class="btn btn-sm" id="copy">Copy</button>
      </div>
      <pre class="code-box" id="code">${S.sideTab === "json" ? esc(JSON.stringify(params, null, 2)) : S.sideTab === "api" ? esc(curl) : "loading…"}</pre>
      <div class="small muted" style="margin-top:6px">${S.sideTab === "yaml" ? "Same format as params.yaml — paste it into the repo to run it with <code>dvc repro</code>." : S.sideTab === "api" ? "Send this from any script to train without the UI." : "Use this as <code>params</code> in POST /api/train."}</div>
      <details style="margin-top:10px"><summary>Import a params.yaml</summary>
        <textarea id="import-yaml" class="mono" placeholder="Paste YAML here" style="min-height:120px;margin-top:6px"></textarea>
        <button class="btn btn-sm" id="import-btn" style="margin-top:6px">Apply to form</button>
      </details>
    </div>`;
  side.querySelectorAll("[data-tab]").forEach((el) => (el.onclick = () => { S.sideTab = el.dataset.tab; renderSide(); }));
  $("#copy").onclick = () => navigator.clipboard.writeText($("#code").textContent).then(() => toast("Copied"));
  $("#start").onclick = () => startTraining();
  $("#lock-test").onchange = (e) => { S.lockTest = e.target.checked; };
  $("#import-btn").onclick = importYaml;
  if (S.sideTab === "yaml") api("/api/params/to-yaml", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(params) })
    .then((t) => { const c = $("#code"); if (c && S.sideTab === "yaml") c.textContent = t; });
  // live server-side validation (debounced)
  clearTimeout(validateTimer);
  if (!errors.length) validateTimer = setTimeout(async () => {
    try {
      await api("/api/params/validate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      S.errors = [];
    } catch (e) { S.errors = (e.detail && e.detail.errors) || [errText(e)]; }
    const el = $("#side-errors"); if (el) el.innerHTML = errorList(S.errors);
    const st = $("#start"); if (st) st.disabled = S.errors.length > 0;
  }, 350);
}
const errorList = (errs) => (errs && errs.length ? `<div class="callout bad"><b>Please fix:</b><ul class="errors" style="margin:6px 0 0;padding-left:18px">${errs.map((e) => `<li>${esc(e)}</li>`).join("")}</ul></div>` : "");

async function startTraining() {
  const { params, errors } = buildParams();
  if (errors.length) return;
  const btn = $("#start");
  btn.disabled = true;
  btn.innerHTML = `<span class="spinner"></span> Starting…`;
  try {
    const job = await api("/api/train", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dataset_id: S.dataset.dataset_id, params, merge_defaults: false, name: $("#run-name").value || null, lock_test: !!S.lockTest }),
    });
    location.hash = `#/job/${job.job_id}`;
    refreshRuns();
  } catch (e) {
    S.errors = (e.detail && e.detail.errors) || [errText(e)];
    renderSide();
  }
}

function formFromParams(p) {
  if (p.base && p.base.task) S.task = p.base.task;
  resetFormDefaults(true);
  allFields().forEach((f) => {
    const v = getPath(p, f.key);
    if (v !== undefined) S.form[f.key] = f.type === "json" && v && typeof v === "object" ? JSON.stringify(v, null, 2) : v;
  });
  // keys under preprocess that the form doesn't know go to "extra"
  const known = new Set(allFields().map((f) => f.key));
  const extra = {};
  Object.entries(p.preprocess || {}).forEach(([k, v]) => { if (!known.has(`preprocess.${k}`)) extra[k] = v; });
  if (Object.keys(extra).length) { S.form["preprocess.extra"] = JSON.stringify(extra, null, 2); S.advanced = true; }
  if (S.form["compare.models"] == null) S.form["compare.models"] = [];
  // per-model settings: known ones go to the boxes, the rest to "Other settings (JSON)"
  const mp = (p.compare || {}).model_params || {};
  S.form["compare.model_params"] = {};
  S.mpJson = {};
  Object.entries(mp).forEach(([m, prm]) => {
    const known = new Set(mpSpecs(m).map((s) => s.name)), k = {}, other = {};
    Object.entries(prm || {}).forEach(([n, v]) => ((known.has(n) ? k : other)[n] = v));
    if (Object.keys(k).length) S.form["compare.model_params"][m] = k;
    if (Object.keys(other).length) { S.mpJson[m] = JSON.stringify(other, null, 2); S.advanced = true; }
  });
  S.customize = Object.keys(mp).length > 0;
  S.preset = null;
}

async function importYaml() {
  const txt = $("#import-yaml").value;
  try {
    const p = await api("/api/params/from-yaml", { method: "POST", headers: { "Content-Type": "text/plain" }, body: txt });
    formFromParams(p);
    renderForm();
    toast("Settings applied");
  } catch (e) { toast(errText(e)); }
}

async function loadPrefill({ jobId }) {
  const job = await api(`/api/jobs/${jobId}`);
  const yamlText = await api(`/api/jobs/${jobId}/params`);
  const p = await api("/api/params/from-yaml", { method: "POST", headers: { "Content-Type": "text/plain" }, body: yamlText });
  if (job.dataset_id) {
    try { S.dataset = await api(`/api/datasets/${job.dataset_id}`); } catch { S.dataset = null; }
  }
  if (!S.dataset) { toast("The original data file is gone — upload it again."); return; }
  formFromParams(p);
  renderDataCard();
  renderSetup();
  toast("Loaded settings from the previous run — change anything and start again");
}

// Warn BEFORE training when the chosen models will be very slow on this many rows (ISSUES E-3)
const SLOW = { knn: "K Nearest Neighbors", rbfsvm: "SVM (radial)", gpc: "Gaussian Process", mlp: "Neural network" };
function slowWarning(params) {
  const rows = S.dataset ? S.dataset.rows : 0;
  if (S.task === "forecast" || rows <= 50000) return "";
  const sample = params.data.sample_rows;
  const n = sample ? Math.min(sample, rows) : rows;
  if (n <= 50000) return "";
  const slow = (params.compare.models || []).filter((m) => SLOW[m]).map((m) => SLOW[m]);
  const items = [];
  if (slow.length) items.push(`${slow.join(", ")} can take hours on ${n.toLocaleString()} rows`);
  if (params.preprocess.fix_imbalance) items.push("balancing rare classes creates many extra rows in every fold");
  if (!params.compare.models) items.push("“all models” includes slow ones");
  if (!items.length) return "";
  return `<div class="callout warn small">⏱ ${items.map(esc).join("; ")}. Try <b>Quick look</b> (data.sample_rows, e.g. 20000) first, or remove them.</div>`;
}
