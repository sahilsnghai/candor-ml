// New-run page: data card, target card, form, per-model settings, side panel, start.
// Plain script (no modules, no build): shares globals with the other files, loaded in order by index.html.

// ---------------------------------------------------------------- per-model settings
const mpSpecs = (m) => ((S.options.model_params || {})[S.task] || {})[m] || [];
const selectedModels = () => S.form["compare.models"] || [];
function modelLabel(m) {
  const c = choicesFor(fieldByKey("compare.models")).find((x) => x.value === m);
  return c ? c.label : m;
}
function buildModelParams(errors) {
  if (!S.customize) return null;
  const out = {}, all = S.form["compare.model_params"] || {};
  selectedModels().forEach((m) => {
    const prm = { ...(all[m] || {}) };
    const raw = (S.mpJson[m] || "").trim();
    if (raw) {
      try { Object.assign(prm, JSON.parse(raw)); } catch { errors.push(`${modelLabel(m)}: "Other settings" is not valid JSON`); }
    }
    if (Object.keys(prm).length) out[m] = prm;
  });
  return Object.keys(out).length ? out : null;
}
function renderModelParams(f) {
  const H = S.options.model_params_help || {};
  const all = S.form["compare.model_params"] || {};
  const toggle = `<label class="switch"><input type="checkbox" id="mp-toggle" ${S.customize ? "checked" : ""}><span class="track"></span>
    <span>${S.customize ? "On – custom settings" : "Off – use built-in settings"}</span></label>
    <div class="field-help" style="margin-top:6px">${esc(H.intro || "")}</div>`;
  if (!S.customize) return toggle;
  const models = selectedModels();
  if (!models.length) return toggle + `<div class="callout info">Tick at least one model above to customise its settings.</div>`;
  const cards = models.map((m) => {
    const specs = mpSpecs(m), cur = all[m] || {};
    const changed = Object.keys(cur).length + ((S.mpJson[m] || "").trim() ? 1 : 0);
    const rows = specs.map((s) => {
      const v = cur[s.name];
      let input;
      if (s.type === "select") {
        input = `<select data-mp="${m}" data-mpname="${s.name}">
          <option value="__default__" ${v === undefined ? "selected" : ""}>Default${s.default !== undefined && s.default !== null ? ` (${esc(s.default)})` : ""}</option>
          ${s.choices.map((c) => `<option value='${esc(JSON.stringify(c.value))}' ${v !== undefined && JSON.stringify(v) === JSON.stringify(c.value) ? "selected" : ""}>${esc(c.label)}</option>`).join("")}</select>`;
      } else {
        input = `<input type="number" data-mp="${m}" data-mpname="${s.name}" data-mptype="${s.type}" value="${v ?? ""}"
          ${s.min != null ? `min="${s.min}"` : ""} ${s.max != null ? `max="${s.max}"` : ""} step="${s.step ?? "any"}"
          placeholder="default: ${s.default === null ? "no limit" : esc(s.default)}" style="width:150px">`;
      }
      return `<div class="mp-row">
        <div><div class="field-label">${esc(s.label)} <code class="small muted">${esc(s.name)}</code></div>
          <div class="field-help">${esc(s.help)}</div>
          ${s.more ? `<div class="mp-effect">↑ <b>Higher / on:</b> ${esc(s.more)}</div>` : ""}
          ${s.less ? `<div class="mp-effect">↓ <b>Lower / off:</b> ${esc(s.less)}</div>` : ""}</div>
        <div>${input}</div></div>`;
    }).join("");
    return `<details class="mp-card" ${changed ? "open" : ""}>
      <summary><b>${esc(modelLabel(m))}</b> <span class="muted small">${changed ? `${changed} setting${changed > 1 ? "s" : ""} changed` : "all default"}</span>
        ${changed ? `<a href="#" class="small" data-mpreset="${m}" style="margin-left:8px">reset</a>` : ""}</summary>
      ${rows || `<div class="field-help">No common settings to show for this model.</div>`}
      ${S.advanced || !specs.length ? `<div class="mp-row"><div><div class="field-label">Other settings (JSON)</div>
        <div class="field-help">Any other setting this model accepts, e.g. {"random_state": 7}. Wrong names stop the run with a list of valid ones.</div></div>
        <div><textarea class="mono" data-mpjson="${m}" placeholder="{ }">${esc(S.mpJson[m] || "")}</textarea></div></div>` : ""}
    </details>`;
  }).join("");
  return toggle + `<div class="callout info" style="margin-top:10px">${esc(H.tuning || "")}</div>${cards}`;
}

function buildParams() {
  const p = { base: {}, data: {}, preprocess: {}, compare: {}, tune: {}, ensemble: {}, threshold: {}, reports: {}, forecast: {} };
  const errors = [];
  allFields().forEach((f) => {
    if (!taskOk(f) || !showIfOk(f)) return;
    let v = S.form[f.key];
    if (f.type === "json") {
      if (v === null || v === undefined || (typeof v === "string" && !v.trim())) v = f.key === "preprocess.extra" ? {} : null;
      else if (typeof v === "string") {
        try { v = JSON.parse(v); } catch { errors.push(`${f.label}: not valid JSON`); return; }
      }
    }
    if (f.type === "number") v = v === "" || v === null || v === undefined ? (f.nullable ? null : defaultFor(f)) : Number(v);
    if (f.key === "compare.models" && Array.isArray(v) && v.length === 0) v = null;
    if (f.type === "joins") {
      // joins from an imported YAML name a file path instead of an uploaded file: keep them
      v = (v || []).filter((j) => j.dataset_id || j.path).map((j) => Object.fromEntries(Object.entries({ ...j, path: j.dataset_id || j.path }).filter(([, x]) => x !== null && x !== "" && !(Array.isArray(x) && !x.length))));
      v.forEach((j, i) => { if (!j.on) errors.push(`Join file ${i + 1}: pick the column(s) to match on.`); });
    }
    if (f.type === "model_params") {
      const built = buildModelParams(errors);
      if (built) setPath(p, f.key, built);
      return;
    }
    setPath(p, f.key, v);
  });
  if (!p.data.target) errors.push("Choose the column to predict.");
  if (S.task === "forecast" && !p.forecast.time_column) errors.push("Choose the date / time column (section 2).");
  p.base.task = S.task;
  return { params: p, errors };
}


// ---------------------------------------------------------------- NEW RUN view
async function renderNew(prefill) {
  stopPolling();
  const view = $("#view");
  view.innerHTML = `
    <h1>New training run</h1>
    <p class="intro">Upload a table of past examples. Tell us which column to predict. We'll try several models and give you the best one, with scores and charts explained in plain words.</p>
    <div id="data-card"></div>
    <div id="setup-area"></div>`;
  try { S.datasets = await api("/api/datasets"); } catch { S.datasets = []; }
  try { S.samples = (await api("/api/samples")).filter((x) => x.available); } catch { S.samples = []; }
  renderDataCard();
  if (prefill) await loadPrefill(prefill);
  else if (S.dataset) renderSetup();
}

function renderDataCard() {
  const d = S.dataset;
  const card = $("#data-card");
  const options = S.datasets.map((x) => `<option value="${x.dataset_id}" ${d && d.dataset_id === x.dataset_id ? "selected" : ""}>${esc(x.filename)} · ${x.rows} rows · ${timeAgo(x.uploaded_at)}</option>`).join("");
  card.innerHTML = `
    <div class="card">
      <div class="card-head"><h2>Your data</h2>${d ? `<span class="muted small">ID: <code>${esc(d.dataset_id)}</code></span>` : ""}</div>
      ${d ? datasetSummary(d) : ""}
      <div id="drop" class="drop" ${d ? 'style="padding:16px"' : ""}>
        <div class="big">${d ? "Upload a different file" : "Drop a CSV or Excel (.xlsx) file here, or click to choose"}</div>
        <div class="muted small">One row per example, one column per piece of information, with a header row. Excel uses the first worksheet by default.</div>
        <input id="file" type="file" accept=".csv,text/csv,.xlsx" hidden>
      </div>
      ${S.datasets.length ? `<div class="ds-pick"><span class="muted small">or use an uploaded file:</span>
        <select id="ds-select"><option value="">– choose –</option>${options}</select></div>` : ""}
      ${!d && S.samples.length ? samplesBlock() : ""}
    </div>`;
  const drop = $("#drop"), file = $("#file");
  drop.onclick = () => file.click();
  drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
  drop.ondragleave = () => drop.classList.remove("over");
  drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); if (e.dataTransfer.files[0]) upload(e.dataTransfer.files[0]); };
  file.onchange = () => file.files[0] && upload(file.files[0]);
  const sel = $("#ds-select");
  if (sel) sel.onchange = () => sel.value && selectDataset(sel.value);
  $("#data-card").querySelectorAll("[data-sample]").forEach((el) => (el.onclick = () => useSample(el.dataset.sample)));
}

// No file at hand? A built-in practice dataset, with the column to predict and a quick preset already filled in.
function samplesBlock() {
  return `<div class="samples" id="samples"><div class="small"><b>No data at hand? Try it with sample data:</b></div>
    <div class="sample-list">${S.samples.map((x) => `
      <button class="sample" data-sample="${esc(x.key)}"><b>${esc(x.label)}</b><span class="small muted">${esc(x.help)}</span></button>`).join("")}</div>
    <div class="small muted">The column to predict, the quick settings and two charts are filled in for you: just press <b>Start training</b>.</div></div>`;
}

async function useSample(key) {
  const box = $("#samples");
  if (box) box.innerHTML = `<div class="big"><span class="spinner"></span> Loading the sample data…</div>`;
  try {
    const meta = await api(`/api/samples/${encodeURIComponent(key)}`, { method: "POST" });
    S.datasets = await api("/api/datasets");
    S.preset = "quick";
    useDataset(meta);
    const sm = meta.sample;
    S.form["data.target"] = sm.target;
    if (S.task !== sm.task) setTask(sm.task);
    Object.assign(S.form, clone(sm.settings));
    S.step = GUIDED_STEPS.length - 1;   // straight to "Review and start"
    renderForm();
    toast("Sample data loaded: press Start training");
  } catch (e) {
    renderDataCard();
    $("#drop").insertAdjacentHTML("afterend", `<div class="callout bad">${esc(errText(e))}</div>`);
  }
}

function datasetSummary(d) {
  const missingCols = d.columns.filter((c) => c.missing > 0).length;
  const rows = d.columns.map((c) => `<tr>
      <td><b>${esc(c.name)}</b>${c.looks_like_id ? ' <span class="tag">looks like an ID</span>' : ""}</td>
      <td>${c.kind === "number" ? "Number" : "Text"}</td>
      <td class="num">${c.unique}</td>
      <td class="num">${c.missing ? `<span style="color:var(--warn)">${c.missing_pct}%</span>` : "0"}</td>
      <td class="muted">${c.examples.map(esc).join(", ")}</td></tr>`).join("");
  return `
    <div class="row" style="margin-bottom:12px">
      <span class="tag">📄 ${esc(d.filename)}</span>${d.sheet ? `<span class="tag">Sheet: ${esc(d.sheet)}</span>` : ""}<span class="tag">${d.rows.toLocaleString()} rows</span>
      <span class="tag">${d.columns_count} columns</span>
      <span class="tag">${missingCols ? `${missingCols} columns have gaps` : "no gaps"}</span>
    </div>
    ${d.rows < 100 ? `<div class="callout warn">Only ${d.rows} rows. Models need examples to learn from, so results on this little data may be unreliable.</div>` : ""}
    <details style="margin-bottom:12px"><summary>Look at the columns</summary>
      <div class="table-wrap" style="margin-top:8px;max-height:320px">
        <table><thead><tr><th>Column</th><th>Type</th><th class="num">Different values</th><th class="num">Missing</th><th>Examples</th></tr></thead>
        <tbody>${rows}</tbody></table></div>
    </details>`;
}

async function upload(file) {
  const drop = $("#drop");
  drop.innerHTML = `<div class="big"><span class="spinner"></span> Uploading and checking ${esc(file.name)}…</div>`;
  const fd = new FormData();
  fd.append("file", file);
  try {
    const meta = await api("/api/datasets", { method: "POST", body: fd });
    S.datasets = await api("/api/datasets");
    useDataset(meta);
    toast("File uploaded");
  } catch (e) {
    renderDataCard();
    $("#drop").insertAdjacentHTML("afterend", `<div class="callout bad">${esc(errText(e))}</div>`);
  }
}

async function selectDataset(id) {
  useDataset(await api(`/api/datasets/${id}`));
}

function useDataset(meta) {
  S.dataset = meta;
  S.step = 0;   // guided mode starts again at step 1
  S.form = {};
  // the server guesses the target from its name (churn, label, price...), else the last non-ID column
  const target = meta.columns.find((c) => c.name === meta.suggested_target) || meta.columns.at(-1);
  S.task = target.suggested_task;
  resetFormDefaults(false);
  S.form["data.target"] = target.name;
  S.form["data.drop_columns"] = meta.columns.filter((c) => c.looks_like_id && c.name !== target.name).map((c) => c.name);
  renderDataCard();
  renderSetup();
}

function renderSetup() {
  $("#setup-area").innerHTML = `
    <div class="setup-grid">
      <div id="form-area"></div>
      <div class="side-panel" id="side-panel"></div>
    </div>`;
  renderForm();
}

// ---------------------------------------------------------------- form rendering
// Guided mode (ISSUES UX-3): the same form, one step at a time. "All options" shows everything at once.
const GUIDED_STEPS = ["What to predict", "How long can you wait?", "Important checks", "Review and start"];
function guided() {
  try { return S.guided ?? (localStorage.getItem("automl_guided") !== "0"); } catch { return S.guided ?? true; }
}
function modeBar() {
  const g = guided(), step = S.step || 0;
  return `<div class="card" style="padding:10px 14px"><div class="row" style="justify-content:space-between;flex-wrap:wrap;gap:8px">
    <div class="tabs" style="margin:0"><button class="tab ${g ? "active" : ""}" data-mode="guided">Step by step</button><button class="tab ${g ? "" : "active"}" data-mode="all">All options</button></div>
    ${g ? `<div class="small">${GUIDED_STEPS.map((t, i) => `<span class="${i === step ? "tag" : "muted"}" style="margin-right:6px">${i + 1}. ${esc(t)}</span>`).join("")}</div>` : ""}
  </div></div>`;
}
function stepNav() {
  const step = S.step || 0;
  return `<div class="row" style="justify-content:space-between;margin:4px 0 14px">
    <button class="btn" data-step="${step - 1}" ${step === 0 ? "disabled" : ""}>← Back</button>
    ${step < GUIDED_STEPS.length - 1 ? `<button class="btn btn-primary" data-step="${step + 1}">Next: ${esc(GUIDED_STEPS[step + 1])} →</button>` : ""}</div>`;
}
function checksStep() {
  // the few options that change whether the result can be trusted; everything else keeps its default
  const keys = S.task === "forecast"
    ? ["forecast.time_column", "forecast.id_column", "forecast.horizon", "data.joins", "forecast.covariates", "forecast.models"]
    : ["data.split", "data.group_column", "data.time_column", "data.sensitive_columns", "data.sample_rows", "data.joins"];
  const fields = keys.map(fieldByKey).filter((f) => f && taskOk(f) && showIfOk(f));
  return `<div class="card"><h2>${esc(GUIDED_STEPS[2])}</h2><p class="intro">${S.task === "forecast" ? "Tell us how your dates and series are organised." : "Answer these so the score you get is honest. If unsure, keep the defaults."}</p>${fields.map(renderField).join("")}</div>`;
}
function reviewStep() {
  const { params } = buildParams();
  return `<div class="card"><h2>${esc(GUIDED_STEPS[3])}</h2><p class="intro">Everything else uses safe defaults. Check the summary on the right and press <b>Start training</b>.
    Want to change something specific? Switch to <a href="#" data-mode="all">All options</a>; nothing you chose is lost.</p>
    <div class="kv"><div>Predict</div><div><b>${esc(params.data.target)}</b> (${esc(S.task)})</div>
    <div>Ignored columns</div><div>${(params.data.drop_columns || []).map(esc).join(", ") || "none"}</div>
    <div>Speed</div><div>${esc((S.options.presets.find((p) => p.key === S.preset) || {}).label || "custom")}</div></div></div>`;
}

function renderForm() {
  const area = $("#form-area");
  if (!area) return;
  const sections = S.options.sections;
  if (guided()) {
    const step = S.step || 0;
    area.innerHTML = modeBar() + [renderTargetCard, renderPresets, checksStep, reviewStep][step]() + stepNav();
    bindForm();
    area.querySelectorAll("[data-step]").forEach((b) => (b.onclick = () => { S.step = Number(b.dataset.step); renderForm(); window.scrollTo(0, 0); }));
    renderSide();
    if (S.form["data.target"]) loadLeakCheck();
    return;
  }
  area.innerHTML = modeBar() + renderTargetCard() + renderPresets() +
    `<div class="row" style="margin:6px 0 12px"><label class="switch"><input type="checkbox" id="adv" ${S.advanced ? "checked" : ""}><span class="track"></span>
      <span><b>Show advanced options</b> <span class="muted small">(extra cleaning, feature tricks, expert settings)</span></span></label></div>` +
    sections.filter((s) => s.key !== "base").map(renderSection).join("");
  bindForm();
  renderSide();
  if (S.form["data.target"]) loadLeakCheck();   // leakage check + data report
}

// Runs the server-side leakage check for the chosen target (once per dataset/target/task).
function leakKey() { return `${S.dataset.dataset_id}|${S.form["data.target"]}|${S.task}`; }
async function loadLeakCheck() {
  const key = leakKey();
  if (S.leak && S.leak.key === key) return;
  S.leak = { key, loading: true };
  try {
    const q = new URLSearchParams({ target: S.form["data.target"], task: S.task, threshold: S.form["data.leakage_threshold"] ?? 0.98 });
    const r = await api(`/api/datasets/${S.dataset.dataset_id}/checks?${q}`);
    if (S.leak.key === key) { S.leak = { key, data: r }; renderForm(); }
  } catch { if (S.leak.key === key) S.leak = { key, data: null }; }
}
function leakCallout() {
  if (!S.leak || S.leak.key !== leakKey() || S.form["data.leakage_check"] === "off" || S.task === "forecast") return "";
  if (S.leak.loading) return `<div class="small muted"><span class="spinner"></span> Checking for columns that give away the answer…</div>`;
  const r = S.leak.data;
  if (!r) return "";
  const ignored = new Set(S.form["data.drop_columns"] || []);
  const sus = r.columns.filter((c) => c.suspicious && !ignored.has(c.column));
  const limits = `<div class="small muted" style="margin-top:4px">${esc(S.options.result_help.leak_limits)} <a href="#/help/510-data-report-and-leak-warning">Learn more</a></div>`;   // ML-7
  if (!sus.length) return `<div class="callout good small">✔ No single column gives away the answer (best one alone: ${r.columns[0] ? `${esc(r.columns[0].column)}, ${r.columns[0].metric} ${fmt(r.columns[0].score)}` : "–"}).${limits}</div>`;
  const dropping = S.form["data.leakage_check"] === "drop";
  // a preview on the whole file (exam rows included): the real decision is made again on the training rows only
  return `<div class="callout bad"><b>⚠ Possible leak (preview on the whole file):</b> ${sus.map((c) => `<b>${esc(c.column)}</b> (${c.metric} ${fmt(c.score)})`).join(", ")} predict${sus.length === 1 ? "s" : ""} “${esc(r.target)}” almost perfectly on ${sus.length === 1 ? "its" : "their"} own.
    ${esc(S.options.result_help.leakage)}
    <div class="small muted" style="margin-top:4px">${esc(S.options.result_help.leakage_preview)}</div>
    <div style="margin-top:6px">${dropping ? `<span class="tag">✔ Leaking columns will be removed, checked on the training rows</span>`
      : `<button class="btn btn-sm" id="leak-ignore">Remove columns that leak (checked on the training rows)</button>`}
      or tick ${sus.length === 1 ? "it" : "them"} under “Ignore these columns” yourself if you know ${sus.length === 1 ? "it is" : "they are"} recorded after the outcome.</div>${limits}</div>`;
}

// Data report from the same server check (UX-2)
function qualityReport() {
  if (!S.leak || S.leak.key !== leakKey() || !S.leak.data || !S.leak.data.quality) return "";
  const q = S.leak.data.quality, t = q.target;
  const clean = q.notes.length === 1 && !q.duplicate_rows && !q.outliers.length && !q.correlated_pairs.length && !q.constant_columns.length && !Object.keys(q.mostly_empty).length;
  let bars = "";
  if (t && t.classes) {
    const total = Object.values(t.classes).reduce((a, b) => a + b, 0);
    bars = `<div class="small muted" style="margin-top:8px">Answers in “${esc(S.form["data.target"])}”${t.n_classes > 20 ? ` (top 20 of ${t.n_classes})` : ""}</div>
      ${Object.entries(t.classes).map(([k, v]) => `<div class="bar-row"><span class="bar-label">${esc(k)}</span><span class="bar"><span style="width:${(100 * v / total).toFixed(1)}%"></span></span><span class="small">${pct(v / total, 1)} · ${v.toLocaleString()}</span></div>`).join("")}`;
  }
  return `<details class="data-report" ${clean ? "" : "open"} style="margin:10px 0"><summary><b>Data report</b> ${clean ? "· nothing unusual" : `· ${q.notes.length} thing${q.notes.length === 1 ? "" : "s"} to check`}</summary>
    <div class="small muted" style="margin:6px 0">${esc(S.options.result_help.data_report)}</div>
    <ul class="small" style="margin:0;padding-left:18px">${q.notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul>${bars}</details>`;
}

// One question that sets the winner-picking score and the cut-off goal together (UX-1)
function goalKind() {
  if (S.task === "regression" || S.task === "forecast") return S.task;
  const col = S.dataset && S.dataset.columns.find((c) => c.name === S.form["data.target"]);
  return col && col.unique === 2 ? "binary" : "multiclass";
}
function goalCard() {
  const goals = (S.options.goals || {})[goalKind()] || [];
  if (!goals.length) return "";
  const cur = goals.find((g) => Object.entries(g.sets).every(([k, v]) => S.form[k] === v));
  return `<div class="field">
    <div><div class="field-label">What matters most?</div><div class="field-help">Sets the score that picks the winner${goalKind() === "binary" ? " and the yes/no cut-off" : ""}. You can still change both below.</div></div>
    <div>${goals.map((g) => `<label class="option ${cur === g ? "checked" : ""}" style="margin-bottom:6px"><div class="opt-title"><span><input type="radio" name="goal" data-goal="${esc(g.value)}" ${cur === g ? "checked" : ""}>${esc(g.label)}</span></div><div class="opt-help">${esc(g.help)}</div></label>`).join("")}
    ${cur ? "" : `<div class="choice-help">Custom: you set the score in section 4${goalKind() === "binary" ? " and the cut-off in section 7" : ""}.</div>`}</div></div>`;
}

function renderTargetCard() {
  const d = S.dataset, g = S.options.task_guide;
  const target = S.form["data.target"];
  const col = d.columns.find((c) => c.name === target);
  const taskCards = ["classification", "regression", "forecast"].map((t) => `
    <div class="task-card ${S.task === t ? "selected" : ""}" data-task="${t}">
      <h3>${S.task === t ? "● " : "○ "}${esc(g[t].title)}</h3>
      <div class="small">${esc(g[t].summary)}</div>
      <ul>${g[t].examples.slice(0, 3).map((e) => `<li>${esc(e)}</li>`).join("")}</ul>
      <div class="small muted" style="margin-top:6px"><b>You get:</b> ${esc(g[t].output)}</div>
    </div>`).join("");
  let hint = "";
  if (col) {
    const vals = col.top_values ? Object.keys(col.top_values).slice(0, 6).map(esc).join(", ") : null;
    hint = `<div class="choice-help">“${esc(col.name)}” has <b>${col.unique}</b> different values${vals ? `: ${vals}` : ""}.
      That looks like <b>${col.suggested_task}</b>.${col.suggested_task !== S.task ? ` <span style="color:var(--warn)">You picked ${S.task} — make sure that's what you want.</span>` : ""}
      ${col.missing ? `<br>${col.missing} rows have no answer and will be skipped.` : ""}</div>`;
    if (S.task === "classification" && col.top_values) {
      const counts = Object.values(col.top_values), total = counts.reduce((a, b) => a + b, 0);
      const minShare = Math.min(...counts) / total;
      if (minShare < 0.2) hint += `<div class="callout warn">The rarest answer is only ${pct(minShare, 0)} of rows. Consider <b>F1</b> or <b>Recall</b> as the score and turning on <b>Balance rare classes</b>.</div>`;
    }
  }
  const chips = d.columns.filter((c) => c.name !== target).map((c) => {
    const on = (S.form["data.drop_columns"] || []).includes(c.name);
    return `<span class="col-chip ${on ? "checked" : ""}" data-col="${esc(c.name)}">${esc(c.name)}${c.looks_like_id ? '<span class="hint">ID?</span>' : ""}</span>`;
  }).join("");
  const f = (k) => fieldByKey(k);
  return `
  <div class="card">
    <h2>1. What do you want to predict?</h2>
    <p class="intro">${esc(S.options.sections[0].intro)}</p>
    <div class="field" style="border:none">
      <div><div class="field-label">${esc(f("data.target").label)}</div><div class="field-help">${esc(f("data.target").help)}</div></div>
      <div><select id="target">${d.columns.map((c) => `<option ${c.name === target ? "selected" : ""}>${esc(c.name)}</option>`).join("")}</select>${hint}</div>
    </div>
    ${leakCallout()}
    ${qualityReport()}
    <div class="task-cards">${taskCards}</div>
    ${goalCard()}
    <div class="field">
      <div><div class="field-label">${esc(f("data.drop_columns").label)}</div><div class="field-help">${esc(f("data.drop_columns").help)}</div></div>
      <div><div class="col-chips">${chips}</div><div class="field-help">Click a column to ignore it (crossed out = ignored).</div></div>
    </div>
  </div>`;
}

function renderPresets() {
  return `<div class="card"><h2>Quick settings</h2>
    <p class="intro">Not sure? Pick one. You can still change any option below.</p>
    <div class="presets">${S.options.presets.map((p) => `
      <button class="preset ${S.preset === p.key ? "active" : ""}" data-preset="${p.key}"><b>${esc(p.label)}</b><span class="small muted">${esc(p.help)}</span></button>`).join("")}
    </div></div>`;
}

function renderSection(sec) {
  const fields = sec.fields.filter(visible);
  if (!fields.length) return "";
  return `<div class="card"><h2>${esc(sec.title)}</h2><p class="intro">${esc(sec.intro || "")}</p>${fields.map(renderField).join("")}</div>`;
}

function renderField(f) {
  const v = S.form[f.key];
  let input = "";
  const choices = choicesFor(f);
  if (f.type === "bool") {
    input = `<label class="switch"><input type="checkbox" data-key="${f.key}" ${v ? "checked" : ""}><span class="track"></span><span>${v ? "On" : "Off"}</span></label>`;
  } else if (f.type === "select") {
    const cur = choices.find((c) => c.value === v);
    input = `<select data-key="${f.key}">${choices.map((c) => `<option value="${esc(c.value)}" ${c.value === v ? "selected" : ""}>${esc(c.label)}</option>`).join("")}</select>
      ${cur && cur.help ? `<div class="choice-help">${esc(cur.help)}</div>` : ""}`;
  } else if (f.type === "multiselect") {
    const sel = v || [];
    input = `<div class="option-grid">${choices.map((c) => `
      <label class="option ${sel.includes(c.value) ? "checked" : ""}">
        <div class="opt-title"><span><input type="checkbox" data-multi="${f.key}" value="${esc(c.value)}" ${sel.includes(c.value) ? "checked" : ""}>${esc(c.label)}</span>
        ${c.speed ? `<span class="tag ${c.speed}">${c.speed}</span>` : ""}</div>
        ${c.help ? `<div class="opt-help">${esc(c.help)}</div>` : ""}
      </label>`).join("")}</div>
      <div class="row small" style="margin-top:8px"><a href="#" data-all="${f.key}">Select all</a><a href="#" data-none="${f.key}">Clear</a>
      <span class="muted">${sel.length ? `${sel.length} selected` : f.key === "compare.models" ? "None selected → ALL models will be tried (slow)" : "None selected"}</span></div>`;
  } else if (f.type === "number" && f.format === "percent") {
    input = `<div class="range-row"><input type="range" data-key="${f.key}" min="${f.min}" max="${f.max}" step="${f.step}" value="${v ?? f.default}">
      <span class="range-val" id="rv-${f.key.replace(/\./g, "-")}">${pct(Number(v ?? f.default), 0)}</span></div>`;
  } else if (f.type === "number") {
    input = `<input type="number" data-key="${f.key}" value="${v ?? ""}" ${f.min != null ? `min="${f.min}"` : ""} ${f.max != null ? `max="${f.max}"` : ""} step="${f.step ?? "any"}" style="width:140px" ${f.nullable ? 'placeholder="no limit"' : ""}>`;
  } else if (f.type === "column") {
    const cols = allColumns().filter((c) => c !== S.form["data.target"]);
    input = `<select data-key="${f.key}"><option value="">(choose a column)</option>${cols.map((c) => `<option value="${esc(c)}" ${c === v ? "selected" : ""}>${esc(c)}</option>`).join("")}</select>`;
  } else if (f.type === "joins") {
    input = renderJoins(f);
  } else if (f.type === "column_list") {
    const sel = new Set(v || []);
    // a column can't be in two roles (e.g. a series column AND a column known in advance)
    const taken = new Set((f.exclude || []).flatMap((k) => [].concat(S.form[k] || [])));
    // ML-6: joined columns that are not known in advance are past-only information, never "known in advance"
    const isCovariatePicker = f.key === "forecast.covariates";
    const pastOnly = isCovariatePicker ? new Set(joinedColumns(true)) : new Set();
    const cols = allColumns(isCovariatePicker).filter((c) => c !== S.form["data.target"] && !taken.has(c) && !pastOnly.has(c));
    input = `${pastOnly.size ? `<div class="small muted">Columns from joined files not marked “known in advance” (${[...pastOnly].map(esc).join(", ")}) are used as past-only information automatically.</div>` : ""}<div class="col-chips">${cols.map((c) => `<span class="col-chip pick ${sel.has(c) ? "checked" : ""}" data-list="${f.key}" data-col="${esc(c)}">${esc(c)}</span>`).join("")}</div>`;
  } else if (f.type === "model_params") {
    input = renderModelParams(f);
  } else if (f.type === "json") {
    const txt = typeof v === "string" ? v : v == null || (typeof v === "object" && !Object.keys(v).length) ? "" : JSON.stringify(v, null, 2);
    input = `<textarea data-key="${f.key}" class="mono" placeholder="{ }">${esc(txt)}</textarea>`;
  } else {
    input = `<input type="text" data-key="${f.key}" value="${esc(v ?? "")}">`;
  }
  return `<div class="field ${f.type === "model_params" ? "field-wide" : ""}">
    <div><div class="field-label">${esc(f.label)}${f.advanced ? ' <span class="tag">advanced</span>' : ""}</div>${f.help ? `<div class="field-help">${esc(f.help)}</div>` : ""}</div>
    <div>${input}</div></div>`;
}

function bindForm() {
  const area = $("#form-area");
  bindJoins(area);
  const tgt = $("#target", area);   // only on the "what to predict" step in guided mode
  if (tgt) tgt.onchange = (e) => {
    const name = e.target.value;
    S.form["data.target"] = name;
    S.form["data.drop_columns"] = (S.form["data.drop_columns"] || []).filter((c) => c !== name);
    const col = S.dataset.columns.find((c) => c.name === name);
    if (col && col.suggested_task !== S.task) setTask(col.suggested_task);
    renderForm();
  };
  area.querySelectorAll(".task-card").forEach((el) => (el.onclick = () => { setTask(el.dataset.task); renderForm(); }));
  area.querySelectorAll(".col-chip").forEach((el) => (el.onclick = () => {
    const key = el.dataset.list || "data.drop_columns";
    const list = new Set(S.form[key] || []);
    list.has(el.dataset.col) ? list.delete(el.dataset.col) : list.add(el.dataset.col);
    S.form[key] = [...list];
    if (el.dataset.list) { renderForm(); return; }   // other pickers may hide / show this column now
    el.classList.toggle("checked");
    renderSide();
  }));
  area.querySelectorAll("[data-preset]").forEach((el) => (el.onclick = () => applyPreset(el.dataset.preset)));
  area.querySelectorAll("[data-goal]").forEach((el) => (el.onchange = () => {
    const g = S.options.goals[goalKind()].find((x) => x.value === el.dataset.goal);
    Object.assign(S.form, g.sets);
    renderForm();
  }));
  const li = $("#leak-ignore", area);
  // EXAM-2: the preview above used every row, exam rows too, so it must not pick the columns itself.
  // The pipeline repeats the check on the training rows and drops what leaks there (data.leakage_check: drop).
  if (li) li.onclick = () => { S.form["data.leakage_check"] = "drop"; S.preset = null; renderForm(); };
  const adv = $("#adv", area);
  if (adv) adv.onchange = (e) => { S.advanced = e.target.checked; renderForm(); };
  area.querySelectorAll("[data-mode]").forEach((b) => (b.onclick = (e) => {
    e.preventDefault();
    S.guided = b.dataset.mode === "guided";
    try { localStorage.setItem("automl_guided", S.guided ? "1" : "0"); } catch { /* private window */ }
    renderForm();
  }));

  area.querySelectorAll("[data-key]").forEach((el) => {
    const key = el.dataset.key, f = fieldByKey(key);
    if (el.type === "checkbox") el.onchange = () => { S.form[key] = el.checked; S.preset = null; renderForm(); };
    else if (el.tagName === "SELECT") el.onchange = () => { S.form[key] = f && (f.type === "column" || f.nullable) && !el.value ? null : el.value; S.preset = null; renderForm(); };
    else if (el.type === "range") el.oninput = () => {
      S.form[key] = Number(el.value);
      $(`#rv-${key.replace(/\./g, "-")}`).textContent = pct(Number(el.value), 0);
      renderSide();
    };
    else el.oninput = () => { S.form[key] = f.type === "number" ? (el.value === "" ? null : Number(el.value)) : el.value; renderSide(); };
  });
  area.querySelectorAll("[data-multi]").forEach((el) => (el.onchange = () => {
    const key = el.dataset.multi, set = new Set(S.form[key] || []);
    el.checked ? set.add(el.value) : set.delete(el.value);
    S.form[key] = choicesFor(fieldByKey(key)).map((c) => c.value).filter((v) => set.has(v));
    S.preset = null;
    renderForm();
  }));
  area.querySelectorAll("[data-all]").forEach((el) => (el.onclick = (e) => {
    e.preventDefault(); S.form[el.dataset.all] = choicesFor(fieldByKey(el.dataset.all)).map((c) => c.value); renderForm();
  }));
  area.querySelectorAll("[data-none]").forEach((el) => (el.onclick = (e) => { e.preventDefault(); S.form[el.dataset.none] = []; renderForm(); }));

  // per-model settings
  const mpt = $("#mp-toggle", area);
  if (mpt) mpt.onchange = () => { S.customize = mpt.checked; renderForm(); };
  const setMp = (m, name, val) => {
    const all = (S.form["compare.model_params"] ||= {});
    const cur = (all[m] ||= {});
    if (val === undefined) delete cur[name]; else cur[name] = val;
    if (!Object.keys(cur).length) delete all[m];
  };
  area.querySelectorAll("input[data-mp]").forEach((el) => (el.oninput = () => {
    const v = el.value === "" ? undefined : el.dataset.mptype === "int" ? parseInt(el.value, 10) : Number(el.value);
    setMp(el.dataset.mp, el.dataset.mpname, Number.isNaN(v) ? undefined : v);
    renderSide();
  }));
  area.querySelectorAll("select[data-mp]").forEach((el) => (el.onchange = () => {
    setMp(el.dataset.mp, el.dataset.mpname, el.value === "__default__" ? undefined : JSON.parse(el.value));
    renderForm();
  }));
  area.querySelectorAll("[data-mpjson]").forEach((el) => (el.oninput = () => { S.mpJson[el.dataset.mpjson] = el.value; renderSide(); }));
  area.querySelectorAll("[data-mpreset]").forEach((el) => (el.onclick = (e) => {
    e.preventDefault();
    delete (S.form["compare.model_params"] || {})[el.dataset.mpreset];
    delete S.mpJson[el.dataset.mpreset];
    renderForm();
  }));
}

// ---------------------------------------------------------------- joins: columns from other files
S.joinMeta = S.joinMeta || {};   // dataset id -> its meta (columns), loaded when picked
function joinedColumns(onlyNotKnown, onlyNumeric = false) {
  return (S.form["data.joins"] || []).filter((j) => !onlyNotKnown || !j.known_in_advance).flatMap((j) => {
    const meta = S.joinMeta[j.dataset_id];
    if (!meta) return [];
    const on = j.on || [];
    const cols = j.duplicates === "count" ? ["count"] : meta.columns
      .filter((c) => !on.includes(c.name) && (!onlyNumeric || c.kind === "number"))
      .map((c) => c.name);
    return cols.map((c) => `${j.prefix || ""}${c}`).concat(j.indicator ? [j.indicator] : []);
  });
}
function allColumns(onlyNumeric = false) {
  const main = (S.dataset?.columns || []).filter((c) => !onlyNumeric || c.kind === "number").map((c) => c.name);
  return [...new Set(main.concat(joinedColumns(false, onlyNumeric)))];
}
function renderJoins(f) {
  const list = S.form[f.key] || [];
  const others = S.datasets.filter((d) => !S.dataset || d.dataset_id !== S.dataset.dataset_id);
  const mine = new Set((S.dataset ? S.dataset.columns : []).map((c) => c.name));
  const rows = list.map((j, i) => {
    const meta = S.joinMeta[j.dataset_id];
    const common = meta ? meta.columns.map((c) => c.name).filter((c) => mine.has(c)) : [];
    const on = new Set(j.on || []);
    return `<div class="join-row">
      <div class="row" style="justify-content:space-between"><b>File ${i + 1}</b><a href="#" data-join-remove="${i}" class="small">remove</a></div>
      ${!j.dataset_id && j.path ? `<div class="small">File on the server: <code>${esc(j.path)}</code> · matched on <b>${esc([].concat(j.on || []).join(", "))}</b> (from imported settings)</div>` : `
      <label class="small">File <select data-join="${i}" data-jk="dataset_id"><option value="">(choose an uploaded file)</option>
        ${others.map((d) => `<option value="${esc(d.dataset_id)}" ${d.dataset_id === j.dataset_id ? "selected" : ""}>${esc(d.filename)} · ${d.rows} rows</option>`).join("")}</select></label>`}
      ${meta ? `<div class="small" style="margin-top:6px">Match rows on (columns in both files):</div>
        <div class="col-chips">${common.map((c) => `<span class="col-chip pick ${on.has(c) ? "checked" : ""}" data-join-on="${i}" data-col="${esc(c)}">${esc(c)}</span>`).join("") || '<span class="muted small">no shared column names</span>'}</div>
        <div class="join-grid">
          <label class="small">Several rows for one match <select data-join="${i}" data-jk="duplicates">
            ${[["error", "Stop and tell me"], ["first", "Keep the first"], ["last", "Keep the last"], ["sum", "Add up numbers"], ["mean", "Average numbers"], ["count", "Count them"]].map(([v, l]) => `<option value="${v}" ${(j.duplicates || "error") === v ? "selected" : ""}>${l}</option>`).join("")}</select></label>
          <label class="small">Fill gaps <select data-join="${i}" data-jk="fill">
            ${[["none", "Leave empty"], ["ffill", "Last known value"], ["zero", "0"]].map(([v, l]) => `<option value="${v}" ${(j.fill || "none") === v ? "selected" : ""}>${l}</option>`).join("")}</select></label>
          <label class="small">Add a 1/0 column "has a match" named <input type="text" data-join="${i}" data-jk="indicator" value="${esc(j.indicator || "")}" placeholder="e.g. is_holiday"></label>
          <label class="small">Prefix for new columns <input type="text" data-join="${i}" data-jk="prefix" value="${esc(j.prefix || "")}" placeholder="e.g. holiday_"></label>
          <label class="small">Only rows where (JSON) <input type="text" class="mono" data-join="${i}" data-jk="where" value="${esc(j.where ? JSON.stringify(j.where) : "")}" placeholder='{"locale": "National"}'></label>
        </div>
        ${S.task === "forecast" ? `<label class="small" style="display:block;margin-top:6px"><input type="checkbox" data-join-kia="${i}" ${j.known_in_advance ? "checked" : ""}>
          Known in advance: I also know these values for the future days I forecast (holidays, planned promotions)</label>
          <div class="small muted">Not ticked: used as past-only information (e.g. oil prices, transactions), which is the safe choice.</div>` : ""}` : ""}
    </div>`;
  }).join("");
  return `${rows}<div class="row" style="margin-top:8px"><button class="btn btn-sm" data-join-add>+ Join a file</button>
    <label class="btn btn-sm">Upload a file to join<input type="file" accept=".csv,.xlsx" data-join-upload hidden></label></div>`;
}
async function loadJoinMeta(id) {
  if (!id || S.joinMeta[id]) return;
  try { S.joinMeta[id] = await api(`/api/datasets/${id}`); } catch { /* removed meanwhile */ }
}
function bindJoins(area) {
  const list = () => (S.form["data.joins"] ||= []);
  const missing = list().filter((j) => j.dataset_id && !S.joinMeta[j.dataset_id]);   // e.g. "run again with changes"
  if (missing.length) Promise.all(missing.map((j) => loadJoinMeta(j.dataset_id))).then(() => renderForm());
  const add = $("[data-join-add]", area);
  if (!add) return;
  add.onclick = (e) => { e.preventDefault(); list().push({ dataset_id: "", on: [], duplicates: "error", fill: "none" }); renderForm(); };
  area.querySelectorAll("[data-join-remove]").forEach((a) => (a.onclick = (e) => { e.preventDefault(); list().splice(Number(a.dataset.joinRemove), 1); renderForm(); }));
  area.querySelectorAll("[data-join-on]").forEach((c) => (c.onclick = () => {
    const j = list()[Number(c.dataset.joinOn)], on = new Set(j.on || []);
    on.has(c.dataset.col) ? on.delete(c.dataset.col) : on.add(c.dataset.col);
    j.on = [...on];
    renderForm();
  }));
  area.querySelectorAll("[data-join-kia]").forEach((el) => (el.onchange = () => {
    const j = list()[Number(el.dataset.joinKia)];
    // ML-6: a wrong tick lets the exam see real future values (like tomorrow's oil price): ask first
    if (el.checked && !confirm("Will you really know these values for every future day you forecast, before it happens?\n\n"
      + "Yes for holidays or planned promotions. No for prices, sales of other things, weather or transactions: "
      + "the exam would use their real future values and look better than your forecasts will be.")) { el.checked = false; return; }
    j.known_in_advance = el.checked || null;
    if (!el.checked) {   // its columns can no longer be "known in advance"
      const gone = new Set(joinedColumns(true));
      S.form["forecast.covariates"] = (S.form["forecast.covariates"] || []).filter((c) => !gone.has(c));
    }
    renderForm();
  }));
  area.querySelectorAll("[data-join]").forEach((el) => (el[el.tagName === "SELECT" ? "onchange" : "oninput"] = async () => {
    const j = list()[Number(el.dataset.join)], k = el.dataset.jk;
    if (k === "where") {
      try { j.where = el.value.trim() ? JSON.parse(el.value) : null; el.classList.remove("bad"); } catch { el.classList.add("bad"); return; }
    } else j[k] = el.value || null;
    if (k === "dataset_id") { j.on = []; await loadJoinMeta(el.value); j.on = (S.joinMeta[el.value] ? S.joinMeta[el.value].columns.map((c) => c.name) : []).filter((c) => S.dataset.columns.some((d) => d.name === c)); }
    if (el.tagName === "SELECT") renderForm(); else renderSide();
  }));
  const up = $("[data-join-upload]", area);
  if (up) up.onchange = async () => {   // upload WITHOUT switching the main table
    const fd = new FormData();
    fd.append("file", up.files[0]);
    try {
      const meta = await api("/api/datasets", { method: "POST", body: fd });
      S.datasets = await api("/api/datasets");
      S.joinMeta[meta.dataset_id] = meta;
      const on = meta.columns.map((c) => c.name).filter((c) => S.dataset.columns.some((d) => d.name === c));
      list().push({ dataset_id: meta.dataset_id, on, duplicates: "error", fill: "none" });
      toast(`Uploaded ${meta.filename}`);
      renderForm();
    } catch (e) { toast(errText(e)); }
  };
}
