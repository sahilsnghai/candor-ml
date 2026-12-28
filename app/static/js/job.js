// Run page: live progress, leaderboard, results, predictions.
// Plain script (no modules, no build): shares globals with the other files, loaded in order by index.html.

// ---------------------------------------------------------------- JOB view
const STEPS = [
  { label: "Load data", from: 0, to: 7 },
  { label: "Clean & prepare", from: 8, to: 14 },
  { label: "Compare models", from: 15, to: 65 },
  { label: "Fine-tune", from: 66, to: 79, skip: (p) => !(p.tune && p.tune.enabled) },
  { label: "Team-up", from: 80, to: 87, skip: (p) => !p.ensemble || p.ensemble.method === "none" },
  { label: "Final model & charts", from: 88, to: 96 },
  { label: "Final exam", from: 97, to: 100 },
];

async function renderJob(id) {
  stopPolling();
  S.logOffset = 0;
  S.resultsShownFor = null;
  S.jobParams = null;
  const view = $("#view");
  view.innerHTML = `<div class="muted"><span class="spinner"></span> Loading…</div>`;
  let job;
  try { job = await api(`/api/jobs/${id}`); } catch { view.innerHTML = `<div class="callout bad">Run not found.</div>`; return; }
  try {
    const y = await api(`/api/jobs/${id}/params`);
    S.jobParams = await api("/api/params/from-yaml", { method: "POST", headers: { "Content-Type": "text/plain" }, body: y });
  } catch { S.jobParams = {}; }
  view.innerHTML = `
    <div class="job-head">
      <div><h1 id="job-title"></h1><div class="job-sub" id="job-sub"></div></div>
      <div class="row" id="job-actions"></div>
    </div>
    <div class="card" id="progress-card"></div>
    <div id="results"></div>
    <div class="card" id="leader-card"><div class="card-head"><h2>Model race</h2><span class="muted small" id="leader-note"></span></div><div id="leaderboard" class="muted">Waiting for the first model…</div></div>
    <div class="card"><details id="log-details"><summary>Technical log</summary><pre class="log" id="log"></pre></details></div>`;
  updateJob(job);
  if (["queued", "running"].includes(job.status)) startPolling(id);
  else pollLogs(id);
}

function startPolling(id) {
  const tick = async () => {
    try {
      const job = await api(`/api/jobs/${id}`);
      updateJob(job);
      pollLogs(id);
      if (!["queued", "running"].includes(job.status)) { stopPolling(); refreshRuns(); }
    } catch { /* server busy, try again */ }
  };
  S.poll = setInterval(tick, 1500);
  tick();
}
function stopPolling() { if (S.poll) clearInterval(S.poll); S.poll = null; }

async function pollLogs(id) {
  try {
    const { body, headers } = await api(`/api/jobs/${id}/logs?offset=${S.logOffset}`, { withHeaders: true });
    S.logOffset = Number(headers.get("X-Next-Offset") || S.logOffset);
    if (body) {
      const log = $("#log");
      if (!log) return;
      const atBottom = log.scrollTop + log.clientHeight >= log.scrollHeight - 30;
      log.textContent += body;
      if (atBottom) log.scrollTop = log.scrollHeight;
    }
  } catch { /* ignore */ }
}

function updateJob(job) {
  const p = S.jobParams || {};
  $("#job-title").textContent = job.name;
  $("#job-sub").innerHTML = `
    <span class="badge ${job.status}">${job.status}</span>
    <span>Predicting <b>${esc(job.target)}</b> (${esc(job.task)})</span>
    <span>Winner by <b>${esc(job.sort_metric)}</b></span>
    <span>⏱ ${duration(job.started_at, job.finished_at)}</span>
    <span class="muted">${esc(job.job_id)}</span>`;
  const running = ["queued", "running"].includes(job.status);
  $("#job-actions").innerHTML = running
    ? `<button class="btn btn-danger" id="cancel">Stop</button>`
    : `<a class="btn" href="#/new/from/${job.job_id}">↻ Run again with changes</a>
       ${job.status === "completed" ? `<button class="btn" id="reproduce" title="Same data, settings and code: the scores should match exactly">⟲ Reproduce</button>
       <button class="btn" id="promote" title="Give it a stable name and prediction URL; track how it does in real life">⭐ Put in use</button>` : ""}
       <button class="btn btn-ghost btn-danger" id="delete">Delete</button>`;
  if ($("#cancel")) $("#cancel").onclick = async () => {
    if (!confirm("Stop this run?")) return;
    await api(`/api/jobs/${job.job_id}/cancel`, { method: "POST" });
    toast("Stopped");
  };
  if ($("#delete")) $("#delete").onclick = async () => {
    if (!confirm("Delete this run and its model?")) return;
    await api(`/api/jobs/${job.job_id}`, { method: "DELETE" });
    location.hash = "#/new";
    refreshRuns();
  };

  // progress + stepper
  const prog = job.progress || 0;
  const cls = job.status === "completed" ? "done" : job.status === "failed" ? "failed" : "";
  const steps = STEPS.map((s, i) => {
    let state = "";
    if (s.skip && s.skip(p)) state = "skipped";
    else if (job.status === "completed" || prog > s.to) state = "done";
    else if (prog >= s.from && running) state = "active";
    return `<div class="step ${state}"><div class="circle">${state === "done" ? "✓" : state === "skipped" ? "–" : i + 1}</div>${s.label}${state === "skipped" ? "<br><span class='muted'>(off)</span>" : ""}</div>`;
  }).join("");
  const msg = job.status === "queued" ? "Waiting for another run to finish…" : job.status === "failed" ? `Failed: ${job.message}` : job.message;
  $("#progress-card").innerHTML = `
    <div class="progress-outer"><div class="progress-inner ${cls}" style="width:${job.status === "failed" ? Math.max(prog, 4) : prog}%"></div></div>
    <div class="progress-label"><span>${running ? '<span class="spinner"></span> ' : ""}${esc(msg)}</span><span>${prog}%</span></div>
    <div class="stepper">${steps}</div>
    ${job.status === "failed" ? `<div class="callout bad" style="margin-top:14px"><b>What went wrong:</b> ${esc(job.error)}
      ${job.error_detail ? `<pre class="mono small" style="white-space:pre-wrap;margin:8px 0 0">${esc(job.error_detail)}</pre>` : ""}
      <div style="margin-top:6px">Open the technical log below for details, then “Run again with changes”.</div></div>` : ""}
    ${job.status === "cancelled" ? `<div class="callout warn" style="margin-top:14px">This run was stopped.</div>` : ""}`;

  renderLeaderboard(job);
  if (job.status === "completed" && S.resultsShownFor !== job.job_id) {
    S.resultsShownFor = job.job_id;
    renderResults(job);
  }
}

function metricInfo(task, metric) {
  const list = S.options.sections.flatMap((s) => s.fields).find((f) => f.key === "compare.sort_metric").choices_by_task[task] || [];
  return list.find((m) => m.value === metric) || { label: metric, higher_is_better: true };
}

function renderLeaderboard(job) {
  const lb = job.results && job.results.leaderboard;
  const el = $("#leaderboard");
  if (!lb || !lb.length) return;
  const metric = job.sort_metric, info = metricInfo(job.task, metric);
  const cols = Object.keys(lb[0]).filter((c) => !["id", "Model", "TT (Sec)"].includes(c));
  // ML-2: with 3+ answers PyCaret's F1 is weighted by class size; say so (Macro F1 counts every answer the same)
  const multi = ((job.results.summary || {}).n_classes || 0) > 2;
  const lbLabel = (c) => (c === "F1" && multi ? "F1 (weighted)" : c);
  const vals = lb.map((r) => r[metric]).filter((v) => v != null);
  const max = Math.max(...vals), min = Math.min(...vals);
  const width = (v) => {
    if (v == null) return 0;
    if (info.higher_is_better) return max > 0 ? (v / max) * 100 : 0;
    return max === min ? 100 : 30 + 70 * ((max - v) / (max - min));
  };
  const running = ["queued", "running"].includes(job.status);
  $("#leader-note").textContent = `${info.higher_is_better ? "Higher" : "Lower"} ${info.label} is better · cross-validation on training data${running ? " · updating live" : ""}`;
  el.innerHTML = `<div class="table-wrap"><table>
    <thead><tr><th>#</th><th>Model</th>${cols.map((c) => `<th class="num" ${c === "F1" && multi ? 'title="3+ answers: each answer weighted by how common it is; see Macro F1"' : ""}>${c === metric ? `<u>${esc(lbLabel(c))}</u>` : esc(lbLabel(c))}</th>`).join("")}<th class="num">Time (s)</th></tr></thead>
    <tbody>${lb.map((r, i) => `<tr class="${i === 0 && !running ? "winner" : ""}">
      <td>${i === 0 ? "🏆" : i + 1}</td><td>${esc(r.Model)}</td>
      ${cols.map((c) => c === metric
        ? `<td class="num bar-cell"><div class="bar" style="width:${width(r[c])}%"></div><span><b>${fmt(r[c])}</b></span></td>`
        : `<td class="num">${fmt(r[c])}</td>`).join("")}
      <td class="num">${fmt(r["TT (Sec)"])}</td></tr>`).join("")}</tbody></table></div>
    <div class="small muted" style="margin-top:8px">${esc(S.options.result_help.leaderboard)}</div>`;
}

const PLOT_HELP = [
  [/feature/i, "Which columns the model relied on most. Text columns appear split by value (e.g. contract_two-year)."],
  [/confusion/i, "Right vs wrong answers per class. The diagonal is correct. 0, 1, 2… are your labels in alphabetical order."],
  [/precision recall|^pr/i, "Catch rate vs alarm accuracy at every cut-off. Higher curve is better."],
  [/auc|roc/i, "Catching cases vs false alarms. The further the curve bulges to the top-left, the better."],
  [/threshold/i, "How the scores change if you move the yes/no cut-off."],
  [/class report/i, "Precision, recall and F1 per class."],
  [/calibration/i, "Can you trust the confidence numbers? Closer to the diagonal is better."],
  [/learning/i, "Would more data help? If the lines are still rising, yes."],
  [/boundary/i, "How the model separates the classes in 2-D."],
  [/residual/i, "Mistakes vs predictions. A random cloud around 0 is good; a pattern means something is missed."],
  [/prediction error/i, "Each dot is a house/row: actual vs predicted. Closer to the diagonal is better."],
  [/cook/i, "Unusual rows that pull the model a lot — possible data errors."],
];
const plotHelp = (name) => (PLOT_HELP.find(([re]) => re.test(name)) || [null, ""])[1];

// beatsSeason: the forecast beat "repeat the last season" on the exam itself (the verdict's comparison)
function scoreExplain(task, key, v, posLabel, beatsSeason = false) {
  if (v == null) return "";
  const P = (x) => pct(x, 0);
  const map = {
    accuracy: `${P(v)} of predictions were right.`,
    precision: `When it predicts “${posLabel}”, it is right ${P(v)} of the time.`,
    recall: `It catches ${P(v)} of the real “${posLabel}” cases.`,
    f1: posLabel === "each class" ? "Balance of catch rate and alarm accuracy, averaged over the answers weighted by how common each is." : `Balance of catch rate and alarm accuracy for “${posLabel}”.`,
    f1_macro: "Like F1, but every answer counts the same, also the rare ones.",
    auc: `${v >= 0.9 ? "Excellent" : v >= 0.8 ? "Good" : v >= 0.7 ? "Fair" : "Weak"} at ranking “${posLabel}” above the rest (0.5 = coin flip).`,
    mae: `On average the prediction is off by ${fmt(v)}.`,
    rmse: `Typical miss, counting big misses more: ${fmt(v)}.`,
    r2: `Explains ${P(Math.max(v, 0))} of the ups and downs.`,
    mape: `Off by about ${P(v)} of the true value on average.`,
    // MASE divides by a ONE-step seasonal guess inside the history, an easier bar than forecasting many steps ahead:
    // above 1 can go with beating "repeat the last season" on the exam, so say which comparison is the fair one
    mase: v < 1 ? `On average per series, ${P(1 - v)} smaller misses than “repeat the value from one season earlier” made in that series' own history.`
      : beatsSeason ? "Above 1 = bigger misses than a one-step-ahead seasonal guess inside the history. For the forecast over several steps, the comparison above is the fair one."
      : "Not better than repeating the value from one season earlier did in the history (1.0).",
    rmsle: "Miss on a log scale: being 10% off counts about the same for small and big values (0 = perfect).",
    coverage: `${P(v)} of the real values fell inside the 80% range (close to 80% = honest range).`,
  };
  return map[key] || "";
}

async function renderResults(job) {
  const r = (await api(`/api/jobs/${job.job_id}/results`));
  const ts = r.test_scores || {}, sm = r.summary || {}, help = S.options.result_help;
  const task = job.task, target = job.target;
  const sample = r.test_predictions_sample || [];
  const labels = [...new Set(sample.map((x) => String(x.actual)))].sort();
  const binary = sm.positive_label != null || labels.length === 2;
  const posLabel = sm.positive_label ?? (labels.length === 2 ? labels[1] : "each class");
  const mainKey = { F1: "f1", "Macro F1": "f1_macro", Accuracy: "accuracy", AUC: "auc", Recall: "recall", "Prec.": "precision", MAE: "mae", RMSE: "rmse", R2: "r2", MAPE: "mape" }[job.sort_metric];

  let verdict;
  if (r.test_locked) {
    verdict = `<div class="callout info">🔒 <b>Exam score hidden.</b> Training (CV) score: <b>${esc(job.sort_metric)} ${fmt(r.cv_score)}</b>. ${esc(help.exam_lock)}
      <div style="margin-top:8px"><button class="btn btn-sm" id="unlock">This is my final run: show the exam score</button> <a class="btn btn-sm" href="#/compare">Compare runs</a></div></div>`;
  } else if (task === "forecast") {
    const bm = sm.baseline_mae;
    verdict = `Over the last <b>${(sm.forecast || {}).horizon ?? ""}</b> steps, which the models never saw, the forecast of <b>${esc(target)}</b> was off by <b>${fmt(ts.mae)}</b> on average${ts.mape != null ? ` (about <b>${pct(ts.mape, 0)}</b>)` : ""}.`;
    if (bm) verdict += ` Simply repeating the last season would have been off by <b>${fmt(bm)}</b>${ts.mae < bm ? `, so the model is <b>${pct(1 - ts.mae / bm, 0)}</b> better.` : `. <span style="color:var(--warn)">The model did not beat that; the series may be mostly noise or too short.</span>`}`;
    if (ts.coverage != null) verdict += ` The 80% range caught <b>${pct(ts.coverage, 0)}</b> of the real values.`;
  } else if (task === "classification") {
    verdict = `On <b>${sample.length >= 50 ? "rows it had never seen" : "the test rows"}</b>, the model was right <b>${pct(ts.accuracy, 0)}</b> of the time.`;
    if (binary) verdict += ` It caught <b>${pct(ts.recall, 0)}</b> of the real “${esc(posLabel)}” cases, and when it said “${esc(posLabel)}” it was right <b>${pct(ts.precision, 0)}</b> of the time.`;
    const base = sm.majority_baseline_accuracy;
    if (base != null && ts.accuracy != null && ts.accuracy <= base + 0.01) verdict += `<div class="callout warn"><b>Ignore accuracy here.</b> ${binary && sm.positive_rate != null ? `Only ${pct(sm.positive_rate, 2)} of rows are “${esc(posLabel)}”, so a` : "A"} model that always gives the most common answer would score <b>${pct(base, 1)}</b> accuracy without learning anything. Judge this model by Recall, Precision and F1.</div>`;
    if (binary && ts.precision != null && ts.precision < 0.2 && ts.recall > 0.5) verdict += `<div class="callout warn">Most alarms are false: only ${pct(ts.precision, 0)} of the rows it flags as “${esc(posLabel)}” really are. This often happens with <b>Remove common rows</b> balancing or Recall as the score. Try F1 as the score with balancing off.</div>`;
    const jp = S.jobParams || {}, alreadyTried = (jp.preprocess || {}).fix_imbalance && ["Recall", "F1"].includes(job.sort_metric);
    if (ts.recall != null && ts.recall < 0.5 && binary && !alreadyTried) verdict += `<div class="callout warn">It misses more than half of the “${esc(posLabel)}” cases. If catching them matters, try <b>Recall</b> or <b>F1</b> as the score and turn on <b>Balance rare classes</b>.</div>`;
  } else {
    verdict = `On rows it had never seen, predictions of <b>${esc(target)}</b> were off by <b>${fmt(ts.mae)}</b> on average (about <b>${pct(ts.mape, 0)}</b> of the true value). The model explains <b>${pct(Math.max(ts.r2, 0), 0)}</b> of the ups and downs.`;
    if (ts.r2 != null && ts.r2 < 0.3) verdict += `<div class="callout warn">That's weak. The columns may not contain enough information to predict ${esc(target)}, or important columns are missing.</div>`;
  }

  if (!r.test_locked && r.exam_views > 3) verdict += `<div class="callout warn small">${esc(help.exam_views.replace("{n}", r.exam_views))} Next time, tick “Hide the exam score” before training.</div>`;
  const ci = sm.test_ci || {};
  const cards = Object.entries(ts).map(([k, v]) => `
    <div class="score ${k === mainKey ? "main" : ""}">
      <div class="label">${esc(k === "f1" && !binary ? "f1 (weighted)" : k === "f1_macro" ? "macro f1" : k)}${k === mainKey ? " · chosen score" : ""}</div>
      <div class="value">${k === "mape" ? pct(v, 1) : fmt(v)}</div>
      ${ci[k] ? `<div class="small muted" title="95% confidence range: the exam re-scored many times on random re-samples of ${esc(sm.test_ci_method || "single rows")}">likely ${fmt(ci[k][0])} – ${fmt(ci[k][1])}${sm.exam_small ? " · <b>exam too small to trust</b>" : ""}</div>` : ""}
      <div class="explain">${esc(scoreExplain(task, k, v, posLabel, task === "forecast" && sm.baseline_mae != null && ts.mae < sm.baseline_mae))}</div>
    </div>`).join("");

  const dc = sm.data_checks || {};
  let checks = "";
  if ((dc.suspicious_columns || []).length) {
    const dropped = (dc.dropped_columns || []).length;
    checks += `<div class="callout bad"><b>⚠ Possible leak:</b> ${dc.suspicious_columns.map((c) => { const x = (dc.leakage || []).find((l) => l.column === c); return `<b>${esc(c)}</b>${x ? ` (${x.metric} ${fmt(x.score)})` : ""}`; }).join(", ")}
      ${dropped ? "were removed before training." : `predict${dc.suspicious_columns.length === 1 ? "s" : ""} the answer almost perfectly on ${dc.suspicious_columns.length === 1 ? "its" : "their"} own. ${esc(help.leakage)} <b>Until then, don't trust these scores.</b>`}<div class="small" style="margin-top:4px">${esc(help.leak_limits)} <a href="#/help/510-data-report-and-leak-warning">Learn more</a></div></div>`;
  } else if (task !== "forecast" && (dc.leakage || []).length) {   // ML-7: "no flag" is not "no leak"
    checks += `<div class="callout info small">✔ No single column gives the answer away. ${esc(help.leak_limits)} <a href="#/help/510-data-report-and-leak-warning">Learn more</a></div>`;
  }
  (dc.split_notes || []).forEach((n) => (checks += `<div class="callout info">ℹ️ ${esc(n)}</div>`));
  // ML-1: no better than guessing (training rows: shown even while the exam is hidden; exam: after unlock)
  (sm.skill_warnings || []).forEach((w) => (checks += `<div class="callout bad"><b>⚠ No real skill:</b> ${esc(w)}</div>`));
  (sm.exam_warnings || []).forEach((w) => (checks += `<div class="callout bad">⚠ ${esc(w)}</div>`));
  (sm.warnings || []).forEach((w) => (checks += `<div class="callout warn">⏱ ${esc(w)}</div>`));
  if ((sm.test_drift || []).length) {
    checks += `<div class="callout warn"><b>The exam rows look different from the training rows:</b><ul>${sm.test_drift.map((n) => `<li>${esc(n)}</li>`).join("")}</ul>
      <div class="small muted">${esc(help.drift)}</div></div>`;
  }
  const th = sm.threshold;
  if (th && sm.threshold_used != null) {
    const d50 = sm.test_scores_at_50pct;
    checks += `<div class="callout info">🎚 <b>Yes/no cut-off: ${pct(sm.threshold_used, 0)}</b> (${esc(th.source)}${th.metric ? `, judged by ${esc(th.metric)}` : ""}). The model says “${esc(posLabel)}” when it is at least ${pct(sm.threshold_used, 0)} sure.
      ${th.good_range && sm.threshold_used !== 0.5 ? `<br>Cut-offs from ${pct(th.good_range[0], 0)} to ${pct(th.good_range[1], 0)} scored almost the same${th.gain_share != null ? `, and a cut-off chosen on half of the training rows beat 50% on the other half in ${pct(th.gain_share, 0)} of tries` : ""}.` : ""}
      ${d50 ? `<br>With the usual 50% cut-off the exam would have shown precision ${pct(d50.precision, 0)}, recall ${pct(d50.recall, 0)}, F1 ${fmt(d50.f1)} — now precision ${pct(ts.precision, 0)}, recall ${pct(ts.recall, 0)}, F1 ${fmt(ts.f1)}.` : ""}
      <div class="small muted">${esc(help.threshold)}</div></div>`;
  }

  const stages = sm.stages || {};
  const stageRows = ["compare", "tune", "ensemble"].filter((s) => stages[s]).map((s) => {
    const name = { compare: "Best model before tuning", tune: "After fine-tuning", ensemble: "After team-up" }[s];
    return `<tr><td>${name}</td><td class="num">${fmt(stages[s][job.sort_metric])}</td></tr>`;
  }).join("");

  const P = (v) => (v == null ? "–" : pct(v, 0));
  const fairness = (sm.fairness || []).map((f) => {
    const g = f.groups[0] || {};
    const cols = g.mae != null ? [["Rows", "rows"], ["Average miss", "mae", fmt], ["Average actual", "average_actual", fmt]]
      : g.selection_rate != null ? [["Rows", "rows"], [`Actually “${posLabel}”`, "actual_rate", P], [`Flagged “${posLabel}”`, "selection_rate", P], ["Real cases caught", "recall", P], ["Right when flagged", "precision", P]]
      : [["Rows", "rows"], ["Accuracy", "accuracy", P]];
    return `<h3 style="margin:12px 0 6px">${esc(f.column)}</h3>
      ${f.warnings.map((w) => `<div class="callout warn small">⚖ ${esc(w)}</div>`).join("")}
      <div class="table-wrap"><table><thead><tr><th>Group</th>${cols.map(([l]) => `<th class="num">${esc(l)}</th>`).join("")}</tr></thead><tbody>
      ${f.groups.map((x) => `<tr class="${x.enough_rows ? "" : "muted"}"><td>${esc(x.group)}${x.enough_rows ? "" : " <span class='tag'>too few rows</span>"}</td>${cols.map(([, k, fm]) => `<td class="num">${fm ? fm(x[k]) : esc(x[k])}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
  }).join("");

  const tuning = (sm.tuning || []).length > 1 ? `<div class="table-wrap" style="margin-top:10px"><table><thead><tr><th>Fine-tuned</th><th class="num">Before</th><th class="num">After</th><th>Kept</th></tr></thead><tbody>
    ${sm.tuning.map((t) => `<tr><td>${esc(t.name)}${sm.winner && t.id === sm.winner.id ? " 🏆" : ""}</td><td class="num">${fmt(t.before)}</td><td class="num">${t.after == null ? "–" : fmt(t.after)}</td>
      <td>${t.skipped ? `<span class="muted small">skipped: ${esc(t.skipped)}</span>` : esc(t.kept)}</td></tr>`).join("")}</tbody></table></div>
    <div class="small muted" style="margin-top:6px">${esc(help.tuning)}</div>` : "";

  const best = r.best_model || {};
  const paramsRows = Object.entries(best.params || {}).filter(([, v]) => v !== null).map(([k, v]) => `<tr><td>${esc(k)}</td><td class="mono">${esc(v)}</td></tr>`).join("");

  const predTable = sample.length ? `<div class="table-wrap" style="max-height:300px"><table>
    <thead><tr><th>#</th><th>Actual</th><th>Predicted</th>${sample[0].confidence != null ? "<th class='num'>Confidence</th>" : ""}<th>${task === "classification" ? "Correct?" : "Miss by"}</th></tr></thead>
    <tbody>${sample.slice(0, 30).map((x, i) => `<tr><td>${i + 1}</td><td>${esc(fmt(x.actual))}</td><td>${esc(fmt(x.predicted))}</td>
      ${x.confidence != null ? `<td class="num">${pct(x.confidence, 0)}</td>` : ""}
      <td>${task === "classification" ? (String(x.actual) === String(x.predicted) ? "✅" : "❌") : fmt(Math.abs(x.actual - x.predicted))}</td></tr>`).join("")}</tbody></table></div>` : "";

  $("#results").innerHTML = `
    <div class="card">
      <div class="card-head"><h2>Result</h2><span class="muted small">Final exam on data the model never saw</span></div>
      <div class="verdict">${verdict}</div>
      ${checks}
      ${(sm.notes || []).map((n) => `<div class="callout info">ℹ️ Automatic fix: ${esc(n)}</div>`).join("")}
      <div class="score-cards" style="margin-top:14px">${cards}</div>
      <div class="small muted" style="margin-top:10px">${esc(help.test_scores)} ${esc(help.baseline)} ${Object.keys(ci).length ? esc(help.confidence_range) : ""}</div>
    </div>
    <div class="two-col">
      <div class="card">
        <h2>The winning model</h2>
        <div class="kv" style="margin-top:10px">
          <div>Model</div><div><b>${esc(sm.winner ? sm.winner.name : best.model)}</b></div>
          <div>Final form</div><div>${esc(sm.final_model || best.model)}</div>
          <div>Trained on</div><div>${(sm.train_rows || 0).toLocaleString()} rows</div>
          <div>Columns after cleaning</div><div>${sm.features_after_preprocessing ?? "–"}</div>
          <div>Training time</div><div>${sm.train_seconds ? `${sm.train_seconds}s` : "–"}</div>
          ${sm.model_params && sm.winner && sm.model_params[sm.winner.id] ? `<div>Your settings</div><div class="mono">${esc(Object.entries(sm.model_params[sm.winner.id]).map(([k, v]) => `${k}=${v}`).join(", "))}</div>` : ""}
        </div>
        <div style="margin-top:10px"><div class="small muted">Cleaning steps applied</div>${(sm.preprocessing_steps || []).map((s) => `<span class="tag">${esc(s.replace(/_/g, " "))}</span>`).join("")}</div>
        ${paramsRows ? `<details style="margin-top:10px"><summary>Model settings</summary><div class="table-wrap" style="max-height:240px;margin-top:6px"><table>${paramsRows}</table></div></details>` : ""}
      </div>
      <div class="card">
        <h2>How the score improved</h2>
        <p class="small muted">${esc(help.cv_scores)}</p>
        ${stageRows ? `<div class="table-wrap"><table><thead><tr><th>Step</th><th class="num">${esc(job.sort_metric)}</th></tr></thead><tbody>${stageRows}</tbody></table></div>
        <div class="small muted" style="margin-top:6px">If a step didn't help, the better earlier version was kept automatically.</div>` : ""}
        ${tuning}
        <div class="row" style="margin-top:14px">
          ${r.bundle_url ? `<a class="btn" href="${r.bundle_url}" title="model.pkl + schema.json (columns, yes/no cut-off) + params.yaml + how-to">⬇ Download model (.zip)</a>` : ""}
          ${r.model_url ? `<a class="btn btn-sm" href="${r.model_url}" title="The model file alone predicts with a 50% cut-off">.pkl only</a>` : ""}
          <a class="btn" href="${r.params_url}" target="_blank">⬇ params.yaml</a>
        </div>
      </div>
    </div>
    ${r.plots.length ? `<div class="card"><h2>Charts</h2><p class="intro small">Click a chart to enlarge it.</p><div class="plots">${r.plots.map((p) => `
      <div class="plot"><div class="cap">${esc(p.name)}</div><div class="cap-help">${esc(plotHelp(p.name))}</div>
      <img src="${p.url.split("/").map(encodeURIComponent).join("/").replace(/%3A/g, ":")}" alt="${esc(p.name)}" loading="lazy" data-zoom></div>`).join("")}</div></div>` : ""}
    ${fairness ? `<div class="card"><h2>Fairness: exam scores per group</h2><p class="intro small">${esc(help.fairness)}</p>${fairness}</div>` : ""}
    ${r.test_locked ? "" : `<div class="card"><h2>Examples from the final exam</h2><p class="intro small">The first rows of the test data: what really happened vs what the model said.</p>${predTable}</div>`}
    ${r.test_locked ? "" : `<div class="card"><details id="exam-log-box"><summary>Exam details (per-answer report, fairness lines)</summary><pre class="log" id="exam-log"></pre></details></div>`}
    <div class="card" id="predict-card">
      <h2>Use the model on new data</h2>
      <p class="intro small">${task === "forecast" ? `Upload the history (same columns as the training file, ideally up to today). You get the next ${(sm.forecast || {}).horizon ?? ""} steps for every series with an 80% range.${(sm.forecast || {}).covariates && sm.forecast.covariates.length ? ` This model uses ${esc(sm.forecast.covariates.join(", "))}: add the future rows with those filled in and “${esc(target)}” empty.` : ""}` : `Upload a CSV or Excel (.xlsx) file with the same columns as your training file. The “${esc(target)}” column is not needed. You get a prediction for every row.`}</p>
      <div class="row"><input type="file" id="pred-file" accept=".csv,.xlsx">
        ${task === "forecast" ? "" : `<label class="small"><input type="checkbox" id="pred-explain"> Explain each prediction (slower)</label>`}
        <button class="btn btn-primary" id="pred-btn">Predict</button></div>
      <div id="pred-out" style="margin-top:12px"></div>
    </div>`;
  document.querySelectorAll("[data-zoom]").forEach((img) => (img.onclick = () => { $("#lightbox-img").src = img.src; $("#lightbox").classList.remove("hidden"); }));
  $("#pred-btn").onclick = () => predict(job.job_id);
  const rp = r.reproduction;
  if (rp) $("#results").insertAdjacentHTML("afterbegin", `<div class="callout ${rp.scores_match ? "good" : "warn"}">⟲ Reproduction of <a href="#/job/${esc(rp.of)}">${esc(rp.of)}</a>:
    ${rp.scores_match ? "<b>identical scores</b>." : `scores differ: ${esc(JSON.stringify(rp.differences))}.`}
    Same data ${rp.same_data ? "✔" : "✘"} · same code ${rp.same_code ? "✔" : "✘"} · same library versions ${rp.same_versions ? "✔" : "✘"}</div>`);
  if (r.manifest) $("#results").insertAdjacentHTML("beforeend", `<div class="card"><details><summary>Run record (to reproduce it later)</summary>
    <div class="kv small" style="margin-top:8px"><div>Data fingerprint</div><div class="mono">${esc(r.manifest.data.sha256.slice(0, 16))}… (${(r.manifest.data.bytes / 1e6).toFixed(1)} MB)</div>
    <div>Code fingerprint</div><div class="mono">${esc(r.manifest.code_sha256.slice(0, 16))}…</div>
    <div>Libraries</div><div class="mono">${esc(Object.entries(r.manifest.versions).map(([k, v]) => `${k} ${v}`).join(", "))}</div></div></details></div>`);
  const eb = $("#exam-log-box");   // kept out of the technical log so a hidden exam stays hidden (EXAM-1)
  if (eb) eb.addEventListener("toggle", async () => {
    if (eb.open && !$("#exam-log").textContent) {
      try { $("#exam-log").textContent = await api(`/api/jobs/${job.job_id}/exam-log`) || "(none)"; } catch (e) { $("#exam-log").textContent = errText(e); }
    }
  });
  const ul = $("#unlock");
  if (ul) ul.onclick = async () => {
    if (!confirm("Show the exam score for this run? Do this once, for the run you have chosen.")) return;
    try { await api(`/api/jobs/${job.job_id}/unlock-test`, { method: "POST" }); renderResults(job); refreshRuns(); } catch (e) { toast(errText(e)); }
  };
}

async function predict(jobId) {
  const f = $("#pred-file").files[0], out = $("#pred-out");
  if (!f) { toast("Choose a CSV or Excel file first"); return; }
  out.innerHTML = `<span class="spinner"></span> Predicting…`;
  const fd = new FormData();
  fd.append("file", f);
  try {
    const explain = !!($("#pred-explain") && $("#pred-explain").checked);
    const r = await api(`/api/jobs/${jobId}/predict${explain ? "?explain=true" : ""}`, { method: "POST", body: fd });
    const rows = r.predictions.slice(0, 25), cols = Object.keys(rows[0] || {});
    const notes = r.notes || [];
    out.innerHTML = `${notes.length ? `<div class="callout warn" style="margin-bottom:8px"><b>Please check:</b><ul>${notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul></div>` : ""}
      <div class="row" style="margin-bottom:8px"><b>${r.rows} predictions</b><a class="btn btn-sm" href="${r.download_url}">⬇ Download CSV</a></div>
      ${explain ? `<div class="small muted" style="margin-bottom:6px">${esc(S.options.result_help.reasons)}
        <b>${esc(r.reason_method === "shap" ? S.options.result_help.reasons_exact : S.options.result_help.reasons_approx)}</b></div>` : ""}
      <div class="table-wrap" style="max-height:340px"><table><thead><tr>${cols.map((c) => `<th>${c.startsWith("prediction") ? `<b>${esc(c)}</b>` : esc(c)}</th>`).join("")}</tr></thead>
      <tbody>${rows.map((row) => `<tr>${cols.map((c) => `<td>${c.startsWith("prediction") ? `<b>${esc(fmt(row[c]))}</b>` : esc(fmt(row[c]))}</td>`).join("")}</tr>`).join("")}</tbody></table></div>
      <div class="small muted" style="margin-top:6px"><b>prediction_label</b> = the answer${rows[0] && rows[0].prediction_score != null ? ", <b>prediction_score</b> = how sure the model is (0–1)" : ""}.</div>`;
  } catch (e) { out.innerHTML = `<div class="callout bad">${esc(errText(e))}</div>`; }
}

// Reproduce / Put in use buttons on the run page (delegated: the header is re-rendered while polling)
document.addEventListener("click", async (e) => {
  const id = location.hash.split("/")[2];
  if (e.target.id === "reproduce") {
    try { const j = await api(`/api/jobs/${id}/reproduce`, { method: "POST" }); location.hash = `#/job/${j.job_id}`; }
    catch (err) { toast(errText(err)); }
  }
  if (e.target.id === "promote") {
    const name = prompt("Name for this model in use (lowercase, e.g. churn). Apps call /api/models/<name>/predict-rows; "
      + "putting a new run in use under the same name replaces it (the old one is kept).");
    if (!name) return;
    const note = prompt("Short note for this version (optional), e.g. 'retrained on March data'") || null;
    try { await api(`/api/registry/${encodeURIComponent(name)}/promote`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ job_id: id, note }) });
      location.hash = `#/registry/${encodeURIComponent(name)}`; }
    catch (err) { toast(errText(err)); }
  }
});
