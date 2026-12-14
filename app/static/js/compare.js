// Compare runs page.
// Plain script (no modules, no build): shares globals with the other files, loaded in order by index.html.

// ---------------------------------------------------------------- COMPARE view
async function renderCompare(ids) {
  stopPolling();
  const view = $("#view");
  let runs = [];
  try { runs = (await api("/api/jobs")).filter((j) => j.status === "completed"); } catch { /* none */ }
  const chosen = new Set(ids);
  view.innerHTML = `
    <h1>Compare runs</h1>
    <p class="intro">Pick two or more finished runs to see their scores and the settings that differ, side by side.
      Look at the CV score first: the exam (test) score should only be the final check, not the thing you keep optimizing.</p>
    <div class="card"><div class="option-grid">${runs.map((j) => `
      <label class="option ${chosen.has(j.job_id) ? "checked" : ""}"><div class="opt-title"><span><input type="checkbox" data-cmp="${j.job_id}" ${chosen.has(j.job_id) ? "checked" : ""}>${esc(j.name)}</span></div>
      <div class="opt-help">${esc(j.target)} · ${esc(j.task)} · ${timeAgo(j.created_at)}</div></label>`).join("") || `<div class="muted">No finished runs yet.</div>`}</div></div>
    <div id="cmp-out"></div>`;
  view.querySelectorAll("[data-cmp]").forEach((el) => (el.onchange = () => {
    const sel = [...view.querySelectorAll("[data-cmp]:checked")].map((x) => x.dataset.cmp);
    location.hash = `#/compare/${sel.join(",")}`;
  }));
  if (ids.length < 2) { $("#cmp-out").innerHTML = `<div class="muted small">Select at least two runs.</div>`; return; }
  let r;
  try { r = await api(`/api/compare?ids=${ids.map(encodeURIComponent).join(",")}`); } catch (e) { $("#cmp-out").innerHTML = `<div class="callout bad">${esc(errText(e))}</div>`; return; }
  const head = `<tr><th></th>${r.runs.map((x) => `<th><a href="#/job/${x.job_id}">${esc(x.name)}</a></th>`).join("")}</tr>`;
  const row = (label, fn) => `<tr><td>${label}</td>${r.runs.map((x, i) => `<td>${fn(x, i)}</td>`).join("")}</tr>`;
  const sameMetric = new Set(r.runs.map((x) => x.sort_metric)).size === 1;   // runs come sorted by CV score
  const keys = [...new Set(r.runs.flatMap((x) => Object.keys(x.test_scores || {})))];
  const withCi = (x, k) => { const v = (x.test_scores || {})[k], c = (x.test_ci || {})[k]; return v == null ? "–" : `<b>${fmt(v)}</b>${c ? `<div class="small muted">${fmt(c[0])} – ${fmt(c[1])}</div>` : ""}`; };
  const tasks = new Set(r.runs.map((x) => `${x.task}/${x.target}`));
  $("#cmp-out").innerHTML = `
    ${tasks.size > 1 ? `<div class="callout warn">These runs predict different things (${[...tasks].map(esc).join(", ")}), so their scores can't be compared directly.</div>` : ""}
    <div class="card"><h2>Scores</h2><div class="table-wrap"><table><thead>${head}</thead><tbody>
      ${row("Winning model", (x) => esc(x.winner || x.final_model || "–"))}
      ${row("CV score (training) · choose by this", (x, i) => `<b>${esc(x.sort_metric)} ${fmt(x.cv_score)}</b>${i === 0 && sameMetric ? ' <span class="tag">best</span>' : ""}`)}
      ${keys.map((k) => row(`Test ${esc(k)}`, (x) => (x.test_locked ? "🔒 hidden" : withCi(x, k)))).join("")}
      ${row("Yes/no cut-off", (x) => (x.threshold == null ? "–" : pct(x.threshold, 0)))}
      ${row("Suspicious columns", (x) => ((x.suspicious_columns || []).length ? `<span style="color:var(--bad)">${x.suspicious_columns.map(esc).join(", ")}</span>` : "none"))}
      ${row("Training time", (x) => (x.train_seconds ? `${x.train_seconds}s` : "–"))}
    </tbody></table></div>
    <div class="small muted" style="margin-top:6px">${esc(S.options.result_help.confidence_range)}</div></div>
    <div class="card"><h2>Settings that differ</h2>${Object.keys(r.settings_that_differ).length ? `<div class="table-wrap"><table><thead>${head}</thead><tbody>
      ${Object.entries(r.settings_that_differ).map(([k, vals]) => row(`<span class="mono">${esc(k)}</span>`, (x) => `<span class="mono">${esc(JSON.stringify(vals[x.job_id]) ?? "–")}</span>`)).join("")}
    </tbody></table></div>` : `<div class="muted">All settings are the same.</div>`}</div>`;
}
