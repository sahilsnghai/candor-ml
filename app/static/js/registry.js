// "Models in use" page: named models, the version in use, live monitoring, history (ISSUES E-4).
// Plain script (no modules, no build): shares globals with the other files, loaded in order by index.html.

async function renderRegistry(name) {
  stopPolling();
  const view = $("#view");
  let models = [];
  try { models = await api("/api/registry"); } catch (e) { view.innerHTML = `<div class="callout bad">${esc(errText(e))}</div>`; return; }
  view.innerHTML = `<h1>Models in use</h1>
    <p class="intro">A model in use has a stable name and prediction URL. Apps send rows to it, each answer gets a
      <code>prediction_id</code>, and when you later send back what really happened, this page shows how the model does in real life.
      Put a run in use from its results page (⭐ Put in use).</p>
    <div class="card">${models.length ? `<div class="table-wrap"><table><thead><tr><th>Name</th><th>In use</th><th>Run</th><th class="num">Predictions</th><th>Since</th></tr></thead><tbody>
      ${models.map((m) => `<tr><td><a href="#/registry/${encodeURIComponent(m.name)}"><b>${esc(m.name)}</b></a></td>
        <td>${m.production ? `v${m.production.version}` : '<span class="muted">retired</span>'}</td>
        <td>${m.production ? `<a href="#/job/${esc(m.production.job_id)}">${esc(m.production.job_id)}</a>` : "–"}</td>
        <td class="num">${m.predictions.toLocaleString()}</td><td>${m.production ? timeAgo(m.production.promoted_at) : "–"}</td></tr>`).join("")}
      </tbody></table></div>` : `<div class="muted">Nothing in use yet.</div>`}</div>
    <div id="reg-detail"></div>`;
  const m = models.find((x) => x.name === name);
  if (!m) return;
  const box = $("#reg-detail");
  let mon = null;
  if (m.production) { try { mon = await api(`/api/models/${encodeURIComponent(name)}/monitor`); } catch { /* none yet */ } }
  const live = (mon && mon.live) || {}, exam = (mon && mon.exam) || {};
  const keys = ["accuracy", "precision", "recall", "mae"].filter((k) => live[k] != null || exam[k] != null);
  const url = `${location.origin}/api/models/${name}/predict-rows`;
  // only the owner of the name (who put it in use first) or an admin may change it
  const mine = !S.me || !S.me.auth_enabled || S.me.role === "admin" || S.me.name === m.owner;
  box.innerHTML = `<div class="card"><div class="card-head"><h2>${esc(name)}</h2>
      ${m.production && mine ? `<button class="btn btn-sm" id="retire">Stop using</button>` : ""}</div>
    <div class="small muted">Owner: <b>${esc(m.owner || "–")}</b>. Only the owner or an admin can put new versions in use, stop it, or send real outcomes.</div>
    ${(mon && mon.warnings || []).map((w) => `<div class="callout warn small">${esc(w)}</div>`).join("")}
    ${m.production ? `<div class="kv" style="margin:10px 0"><div>In use</div><div>v${m.production.version} · <a href="#/job/${esc(m.production.job_id)}">${esc(m.production.job_id)}</a> · by ${esc(m.production.promoted_by)} ${timeAgo(m.production.promoted_at)}</div>
      <div>Predictions (30 days)</div><div>${mon ? mon.predictions.toLocaleString() : 0}</div>
      <div>With a known outcome</div><div>${live.rows_with_outcome || 0}</div></div>` : ""}
    ${keys.length ? `<div class="table-wrap"><table><thead><tr><th></th>${keys.map((k) => `<th class="num">${esc(k)}</th>`).join("")}</tr></thead><tbody>
      <tr><td>Exam (before use)</td>${keys.map((k) => `<td class="num">${fmt(exam[k])}</td>`).join("")}</tr>
      <tr><td>Real life</td>${keys.map((k) => `<td class="num"><b>${fmt(live[k])}</b></td>`).join("")}</tr></tbody></table></div>` : ""}
    ${mon && mon.daily.length ? `<h3 style="margin-top:14px">Per day</h3><div class="table-wrap" style="max-height:260px"><table><thead><tr>${Object.keys(mon.daily[0]).map((k) => `<th>${esc(k.replace(/_/g, " "))}</th>`).join("")}</tr></thead>
      <tbody>${mon.daily.map((d) => `<tr>${Object.values(d).map((v) => `<td>${esc(typeof v === "number" ? fmt(v) : v)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>` : ""}
    <details style="margin-top:12px"><summary>Call it from your app</summary><pre class="code-box">curl -X POST ${esc(url)} \\
  -H "Content-Type: application/json" -H "X-API-Key: $TOKEN" \\
  -d '{"rows": [{...one row of columns...}]}'

# later, what really happened (for monitoring). Your app needs the feedback key (below):
curl -X POST ${esc(location.origin)}/api/models/${esc(name)}/feedback \\
  -H "Content-Type: application/json" -H "X-API-Key: $TOKEN" -H "X-Feedback-Key: $FEEDBACK_KEY" \\
  -d '{"outcomes": [{"prediction_id": "...", "actual": "yes"}]}'</pre>
      ${mine ? `<div class="small" style="margin:8px 0">Feedback key: ${m.feedback_key ? "<b>set</b>" : "none"}
        <button class="btn btn-sm" id="fbkey">${m.feedback_key ? "Replace key" : "Create key"}</button>
        ${m.feedback_key ? `<button class="btn btn-sm" id="fbrevoke">Revoke key</button>` : ""}
        <span id="fbkey-out"></span></div>` : ""}
      <div class="small muted">For heavy traffic run the separate model server: <code>uv run python -m app.serve --model-server --workers 4</code> (port 8001), then POST to <code>/predict/${esc(name)}</code>.</div></details>
    <h3 style="margin-top:14px">History</h3><div class="table-wrap"><table><thead><tr><th>Version</th><th>Run</th><th>Status</th><th>By</th><th>Note</th><th></th></tr></thead><tbody>
      ${m.versions.map((v) => `<tr><td>v${v.version}</td><td><a href="#/job/${esc(v.job_id)}">${esc(v.job_id)}</a></td><td>${esc(v.status)}</td><td>${esc(v.promoted_by)}</td><td>${esc(v.note || "")}</td>
        <td>${v.status !== "production" && mine ? `<button class="btn btn-sm" data-back="${esc(v.job_id)}">Use this again</button>` : ""}</td></tr>`).join("")}</tbody></table></div></div>`;
  const rt = $("#retire");
  if (rt) rt.onclick = async () => { if (confirm(`Stop using “${name}”? Apps calling it will get an error.`)) { try { await api(`/api/registry/${encodeURIComponent(name)}/retire`, { method: "POST" }); renderRegistry(name); } catch (e) { toast(errText(e)); } } };
  const fk = $("#fbkey");
  if (fk) fk.onclick = async () => {
    try {
      const r = await api(`/api/registry/${encodeURIComponent(name)}/feedback-key`, { method: "POST" });
      $("#fbkey-out").innerHTML = `<div class="callout warn small">Copy it now, it is shown only once: <code>${esc(r.feedback_key)}</code></div>`;
    } catch (e) { toast(errText(e)); }
  };
  const fr = $("#fbrevoke");
  if (fr) fr.onclick = async () => { try { await api(`/api/registry/${encodeURIComponent(name)}/feedback-key`, { method: "DELETE" }); renderRegistry(name); } catch (e) { toast(errText(e)); } };
  box.querySelectorAll("[data-back]").forEach((b) => (b.onclick = async () => {
    try { await api(`/api/registry/${encodeURIComponent(name)}/promote`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ job_id: b.dataset.back, note: "rolled back" }) }); renderRegistry(name); }
    catch (e) { toast(errText(e)); }
  }));
}
