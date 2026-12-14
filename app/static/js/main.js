// Router and start-up.
// Plain script (no modules, no build): shares globals with the other files, loaded in order by index.html.

// ---------------------------------------------------------------- router
async function route() {
  const h = location.hash || "#/new";
  const parts = h.split("/");
  if (parts[1] === "job" && parts[2]) await renderJob(parts[2]);
  else if (parts[1] === "new" && parts[2] === "from" && parts[3]) await renderNew({ jobId: parts[3] });
  else if (parts[1] === "compare") await renderCompare((parts[2] || "").split(",").filter(Boolean));
  else if (parts[1] === "registry") await renderRegistry(decodeURIComponent(parts[2] || ""));
  else if (parts[1] === "help") await renderHelp(parts[2]);
  else await renderNew();
  refreshRuns();
}

(async function init() {
  S.options = await api("/api/options");
  try {   // who is logged in (only shown when login is switched on)
    S.me = await api("/api/me");
    const el = $("#me");
    if (el && S.me.auth_enabled) el.innerHTML = `${esc(S.me.name)} <span class="tag">${esc(S.me.role)}</span> <a href="#" id="logout" class="small">log out</a>`;
    const lo = $("#logout");
    if (lo) lo.onclick = (e) => { e.preventDefault(); document.cookie = "automl_token=; path=/; max-age=0"; location.reload(); };
  } catch { /* older server */ }
  // a section's tasks apply to all its fields (forecast hides the PyCaret sections and vice versa)
  S.options.sections.forEach((sec) => sec.tasks && sec.fields.forEach((f) => (f.tasks ||= sec.tasks)));
  window.addEventListener("hashchange", route);
  await route();
  setInterval(refreshRuns, 5000);
})();
