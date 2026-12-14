// Help page: renders docs/HELP.md (one source for the repo and the UI) with a small Markdown converter.
// Plain script (no modules, no build): shares globals with the other files, loaded in order by index.html.

// GitHub-style heading ids, so the guide's own links (#5-every-option-explained) work in both places
const helpSlug = (t) => t.toLowerCase().replace(/<[^>]+>/g, "").replace(/[^\p{L}\p{N} _-]/gu, "").trim().replace(/ /g, "-");

function helpInline(text) {
  let h = esc(text);
  const codes = [];
  h = h.replace(/`([^`]+)`/g, (_, c) => { codes.push(c); return `\u0000${codes.length - 1}\u0000`; });   // protect code
  h = h.replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>").replace(/(^|[^*])\*([^*\s][^*]*)\*/g, "$1<i>$2</i>");
  h = h.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (_, label, url) => {
    if (url.startsWith("#")) return `<a href="#" data-anchor="${url.slice(1)}">${label}</a>`;
    if (/^https?:/.test(url)) return `<a href="${url}" target="_blank" rel="noopener">${label}</a>`;
    return label;   // links to other repo files: plain text in the UI
  });
  return h.replace(/\u0000(\d+)\u0000/g, (_, i) => `<code>${codes[i]}</code>`);
}

function helpMarkdown(md) {
  const lines = md.split("\n"), out = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (line.startsWith("```")) {                                   // code block
      const code = [];
      for (i++; i < lines.length && !lines[i].startsWith("```"); i++) code.push(lines[i]);
      out.push(`<pre class="code-box">${esc(code.join("\n"))}</pre>`);
      i++;
      continue;
    }
    const hm = line.match(/^(#{1,4}) (.*)$/);
    if (hm) {
      const n = hm[1].length, html = helpInline(hm[2]);
      out.push(`<h${n} id="help-${helpSlug(hm[2])}">${html}</h${n}>`);
      i++;
      continue;
    }
    if (line.startsWith("|")) {                                     // table
      const rows = [];
      for (; i < lines.length && lines[i].startsWith("|"); i++) rows.push(lines[i]);
      const cells = (r) => r.replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
      const body = rows.filter((r, k) => k !== 1 || !/^\|[\s:-]+\|/.test(r));
      out.push(`<div class="table-wrap"><table><thead><tr>${cells(body[0]).map((c) => `<th>${helpInline(c)}</th>`).join("")}</tr></thead><tbody>${
        body.slice(1).map((r) => `<tr>${cells(r).map((c) => `<td>${helpInline(c)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`);
      continue;
    }
    if (/^\s*([-*]|\d+\.) /.test(line)) {                       // list (one level; indented lines join the item)
      const ordered = /^\s*\d+\. /.test(line), items = [];
      for (; i < lines.length && (/^\s*([-*]|\d+\.) /.test(lines[i]) || /^\s{2,}\S/.test(lines[i])); i++) {
        if (/^\s*([-*]|\d+\.) /.test(lines[i])) items.push(lines[i].replace(/^\s*([-*]|\d+\.) /, ""));
        else items[items.length - 1] += " " + lines[i].trim();
      }
      out.push(`<${ordered ? "ol" : "ul"}>${items.map((t) => `<li>${helpInline(t)}</li>`).join("")}</${ordered ? "ol" : "ul"}>`);
      continue;
    }
    if (/^---+\s*$/.test(line)) { out.push("<hr>"); i++; continue; }
    if (!line.trim()) { i++; continue; }
    const para = [];
    for (; i < lines.length && lines[i].trim() && !/^(#|\||```|\s*([-*]|\d+\.) |---)/.test(lines[i]); i++) para.push(lines[i]);
    out.push(`<p>${helpInline(para.join(" "))}</p>`);
  }
  return out.join("\n");
}

async function renderHelp(anchor) {
  stopPolling();
  const view = $("#view");
  view.innerHTML = `<div class="card help"><span class="spinner"></span> Loading the guide…</div>`;
  let md;
  try { md = await api("/api/help"); } catch (e) { view.innerHTML = `<div class="callout bad">${esc(errText(e))}</div>`; return; }
  view.innerHTML = `<div class="card help">${helpMarkdown(md)}</div>`;
  const go = (id) => { const el = document.getElementById(`help-${id}`); if (el) el.scrollIntoView({ behavior: "smooth", block: "start" }); };
  view.querySelectorAll("[data-anchor]").forEach((a) => (a.onclick = (e) => { e.preventDefault(); go(a.dataset.anchor); }));
  if (anchor) go(anchor);
}
