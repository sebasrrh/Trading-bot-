// UI primitives. All data reaches the DOM through textContent / attributes - never
// innerHTML - because ledger contents are untrusted input.

export function h(tag, attrs, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "text") el.textContent = v;
    else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2), v);
    else if (k === "style" && typeof v === "object") Object.assign(el.style, v);
    else el.setAttribute(k, v === true ? "" : String(v));
  }
  for (const c of children.flat(Infinity)) {
    if (c === null || c === undefined || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

export const NA = "N/A";
const isNum = (v) => typeof v === "number" && Number.isFinite(v);

export function fmtNum(v, d = 2) {
  if (!isNum(v)) return NA;
  return v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
}
export function fmtQuote(v, { sign = false } = {}) {
  if (!isNum(v)) return NA;
  const d = Math.abs(v) < 1 ? 4 : 2;
  const s = fmtNum(Math.abs(v), d);
  const pre = v < 0 ? "−" : sign && v > 0 ? "+" : "";
  return `${pre}${s}`;
}
export function fmtPct(v, { sign = false, d = 2 } = {}) {
  if (!isNum(v)) return NA;
  const pre = v < 0 ? "−" : sign && v > 0 ? "+" : "";
  return `${pre}${fmtNum(Math.abs(v), d)}%`;
}
export function fmtPrice(v) { return isNum(v) ? fmtNum(v, 2) : NA; }
export function fmtQty(v) { return isNum(v) ? v.toFixed(5) : NA; }
export function fmtInt(v) { return isNum(v) ? Math.round(v).toLocaleString("en-US") : NA; }

export function fmtTime(ms, { date = true, time = true } = {}) {
  if (!isNum(ms)) return NA;
  const d = new Date(ms);
  const p = (n) => String(n).padStart(2, "0");
  const ds = `${d.getUTCFullYear()}-${p(d.getUTCMonth() + 1)}-${p(d.getUTCDate())}`;
  const ts = `${p(d.getUTCHours())}:${p(d.getUTCMinutes())}`;
  return [date ? ds : "", time ? ts : ""].filter(Boolean).join(" ");
}
export function fmtDur(ms) {
  if (!isNum(ms)) return NA;
  const neg = ms < 0;
  let s = Math.round(Math.abs(ms) / 1000);
  const d = Math.floor(s / 86400); s -= d * 86400;
  const hh = Math.floor(s / 3600); s -= hh * 3600;
  const mm = Math.floor(s / 60); s -= mm * 60;
  let out;
  if (d) out = `${d}d ${hh}h`;
  else if (hh) out = `${hh}h ${mm}m`;
  else if (mm) out = `${mm}m ${s}s`;
  else out = `${s}s`;
  return (neg ? "−" : "") + out;
}
export function fmtAge(ms, now = Date.now()) {
  return isNum(ms) ? `${fmtDur(now - ms)} ago` : NA;
}
export function signClass(v) { return !isNum(v) || v === 0 ? "" : v > 0 ? "up" : "down"; }

// ------------------------------------------------------------------ components
export function status(level, label, title) {
  return h("span", { class: `status ${level || "neutral"}`, title: title || null },
    h("span", { class: "ic", "aria-hidden": "true" }), label);
}

export function pill(cls, text) { return h("span", { class: `pill ${cls}` }, text); }
export function classPill(rc) {
  return pill(rc, { forward: "Forward", test: "Test ledger", historical: "Historical recon." }[rc] || rc);
}

export function panel(title, opts = {}, ...body) {
  return h("section", { class: `panel ${opts.class || ""}`, id: opts.id || null },
    h("div", { class: "panel-h" }, h("h2", {}, title),
      opts.sub ? h("span", { class: "sub" }, opts.sub) : null,
      opts.right ? h("span", { class: "right" }, opts.right) : null),
    h("div", { class: `panel-b ${opts.flush ? "flush" : ""}` }, ...body));
}

export function empty(title, text) {
  return h("div", { class: "empty" }, h("b", {}, title), text || "");
}

export function kpi(label, value, { sub, cls, unit, title } = {}) {
  const na = value === NA || value === null || value === undefined;
  return h("div", { class: "kpi", title: title || null },
    h("div", { class: "l" }, label),
    h("div", { class: `v ${na ? "na" : cls || ""}` }, na ? NA : value, !na && unit ? h("span", { class: "u" }, unit) : null),
    sub ? h("div", { class: "s" }, sub) : null);
}

export function kv(rows) {
  return h("table", { class: "kv" }, h("tbody", {},
    rows.filter(Boolean).map(([k, v, cls]) => h("tr", {}, h("td", {}, k), h("td", { class: cls || "" }, v ?? NA)))));
}

export function banner(level, title, text) {
  return h("div", { class: `banner ${level}`, role: level === "critical" ? "alert" : "note" },
    status(level === "info" ? "neutral" : level, ""), h("div", { class: "txt" }, h("b", {}, title), " ", text));
}

// Sortable, dense table. columns: [{key, label, num, render(row)->Node|string, sort(row)->value, title}]
export function table(columns, rows, { onRow, initialSort, maxRows = 2000, cls = "" } = {}) {
  let sortKey = initialSort ? initialSort[0] : null;
  let dir = initialSort ? initialSort[1] : -1;
  const wrap = h("div", { class: `tbl-wrap ${cls}` });
  const draw = () => {
    const col = columns.find((c) => c.key === sortKey);
    const data = rows.slice();
    if (col) {
      const f = col.sort || ((r) => r[col.key]);
      data.sort((a, b) => {
        const x = f(a), y = f(b);
        if (x === y) return 0;
        if (x === null || x === undefined) return 1;
        if (y === null || y === undefined) return -1;
        return (x < y ? -1 : 1) * dir;
      });
    }
    const thead = h("thead", {}, h("tr", {}, columns.map((c) => h("th", {
      class: `${c.num ? "n" : ""} sortable`, title: c.title || null, scope: "col",
      onclick: () => { if (sortKey === c.key) dir = -dir; else { sortKey = c.key; dir = c.num ? -1 : 1; } draw(); },
    }, c.label, sortKey === c.key ? h("span", { class: "arr" }, dir > 0 ? "▲" : "▼") : null))));
    const tbody = h("tbody", {}, data.slice(0, maxRows).map((r) => h("tr", {
      class: onRow ? "click" : "", tabindex: onRow ? "0" : null,
      onclick: onRow ? () => onRow(r) : null,
      onkeydown: onRow ? (e) => { if (e.key === "Enter") onRow(r); } : null,
    }, columns.map((c) => {
      const v = c.render ? c.render(r) : r[c.key];
      const cell = h("td", { class: `${c.num ? "n" : ""} ${c.cls ? (typeof c.cls === "function" ? c.cls(r) : c.cls) : ""}` });
      cell.append(v instanceof Node ? v : document.createTextNode(v === null || v === undefined ? NA : String(v)));
      return cell;
    }))));
    wrap.replaceChildren(h("table", { class: "t" }, thead, tbody));
    if (data.length > maxRows) wrap.append(h("p", { class: "note", style: { padding: "8px 10px" } }, `Showing ${maxRows} of ${data.length} rows.`));
  };
  draw();
  return wrap;
}

export function seg(options, value, onChange, { disabled = [] } = {}) {
  return h("div", { class: "seg", role: "group" }, options.map(([v, label, title]) => h("button", {
    type: "button", "aria-pressed": String(v === value), disabled: disabled.includes(v), title: title || null,
    onclick: () => onChange(v),
  }, label)));
}
