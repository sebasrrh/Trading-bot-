// Hand-written SVG charts (no library). One y-axis per chart, hairline recessive grid,
// 2px lines, crosshair + tooltip listing every series at the hovered time, keyboard
// stepping with arrow keys, direct end labels for <= 4 series, legend for >= 2.

import { fmtTime, h } from "./ui.js";

const NS = "http://www.w3.org/2000/svg";
function s(tag, attrs = {}, ...kids) {
  const el = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== null && v !== undefined) el.setAttribute(k, String(v));
  for (const c of kids) if (c) el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return el;
}

export function niceTicks(min, max, count = 5) {
  if (!Number.isFinite(min) || !Number.isFinite(max)) return [];
  if (min === max) { const d = Math.abs(min) * 0.05 || 1; min -= d; max += d; }
  const span = max - min;
  const raw = span / Math.max(count, 1);
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((x) => x >= raw) || raw;
  const lo = Math.floor(min / step) * step;
  const hi = Math.ceil(max / step) * step;
  const out = [];
  for (let v = lo; v <= hi + step * 1e-9; v += step) out.push(+v.toFixed(12));
  return out;
}

const HOUR = 3600e3, DAY = 86400e3;
function timeTicks(t0, t1, width) {
  const want = Math.max(2, Math.floor(width / 110));
  const steps = [HOUR, 2 * HOUR, 4 * HOUR, 8 * HOUR, 12 * HOUR, DAY, 2 * DAY, 4 * DAY, 7 * DAY, 14 * DAY, 30 * DAY, 61 * DAY, 91 * DAY, 182 * DAY];
  const step = steps.find((x) => (t1 - t0) / x <= want) || steps[steps.length - 1];
  const out = [];
  let t = Math.ceil(t0 / step) * step;
  if (step >= 30 * DAY) { // month boundaries
    const d = new Date(t0); d.setUTCDate(1); d.setUTCHours(0, 0, 0, 0);
    const months = Math.round(step / (30 * DAY));
    for (let m = new Date(d); m.getTime() <= t1; m.setUTCMonth(m.getUTCMonth() + months)) if (m.getTime() >= t0) out.push(m.getTime());
    return { ticks: out, step };
  }
  for (; t <= t1; t += step) out.push(t);
  return { ticks: out, step };
}
const MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
function timeLabel(t, step) {
  const d = new Date(t);
  if (step < DAY) return `${String(d.getUTCDate()).padStart(2, "0")} ${MON[d.getUTCMonth()]} ${String(d.getUTCHours()).padStart(2, "0")}:00`;
  if (step >= 30 * DAY) return `${MON[d.getUTCMonth()]} ${d.getUTCFullYear()}`;
  return `${String(d.getUTCDate()).padStart(2, "0")} ${MON[d.getUTCMonth()]}`;
}

function nearest(points, t) {
  let lo = 0, hi = points.length - 1;
  if (hi < 0) return -1;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (points[mid][0] < t) lo = mid + 1; else hi = mid; }
  if (lo > 0 && Math.abs(points[lo - 1][0] - t) <= Math.abs(points[lo][0] - t)) lo -= 1;
  return lo;
}

function legend(series, kind = "line") {
  if (series.length < 2) return null;
  return h("div", { class: "legend" }, series.map((sr) => h("span", { class: "key" },
    h("span", { class: `sw ${kind === "bar" ? "box" : ""}`, style: { background: sr.color } }), sr.name)));
}

function responsive(container, draw) {
  let w = 0;
  const run = () => {
    const nw = Math.floor(container.clientWidth);
    if (nw && nw !== w) { w = nw; draw(w); }
  };
  const ro = new ResizeObserver(run);
  ro.observe(container);
  requestAnimationFrame(run);
}

// --------------------------------------------------------------------- time series
// opts: { series:[{name,color,points:[[t,v]],dash?,width?}], height, yFmt(v), tipFmt(v),
//         baseline:{v,label}, markers:[{t,label}], dots:[{t,v,color,label,shape}],
//         endLabels, area:{color} (fill to 0 for the first series), yPad, minY0 }
export function timeChart(opts) {
  const root = h("div", { class: "chart" });
  const series = opts.series.filter((sr) => sr.points && sr.points.length);
  const all = series.flatMap((sr) => sr.points);
  if (!all.length) return root;
  if (opts.legend !== false) root.append(legend(series) || "");
  const box = h("div", { style: { position: "relative" } });
  root.append(box);
  const tip = h("div", { class: "tip", role: "status", "aria-live": "polite" });
  box.append(tip);
  const H = opts.height || 220;
  const yFmt = opts.yFmt || ((v) => v.toFixed(2));
  const tipFmt = opts.tipFmt || yFmt;

  responsive(box, (W) => {
    for (const el of [...box.querySelectorAll("svg")]) el.remove();
    const endLabels = opts.endLabels !== false && series.length > 1 && series.length <= 4;
    const m = { l: 58, r: endLabels ? 104 : 14, t: 8, b: 24 };
    const iw = Math.max(W - m.l - m.r, 40), ih = H - m.t - m.b;
    let t0 = Math.min(...all.map((p) => p[0])), t1 = Math.max(...all.map((p) => p[0]));
    if (opts.xRange) { t0 = opts.xRange[0] ?? t0; t1 = opts.xRange[1] ?? t1; }
    if (t0 === t1) { t0 -= HOUR; t1 += HOUR; }
    const vals = all.map((p) => p[1]).filter(Number.isFinite);
    if (opts.baseline) vals.push(opts.baseline.v);
    if (opts.area || opts.minY0) vals.push(0);
    let y0 = Math.min(...vals), y1 = Math.max(...vals);
    const ticks = niceTicks(y0, y1, Math.max(3, Math.floor(ih / 42)));
    y0 = ticks[0]; y1 = ticks[ticks.length - 1];
    const X = (t) => m.l + ((t - t0) / (t1 - t0)) * iw;
    const Y = (v) => m.t + ih - ((v - y0) / (y1 - y0 || 1)) * ih;
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img", "aria-label": opts.label || "chart" });
    for (const v of ticks) {
      svg.append(s("line", { class: "gridline", x1: m.l, x2: m.l + iw, y1: Y(v), y2: Y(v) }));
      svg.append(s("text", { class: "tick", x: m.l - 8, y: Y(v) + 3.5, "text-anchor": "end" }, yFmt(v)));
    }
    const { ticks: xt, step } = timeTicks(t0, t1, iw);
    for (const t of xt) svg.append(s("text", { class: "tick", x: X(t), y: H - 6, "text-anchor": "middle" }, timeLabel(t, step)));
    svg.append(s("line", { class: "baseline", x1: m.l, x2: m.l + iw, y1: m.t + ih, y2: m.t + ih }));
    if (opts.baseline && opts.baseline.v >= y0 && opts.baseline.v <= y1) {
      svg.append(s("line", { class: "baseline", x1: m.l, x2: m.l + iw, y1: Y(opts.baseline.v), y2: Y(opts.baseline.v) }));
      if (opts.baseline.label) svg.append(s("text", { class: "marker-text", x: m.l + 4, y: Y(opts.baseline.v) - 4 }, opts.baseline.label));
    }
    for (const mk of opts.markers || []) {
      if (mk.t < t0 || mk.t > t1) continue;
      svg.append(s("line", { class: "marker-line", x1: X(mk.t), x2: X(mk.t), y1: m.t, y2: m.t + ih }));
      svg.append(s("text", { class: "marker-text", x: X(mk.t) + 4, y: m.t + 10 }, mk.label));
    }
    const clip = `c${Math.random().toString(36).slice(2)}`;
    svg.append(s("defs", {}, s("clipPath", { id: clip }, s("rect", { x: m.l, y: m.t - 2, width: iw, height: ih + 4 }))));
    const g = s("g", { "clip-path": `url(#${clip})` });
    svg.append(g);
    series.forEach((sr, i) => {
      const pts = sr.points.filter((p) => Number.isFinite(p[1]));
      if (!pts.length) return;
      let d = "";
      pts.forEach((p, j) => {
        const x = X(p[0]).toFixed(1), y = Y(p[1]).toFixed(1);
        if (sr.step && j) d += `H${x}V${y}`; else d += `${j ? "L" : "M"}${x},${y}`;
      });
      if (opts.area && i === 0) {
        const z = Y(Math.max(Math.min(0, y1), y0)).toFixed(1);
        g.append(s("path", { d: `${d}L${X(pts[pts.length - 1][0]).toFixed(1)},${z}L${X(pts[0][0]).toFixed(1)},${z}Z`, fill: opts.area.color || sr.color, "fill-opacity": 0.16, stroke: "none" }));
      }
      g.append(s("path", { d, fill: "none", stroke: sr.color, "stroke-width": sr.width || 2, "stroke-linejoin": "round", "stroke-linecap": "round", "stroke-dasharray": sr.dash || null, opacity: sr.opacity || 1 }));
    });
    for (const dt of opts.dots || []) {
      if (dt.t < t0 || dt.t > t1) continue;
      const x = X(dt.t), y = Y(dt.v);
      const shape = dt.shape === "down"
        ? s("path", { d: `M${x - 7},${y - 9}L${x + 7},${y - 9}L${x},${y + 1}Z`, fill: dt.color, stroke: "var(--surface)", "stroke-width": 2 })
        : dt.shape === "up"
          ? s("path", { d: `M${x - 7},${y + 9}L${x + 7},${y + 9}L${x},${y - 1}Z`, fill: dt.color, stroke: "var(--surface)", "stroke-width": 2 })
          : s("circle", { cx: x, cy: y, r: 4, fill: dt.color, stroke: "var(--surface)", "stroke-width": 2 });
      if (dt.label) shape.append(s("title", {}, dt.label));
      svg.append(shape);
    }
    if (endLabels) {
      const placed = [];
      series.forEach((sr) => {
        const p = [...sr.points].reverse().find((q) => Number.isFinite(q[1]));
        if (!p) return;
        let y = Y(p[1]);
        for (const q of placed) if (Math.abs(q - y) < 12) y = q + (y >= q ? 12 : -12);
        placed.push(y);
        svg.append(s("text", { class: "endlabel", x: m.l + iw + 8, y: y + 3.5 }, sr.name));
      });
    }
    // hover layer
    const xh = s("line", { class: "xh", y1: m.t, y2: m.t + ih, visibility: "hidden" });
    const hdots = series.map((sr) => s("circle", { r: 3.5, fill: sr.color, stroke: "var(--surface)", "stroke-width": 2, visibility: "hidden" }));
    svg.append(xh, ...hdots);
    const hit = s("rect", { x: m.l, y: m.t, width: iw, height: ih, fill: "transparent", tabindex: 0, "aria-label": `${opts.label || "chart"}: use arrow keys to read values` });
    svg.append(hit);
    const ref = series[0].points;
    let cur = -1;
    const show = (t) => {
      xh.setAttribute("x1", X(t)); xh.setAttribute("x2", X(t)); xh.setAttribute("visibility", "visible");
      const rows = [];
      series.forEach((sr, i) => {
        const j = nearest(sr.points, t);
        if (j < 0) return;
        const p = sr.points[j];
        hdots[i].setAttribute("cx", X(p[0])); hdots[i].setAttribute("cy", Y(p[1])); hdots[i].setAttribute("visibility", "visible");
        rows.push(h("div", { class: "tr" }, h("span", { class: "tk", style: { background: sr.color } }), h("b", {}, tipFmt(p[1], sr)), h("span", {}, sr.name)));
      });
      tip.replaceChildren(h("div", { class: "th" }, `${fmtTime(t)} UTC`), ...rows);
      tip.style.display = "block";
      const left = X(t) + 14;
      tip.style.left = `${left + tip.offsetWidth > W ? X(t) - tip.offsetWidth - 14 : left}px`;
      tip.style.top = `${m.t + 6}px`;
    };
    const hide = () => { tip.style.display = "none"; xh.setAttribute("visibility", "hidden"); hdots.forEach((d) => d.setAttribute("visibility", "hidden")); };
    hit.addEventListener("pointermove", (e) => {
      const r = svg.getBoundingClientRect();
      const x = ((e.clientX - r.left) / r.width) * W;
      const t = t0 + ((x - m.l) / iw) * (t1 - t0);
      cur = nearest(ref, t);
      show(ref[cur][0]);
    });
    hit.addEventListener("pointerleave", hide);
    hit.addEventListener("blur", hide);
    hit.addEventListener("keydown", (e) => {
      if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
      e.preventDefault();
      cur = Math.max(0, Math.min(ref.length - 1, (cur < 0 ? ref.length - 1 : cur) + (e.key === "ArrowRight" ? 1 : -1)));
      show(ref[cur][0]);
    });
    box.append(svg);
  });
  return root;
}

// --------------------------------------------------------------------- bars over time
// opts: { bars:[[t,v]], height, yFmt, tipFmt, label, period:'day'|'week', pos, neg }
export function barChart(opts) {
  const root = h("div", { class: "chart" });
  const bars = opts.bars || [];
  if (!bars.length) return root;
  root.append(h("div", { class: "legend" },
    h("span", { class: "key" }, h("span", { class: "sw box", style: { background: opts.pos || "var(--pos)" } }), opts.posLabel || "Gain"),
    h("span", { class: "key" }, h("span", { class: "sw box", style: { background: opts.neg || "var(--neg)" } }), opts.negLabel || "Loss")));
  const box = h("div", { style: { position: "relative" } });
  const tip = h("div", { class: "tip", role: "status" });
  box.append(tip);
  root.append(box);
  const H = opts.height || 180;
  const yFmt = opts.yFmt || ((v) => v.toFixed(2));
  responsive(box, (W) => {
    for (const el of [...box.querySelectorAll("svg")]) el.remove();
    const m = { l: 58, r: 14, t: 8, b: 24 };
    const iw = Math.max(W - m.l - m.r, 40), ih = H - m.t - m.b;
    const vals = bars.map((b) => b[1]);
    const ticks = niceTicks(Math.min(0, ...vals), Math.max(0, ...vals), 4);
    const y0 = ticks[0], y1 = ticks[ticks.length - 1];
    const Y = (v) => m.t + ih - ((v - y0) / (y1 - y0 || 1)) * ih;
    const n = bars.length;
    const band = iw / n;
    const bw = Math.max(Math.min(band - 2, 28), 1);
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img", "aria-label": opts.label || "bar chart" });
    for (const v of ticks) {
      svg.append(s("line", { class: "gridline", x1: m.l, x2: m.l + iw, y1: Y(v), y2: Y(v) }));
      svg.append(s("text", { class: "tick", x: m.l - 8, y: Y(v) + 3.5, "text-anchor": "end" }, yFmt(v)));
    }
    const every = Math.max(1, Math.ceil(n / Math.max(2, Math.floor(iw / 80))));
    bars.forEach((b, i) => {
      const x = m.l + i * band + (band - bw) / 2;
      const top = Y(Math.max(b[1], 0)), bot = Y(Math.min(b[1], 0));
      const hgt = Math.max(bot - top, b[1] === 0 ? 0 : 1);
      const r = s("rect", { x, y: top, width: bw, height: hgt, rx: Math.min(2, bw / 3), fill: b[1] >= 0 ? (opts.pos || "var(--pos)") : (opts.neg || "var(--neg)") });
      const hitr = s("rect", { x: m.l + i * band, y: m.t, width: band, height: ih, fill: "transparent", tabindex: -1 });
      const label = opts.period === "week" ? `Week of ${fmtTime(b[0], { time: false })}` : fmtTime(b[0], { time: false });
      hitr.addEventListener("pointerenter", () => {
        r.setAttribute("opacity", "0.75");
        tip.replaceChildren(h("div", { class: "th" }, `${label} UTC`), h("div", { class: "tr" }, h("b", {}, (opts.tipFmt || yFmt)(b[1])), h("span", {}, opts.valueLabel || "P&L")));
        tip.style.display = "block";
        const left = x + bw + 10;
        tip.style.left = `${left + tip.offsetWidth > W ? x - tip.offsetWidth - 10 : left}px`;
        tip.style.top = `${m.t + 6}px`;
      });
      hitr.addEventListener("pointerleave", () => { r.removeAttribute("opacity"); tip.style.display = "none"; });
      svg.append(r, hitr);
      if (i % every === 0) svg.append(s("text", { class: "tick", x: x + bw / 2, y: H - 6, "text-anchor": "middle" }, timeLabel(b[0], DAY)));
    });
    svg.append(s("line", { class: "baseline", x1: m.l, x2: m.l + iw, y1: Y(0), y2: Y(0) }));
    box.append(svg);
  });
  return root;
}

// --------------------------------------------------------------------- histogram
export function histogram(opts) {
  const root = h("div", { class: "chart" });
  const v = (opts.values || []).filter(Number.isFinite);
  if (!v.length) return root;
  const box = h("div", { style: { position: "relative" } });
  const tip = h("div", { class: "tip", role: "status" });
  box.append(tip);
  root.append(box);
  const H = opts.height || 170;
  const fmt = opts.xFmt || ((x) => x.toFixed(1));
  responsive(box, (W) => {
    for (const el of [...box.querySelectorAll("svg")]) el.remove();
    const m = { l: 40, r: 14, t: 8, b: 24 };
    const iw = Math.max(W - m.l - m.r, 40), ih = H - m.t - m.b;
    let lo = Math.min(...v), hi = Math.max(...v);
    if (lo === hi) { lo -= 0.5; hi += 0.5; }
    const nb = Math.min(opts.bins || 16, Math.max(4, Math.ceil(Math.sqrt(v.length) * 2)));
    const w = (hi - lo) / nb;
    const counts = Array(nb).fill(0);
    for (const x of v) counts[Math.min(nb - 1, Math.floor((x - lo) / w))] += 1;
    const ticks = niceTicks(0, Math.max(...counts), 3).filter((t) => Number.isInteger(t));
    const cmax = ticks[ticks.length - 1] || 1;
    const Y = (c) => m.t + ih - (c / cmax) * ih;
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img", "aria-label": opts.label || "histogram" });
    for (const t of ticks) {
      svg.append(s("line", { class: "gridline", x1: m.l, x2: m.l + iw, y1: Y(t), y2: Y(t) }));
      svg.append(s("text", { class: "tick", x: m.l - 8, y: Y(t) + 3.5, "text-anchor": "end" }, t));
    }
    const band = iw / nb;
    counts.forEach((c, i) => {
      const a = lo + i * w, b = a + w;
      const mid = (a + b) / 2;
      const x = m.l + i * band + 1;
      const r = s("rect", { x, y: Y(c), width: Math.max(band - 2, 1), height: ih - (Y(c) - m.t), rx: 1.5, fill: mid >= 0 ? "var(--pos)" : "var(--neg)" });
      const hitr = s("rect", { x: m.l + i * band, y: m.t, width: band, height: ih, fill: "transparent" });
      hitr.addEventListener("pointerenter", () => {
        tip.replaceChildren(h("div", { class: "th" }, `${fmt(a)} to ${fmt(b)}`), h("div", { class: "tr" }, h("b", {}, String(c)), h("span", {}, c === 1 ? "trade" : "trades")));
        tip.style.display = "block"; tip.style.left = `${Math.min(x + band, W - 160)}px`; tip.style.top = `${m.t + 4}px`;
      });
      hitr.addEventListener("pointerleave", () => { tip.style.display = "none"; });
      svg.append(r, hitr);
    });
    for (const t of niceTicks(lo, hi, Math.max(2, Math.floor(iw / 90)))) {
      if (t < lo || t > hi) continue;
      svg.append(s("text", { class: "tick", x: m.l + ((t - lo) / (hi - lo)) * iw, y: H - 6, "text-anchor": "middle" }, fmt(t)));
    }
    svg.append(s("line", { class: "baseline", x1: m.l, x2: m.l + iw, y1: m.t + ih, y2: m.t + ih }));
    box.append(svg);
  });
  return root;
}
