/* APEXIO CONSOLE · stream
 *
 * One stream whose ruler is the client's control step. Only the real records on the stream are drawn; nothing is
 * interpolated, extrapolated or derived from a rate:
 *   step ruler  = obs.frame: every frame the client reported in a request's history (a step not reported is a gap)
 *   Δ_vis / state_error = every new value of trigger.signal (written below the threshold too), at its own step
 *   client beat = the difference between the client's own timestamps of two adjacent frames (client clock)
 *   inference request = trace: the time control took to process the request (control clock), at the request's
 *                 head step
 *   action chunk = start_step..start_step+n-1 of policy.output; solid cell = the executed_action the client
 *                 reported is byte-for-byte equal to one action of that chunk (no solid cell when the client did
 *                 not report)
 *   event/command/cognition_sys2 = at the step the record wrote itself; the tail runs to the newest client step
 *                 control had received when it was written to the stream
 * The two clocks (client ts / control t) are never converted into each other.
 */
(() => {
  "use strict";
  /* The first push is the whole timeline (o.stream); every later one is o.delta: scalars, and per list that changed
   * {drop, keep, rows} = drop that many rows from the front, keep the next `keep`, append `rows` (backend
   * StepTimelineView.delta). A ruler row is one value per column, in RULER order.
   * merge:begin -- tests/apexio/test_console.py runs these lines under node */
  const RULER = ["step", "ts", "recv", "req", "rev", "img", "exec"];
  function merge(d, delta) {
    const cut = (a, p, rows) => { a.splice(0, p.drop); a.length = p.keep; for (const r of rows) a.push(r); };
    for (const [k, p] of Object.entries(delta)) {
      if (!p || !p.rows) d[k] = p;
      else if (k === "ruler") RULER.forEach((c, i) => cut(d.ruler[c], p, p.rows.map((r) => r[i])));
      else cut(d[k], p, p.rows);
    }
    return d;
  }
  /* merge:end */
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const num = (v, d = 1) => (v == null || Number.isNaN(+v)) ? "–" : Number(v).toFixed(d);
  const msText = (ms) => ms == null ? "–" : (Math.abs(ms) >= 1000 ? `${(ms / 1000).toFixed(2)}s`
    : Math.abs(ms) >= 100 ? `${ms.toFixed(0)}ms` : `${ms.toFixed(1)}ms`);
  const pct = (arr, q) => { if (!arr.length) return null; const s = [...arr].sort((a, b) => a - b);
    return s[Math.min(s.length - 1, Math.floor(q * (s.length - 1) + 0.5))]; };
  const clock = (ns) => { const d = new Date(ns / 1e6); return d.toTimeString().slice(0, 8) + "." + String(d.getMilliseconds()).padStart(3, "0"); };

  const C = { bg: "#0b0f14", lane: "#0f141b", lane2: "#111720", minor: "#0c1016", grid: "#1a232d", text: "#d7e0ea", dim: "#7b8a99",
    faint: "#3a4653", cyan: "#3fb8ff", green: "#4fd18b", amber: "#ffb454", red: "#ff5c6c", violet: "#a78bfa", cursor: "#e6edf3" };
  const EPOCH = ["#3fb8ff", "#4fd18b", "#f5a623", "#a78bfa", "#f472b6", "#2dd4bf", "#fb7185", "#facc15"];
  const epochColor = (e) => EPOCH[Math.abs(e | 0) % EPOCH.length];

  // Above are the signals and events that change (large); the minor lanes below are the pipeline beats (thin
  // strips, details in the tooltip)
  const LANES = [
    { id: "ruler", h: 30, label: "step", help: "top row = the steps the client reported; bottom row = the client clock (from this session's first frame)" },
    { id: "vis", h: 58, label: "Δ_vis", key: "vision_error", thr: "vision_threshold", color: "#3fb8ff", dec: 3,
      help: "trigger.signal.vision_error, one dot per new value (no interpolation); red dashed line = vision_threshold, in effect during a sub-task only (without one the observation threshold is the trigger's internal dynamic baseline, not on the stream); red vertical line = a vis surprise raised" },
    { id: "state", h: 58, label: "state_err", key: "state_error", thr: "state_threshold", color: "#2dd4bf", dec: 2,
      help: "trigger.signal.state_error, one dot per new value (no interpolation); red dashed line = state_threshold; red vertical line = a state surprise raised" },
    { id: "evt", h: 44, label: "events", help: "◆ = the step the event wrote; its tail reaches the newest client step control had when it was written; faint red vertical line = when a surprise was raised" },
    { id: "cmd", h: 38, label: "cmd / report", help: "▼ command (at the newest step control knew when it was written; color = issuer: cyan operator / purple cognition_sys2 / orange other); ● report (green ok / red failed)" },
    { id: "goal", h: 22, label: "goal", help: "the step and epoch control.goal recorded" },
    { id: "progress", h: 24, label: "progress", help: "policy.output.progress, at the step of the request that produced it" },
    { id: "client", h: 18, label: "beat", minor: true, help: "each cell = the client timestamp difference to the previous frame (right = median); orange > 1.5× / red > 3× the median; red vertical line = a skipped step (not reported by the client)" },
    { id: "infer", h: 22, label: "infer", minor: true, help: "segment = from the head frame's client time, as long as control's measured processing (right = median); colors = stages; on the step axis the length is duration ÷ the median frame interval, a proportion only" },
    { id: "chunk", h: 20, label: "chunk", minor: true, help: "box = the steps a chunk covers; solid cell = the executed_action the client reported equals that action byte for byte" },
  ];
  const GUT = 104, PAD_R = 12;

  const S = {
    ws: null, retry: 0, reqId: 1, pending: new Map(),
    data: null, live: null, session: null, sess: -1, D: null,
    span: 240, spanT: 16000, axis: "time", x1: null, follow: true, locked: null, hover: null, drag: null,
    stepCache: new Map(), frameT: 0,
  };

  /* ================================================================ derived (indexing and differencing only) */
  function derive(d) {
    const r = d.ruler || { step: [], ts: [], recv: [], req: [], rev: [], img: [], exec: [] };
    const idx = new Map(r.step.map((s, i) => [s, i]));
    const beats = [];
    for (let i = 1; i < r.step.length; i++) {
      beats.push({ s: r.step[i], prev: r.step[i - 1], jump: r.step[i] - r.step[i - 1], dts: (r.ts[i] - r.ts[i - 1]) / 1e6 });
    }
    const contiguous = beats.filter((b) => b.jump === 1).map((b) => b.dts);
    const med = pct(contiguous, 0.5);
    const execBy = new Map();                       // chunk_step -> [step...] (fact: byte-for-byte equal)
    let reported = 0;
    r.exec.forEach((m, i) => {
      if (m == null) return;
      reported++;
      if (m[0] == null) return;
      if (!execBy.has(m[0])) execBy.set(m[0], []);
      execBy.get(m[0]).push({ step: r.step[i], index: m[1] });
    });
    const reqBy = new Map((d.requests || []).map((q) => [q.step, q]));
    const ts0 = r.ts.length ? r.ts[0] : null;
    const u = r.ts.map((t) => (t - ts0) / 1e6);        // client clock, relative to the first frame of this session, ms
    // key -> { pts: [[step, v]] sorted by step, gap: beyond it the line breaks }
    const sig = {};
    for (const key of ["vision_error", "state_error"]) {
      const pts = (d.signals || []).filter((x) => x[key] != null).map((x) => [x.step, x[key]]).sort((a, b) => a[0] - b[0]);
      const gaps = pts.slice(1).map((p, i) => p[0] - pts[i][0]).filter((g) => g > 0);
      // shown as a break when the trigger stops writing (hold / prepare)
      sig[key] = { pts, gap: Math.max(5, 4 * (pct(gaps, 0.5) || 0)) };
    }
    return { r, idx, beats, med, execBy, reported, reqBy, ts0, u, sig };
  }
  function sigAt(pts, step) {                          // the nearest one ≤ step
    let lo = 0, hi = pts.length - 1, ans = null;
    while (lo <= hi) { const m = (lo + hi) >> 1; if (pts[m][0] <= step) { ans = pts[m]; lo = m + 1; } else hi = m - 1; }
    return ans;
  }
  function goalAt(step) { let g = null; for (const x of (S.data && S.data.goals) || []) if (x.carry || x.step <= step) g = x; return g; }
  // the threshold in effect at this step; the visual threshold of the observing state is not on the stream → null
  function thrAt(lane, step) {
    const v = ((S.live || {}).trigger_config || {})[lane.thr];
    if (v == null) return null;
    if (lane.id !== "vis") return v;
    const g = goalAt(step); return g && g.text ? v : null;
  }

  /* ================================================================ coordinates
   * Two horizontal axes, both using only values the client reported:
   *   time (default): x = the client timestamp of the step (relative to the first frame, ms). An inference request =
   *               a segment from the moment of the head frame, length = the processing time control measured.
   *   step: x = the step number, every step equally wide.
   */
  const isTime = () => S.axis === "time";
  // exact position; on the time axis a step the client did not report → null
  function posOf(step) {
    if (!isTime()) return step;
    const i = S.D.idx.get(step);
    return i == null ? null : S.D.u[i];
  }
  function lastIdxLE(step) {
    const st = S.D.r.step; let lo = 0, hi = st.length - 1, ans = -1;
    while (lo <= hi) { const m = (lo + hi) >> 1; if (st[m] <= step) { ans = m; lo = m + 1; } else hi = m - 1; }
    return ans;
  }
  function posLE(step) {                               // position of the nearest reported frame ≤ step
    if (!isTime()) return step;
    const i = lastIdxLE(step);
    return i < 0 ? null : S.D.u[i];
  }
  // the width of this step on the axis: the client time difference to the next frame
  function cellOf(step) {
    if (!isTime()) return 1;
    const i = S.D.idx.get(step), st = S.D.r.step;
    if (i != null && i + 1 < st.length && st[i + 1] === step + 1) return S.D.u[i + 1] - S.D.u[i];
    return S.D.med || 66.7;
  }
  function stepAtU(u) {
    if (!isTime()) return Math.round(u);
    const uu = S.D.u; if (!uu.length) return null;
    let lo = 0, hi = uu.length - 1;
    if (u <= uu[0]) return S.D.r.step[0];
    if (u >= uu[hi]) return S.D.r.step[hi];
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (uu[m] <= u) lo = m; else hi = m; }
    return S.D.r.step[lo];                             // the cell it falls in is the step
  }
  function headU() {
    const D = S.D; if (!D || !D.r.step.length) return 0;
    return isTime() ? D.u[D.u.length - 1] : D.r.step[D.r.step.length - 1];
  }

  /* ================================================================ viewport */
  function viewRange(w) {
    const span = isTime() ? S.spanT : S.span;
    if (S.follow || S.x1 == null) S.x1 = headU() + span * 0.06;
    const x0 = S.x1 - span, pw = Math.max(10, w - GUT - PAD_R), k = pw / span;
    return { x0, x1: S.x1, pw, k, span, X: (u) => GUT + (u - x0) * k };
  }
  function niceStep(px, minPx = 64) {
    for (const v of [1, 2, 5, 10, 15, 20, 30, 50, 75, 100, 150, 200, 300, 500, 750, 1000, 1500, 3000, 6000]) if (v * px >= minPx) return v;
    return 10000;
  }
  function niceTime(pxPerMs, minPx = 80) {
    for (const v of [50, 100, 200, 250, 500, 1000, 2000, 5000, 10000, 15000, 30000, 60000, 120000, 300000, 600000]) if (v * pxPerMs >= minPx) return v;
    return 1200000;
  }
  const STAGE_COLOR = { "policy.infer": "#3fb8ff", "wire.parse": "#6b7c8f", "obs.put": "#a78bfa", "policy.write": "#4fd18b", "lane.sample": "#f5a623" };
  const cursorStep = () => (S.locked != null ? S.locked : (S.data ? S.data.head_step : null));

  /* ================================================================ drawing */
  const cv = $("stream");
  function fit() {
    const dpr = window.devicePixelRatio || 1, H = LANES.reduce((a, l) => a + l.h, 0) + 4;
    cv.style.height = H + "px";
    const w = cv.parentElement.clientWidth;
    cv.width = Math.floor(w * dpr); cv.height = Math.floor(H * dpr);
    const ctx = cv.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h: H };
  }
  function laneY() { const o = {}; let y = 0; for (const l of LANES) { o[l.id] = { y, h: l.h }; y += l.h; } return o; }
  function text(ctx, s, x, y, col = C.dim, size = 11, align = "left", bold = false) {
    ctx.fillStyle = col; ctx.font = `${bold ? "600 " : ""}${size}px "JetBrains Mono",Menlo,monospace`;
    ctx.textAlign = align; ctx.textBaseline = "middle"; ctx.fillText(s, x, y);
  }
  const diamond = (ctx, x, y, r, c) => { ctx.fillStyle = c; ctx.beginPath(); ctx.moveTo(x, y - r); ctx.lineTo(x + r, y); ctx.lineTo(x, y + r); ctx.lineTo(x - r, y); ctx.closePath(); ctx.fill(); };
  const tri = (ctx, x, y, r, c) => { ctx.fillStyle = c; ctx.beginPath(); ctx.moveTo(x - r, y - r); ctx.lineTo(x + r, y - r); ctx.lineTo(x, y + r); ctx.closePath(); ctx.fill(); };
  const textW = (ctx, s, size) => { ctx.font = `${size}px "JetBrains Mono",Menlo,monospace`; return ctx.measureText(s).width; };
  // labels are placed by x from left to right into `rows` rows; one that does not fit is not written (the tooltip
  // still has it)
  const placer = (rows) => { const end = Array(rows).fill(-Infinity); return (x, wd) => { const k = end.findIndex((e) => x >= e + 6); if (k >= 0) end[k] = x + wd; return k; }; };

  function drawGutter(ctx, L, gut) {
    for (const l of LANES) {
      const { y, h } = L[l.id], g = gut[l.id];
      if (l.key) {
        text(ctx, l.label, 8, y + 11, C.text, 11, "left", true);
        text(ctx, g ? g[0] : "–", 8, y + 30, g ? g[1] : C.faint, 16, "left", true);
        if (g && g[2]) text(ctx, g[2], 8, y + h - 9, C.faint, 9);
        continue;
      }
      text(ctx, l.label, 8, y + h / 2, l.minor || l.id === "ruler" ? C.dim : C.text, l.minor ? 10 : 11, "left", !l.minor && l.id !== "ruler");
      if (g) text(ctx, g[0], GUT - 6, y + h / 2, g[1] || C.faint, 9, "right");
    }
  }

  function draw() {
    const { ctx, w, h } = fit();
    ctx.fillStyle = C.bg; ctx.fillRect(0, 0, w, h);
    const d = S.data, L = laneY(), gut = {};
    LANES.forEach((l, i) => { ctx.fillStyle = l.minor ? C.minor : i % 2 ? C.lane : C.lane2; ctx.fillRect(0, L[l.id].y, w, l.h); });
    ctx.fillStyle = "#263240"; ctx.fillRect(0, L[LANES.find((l) => l.minor).id].y, w, 1);
    ctx.fillStyle = C.grid; ctx.fillRect(GUT - 1, 0, 1, h);
    if (!d || !d.ruler || !d.ruler.step.length) {
      drawGutter(ctx, L, gut);
      text(ctx, "No obs.frame yet. Once the robot client sends requests, they unfold here by step.",
        GUT + 12, L.vis.y + L.vis.h / 2, C.amber, 12);
      S.geom = null; return;
    }
    const D = S.D, V = viewRange(w), X = V.X;
    ctx.save(); ctx.beginPath(); ctx.rect(GUT, 0, w - GUT, h); ctx.clip();
    // what every lane draws with
    const F = {
      ctx, w, h, d, D, r: D.r, V, X, L, gut, marks: [], cs: cursorStep(),
      // exact position (not reported → null)
      P: (s) => { const u = posOf(s); return u == null ? null : X(u); },
      // position of the nearest reported frame ≤ s
      PL: (s) => { const u = posLE(s); return u == null ? null : X(u); },
      inView: (u0, u1 = u0) => u1 >= V.x0 && u0 <= V.x1,
    };
    if (isTime()) drawTimeRuler(F); else drawStepRuler(F);
    ctx.fillStyle = "rgba(79,209,139,.25)"; ctx.fillRect(X(headU()), L.ruler.h, 1.5, h - L.ruler.h);
    const gsegs = goalSegments(F);
    for (const lane of LANES.filter((l) => l.key)) drawSignal(F, lane, gsegs);
    drawBeats(F);
    drawInfer(F);
    drawChunks(F);
    drawProgress(F);
    drawGoals(F, gsegs);
    drawEvents(F);
    drawCommands(F);
    drawCursor(F);
    ctx.restore();
    drawGutter(ctx, L, gut);
    S.geom = { V, L, marks: F.marks };
  }

  // ---- ruler
  function drawTimeRuler({ ctx, h, D, r, V, X, L, inView }) {
    const tick = niceTime(V.k);
    for (let u = Math.ceil(V.x0 / tick) * tick; u <= V.x1; u += tick) {
      const x = X(u);
      ctx.fillStyle = C.grid; ctx.fillRect(x, L.ruler.h, 1, h - L.ruler.h);
      text(ctx, `+${(u / 1000).toFixed(tick < 1000 ? 1 : 0)}s`, x + 3, L.ruler.y + 22, C.faint, 10);
    }
    // step numbers are labelled only on frames the client reported
    const stepTick = niceStep(V.k * (D.med || 66.7), 56);
    for (let i = 0; i < r.step.length; i++) {
      if (r.step[i] % stepTick) continue;
      const u = D.u[i]; if (!inView(u)) continue;
      ctx.fillStyle = "#33414f"; ctx.fillRect(X(u), L.ruler.y + 14, 1, 3);
      text(ctx, String(r.step[i]), X(u) + 3, L.ruler.y + 9, C.text, 11);
    }
  }
  function drawStepRuler({ ctx, h, D, V, X, L }) {
    const tick = niceStep(V.k);
    for (let s = Math.ceil(V.x0 / tick) * tick; s <= V.x1; s += tick) {
      const x = X(s);
      ctx.fillStyle = C.grid; ctx.fillRect(x, L.ruler.h, 1, h - L.ruler.h);
      text(ctx, String(s), x + 3, L.ruler.y + 9, C.text, 11);
      const i = D.idx.get(s);
      if (i != null) text(ctx, `+${(D.u[i] / 1000).toFixed(2)}s`, x + 3, L.ruler.y + 22, C.faint, 10);
    }
  }

  // goal segments: shared by the goal lane and the visual threshold line
  function goalSegments({ d, D, r }) {
    const gsegs = [];
    const gs = (d.goals || []).map((g) => ({ g, x: g.carry ? (isTime() ? 0 : r.step[0]) : posLE(g.step) }));
    const endU = headU() + (isTime() ? (D.med || 66.7) : 1);
    gs.forEach((o, i) => {
      if (o.x == null) return;
      const b = i + 1 < gs.length && gs[i + 1].x != null ? gs[i + 1].x : endU;
      gsegs.push({ g: o.g, a: o.x, b, has: o.g.text != null && o.g.text !== "" });
    });
    return gsegs;
  }

  // ---- Δ_vis / state_error: the real points of trigger.signal; the vertical axis adapts only to the values in view
  // (to make the changes visible); a threshold outside the range sticks to the edge
  // no interpolation; points too far apart break the line
  function drawSignal(F, lane, gsegs) {
    const { ctx, w, D, V, L, inView } = F;
    const { y, h: lh } = L[lane.id], { pts, gap } = D.sig[lane.key], isVis = lane.id === "vis";
    const thr = ((S.live || {}).trigger_config || {})[lane.thr];
    const thrSegs = thr == null ? [] : isVis ? gsegs.filter((s) => s.has).map((s) => [s.a, s.b]) : [[V.x0, V.x1]];
    const shownThr = thrSegs.some(([a, b]) => inView(a, b));
    const [lo, hi] = signalRange(F, pts, shownThr ? thr : null);
    const top = y + 6, bot = y + lh - 6, Y = (v) => bot - (v - lo) / (hi - lo) * (bot - top);
    drawSurprises(F, lane);
    if (shownThr) drawThreshold(F, lane, thrSegs, thr, { lo, hi, Y });
    if (!pts.length) text(ctx, "no trigger.signal (trigger not running, or the policy does not output this signal)", GUT + 10, y + lh / 2, C.faint, 10);
    drawSignalLine(F, lane, pts, gap, Y);
    text(ctx, num(hi, lane.dec), w - PAD_R, top + 2, C.faint, 9, "right");
    text(ctx, num(lo, lane.dec), w - PAD_R, bot - 2, C.faint, 9, "right");
    drawSignalCursor(F, lane, pts, Y, isVis && thr != null);
  }
  // [lo, hi] of the values in view, padded; without one in view, around the threshold shown (`thr`) or 0..1
  function signalRange({ inView }, pts, thr) {
    let lo = Infinity, hi = -Infinity;
    for (const [s, v] of pts) { const u = posLE(s); if (u != null && inView(u)) { lo = Math.min(lo, v); hi = Math.max(hi, v); } }
    if (!Number.isFinite(lo)) { lo = thr != null ? thr * 0.5 : 0; hi = thr != null ? thr * 1.1 : 1; }
    const pad = Math.max((hi - lo) * 0.12, Math.abs(hi) * 0.02, 1e-3);
    return [Math.max(0, lo - pad), hi + pad];
  }
  // the moment a surprise is produced: a red vertical line, drawn under the curve
  function drawSurprises({ ctx, w, d, L, PL, marks }, lane) {
    const { y, h: lh } = L[lane.id], place = placer(1);
    const sps = (d.surprises || []).filter((sp) => (sp.signal === "state" ? "state" : "vis") === lane.id)
      .map((sp) => ({ sp, x: PL(sp.step) })).filter((o) => o.x != null).sort((a, b) => a.x - b.x);
    for (const { sp, x } of sps) {
      if (x < GUT - 10 || x > w + 10) continue;
      ctx.fillStyle = "rgba(255,92,108,.75)"; ctx.fillRect(x - 1, y, 2, lh);
      tri(ctx, x, y + 4, 4, C.red);
      const ph = (sp.payload || {}).phase;
      if (ph && place(x + 5, textW(ctx, ph, 9)) >= 0) text(ctx, ph, x + 5, y + 6, C.red, 9);
      marks.push({ lane: lane.id, x, item: sp });
    }
  }
  function drawThreshold({ ctx, w, X, L, inView }, lane, thrSegs, thr, { lo, hi, Y }) {
    const { y, h: lh } = L[lane.id];
    const out = thr > hi ? -1 : thr < lo ? 1 : 0, ty = out < 0 ? y + 1.5 : out > 0 ? y + lh - 1.5 : Y(thr);
    ctx.strokeStyle = out ? "rgba(255,92,108,.35)" : "rgba(255,92,108,.65)"; ctx.lineWidth = 1; ctx.setLineDash([5, 3]);
    let lx = null;
    for (const [a, b] of thrSegs) if (inView(a, b)) {
      const xa = Math.max(GUT, X(a)); lx = lx ?? xa;
      ctx.beginPath(); ctx.moveTo(xa, ty); ctx.lineTo(Math.min(w, X(b)), ty); ctx.stroke();
    }
    ctx.setLineDash([]);
    if (out && lx != null) text(ctx, `${out < 0 ? "↑" : "↓"} threshold ${num(thr, lane.dec)}`, lx + 6, ty + (out < 0 ? 7 : -7), "rgba(255,92,108,.8)", 9);
  }
  // the points over the threshold in effect are marked red
  function drawSignalLine({ ctx, w, X }, lane, pts, gap, Y) {
    ctx.strokeStyle = lane.color; ctx.lineWidth = 1.5; ctx.lineJoin = "round"; ctx.beginPath();
    let prev = null; const hot = [];
    for (const [s, v] of pts) {
      const u = posLE(s); if (u == null) { prev = null; continue; }
      const x = X(u), yy = Y(v);
      if (prev != null && s - prev <= gap) ctx.lineTo(x, yy); else ctx.moveTo(x, yy);
      prev = s;
      const t = thrAt(lane, s); if (t != null && v >= t && x >= GUT - 4 && x <= w + 4) hot.push([x, yy]);
    }
    ctx.stroke();
    ctx.fillStyle = C.red; for (const [x, yy] of hot) { ctx.beginPath(); ctx.arc(x, yy, 2.5, 0, Math.PI * 2); ctx.fill(); }
  }
  // the value at the cursor: a dot on the curve and the gutter's figure; `observing`: the visual threshold is the
  // trigger's internal one
  function drawSignalCursor({ ctx, cs, gut, PL }, lane, pts, Y, observing) {
    const p = cs == null ? null : sigAt(pts, cs), t = cs == null ? null : thrAt(lane, cs);
    if (!p) return;
    const col = t == null ? C.text : p[1] >= t ? C.red : p[1] >= t * 0.75 ? C.amber : C.green;
    gut[lane.id] = [num(p[1], lane.dec), col, t != null ? `threshold ${num(t, lane.dec)}` : observing ? "observing · dynamic threshold" : ""];
    const xp = PL(p[0]);
    if (xp != null) { ctx.fillStyle = col; ctx.beginPath(); ctx.arc(xp, Y(p[1]), 3.5, 0, Math.PI * 2); ctx.fill(); }
  }

  // ---- client beat: on the time axis one cell per frame, cell width = the client time difference to the previous
  // frame
  function drawBeats({ ctx, w, D, r, V, X, L, P, gut, inView }) {
    const { y, h: lh } = L.client, base = y + lh - 2, bhMax = lh - 5;
    const med = D.med || 1, vmax = Math.max(med * 4, 1);
    for (const b of D.beats) {
      const u = posOf(b.s); if (u == null || !inView(u - b.dts, u)) continue;
      const x = X(u);
      if (b.jump !== 1) {
        ctx.fillStyle = C.red; ctx.fillRect(x - 1, y + 1, 2, lh - 2);
        continue;
      }
      const bh = Math.max(1.5, Math.min(1, b.dts / vmax) * bhMax);
      ctx.fillStyle = b.dts > med * 3 ? C.red : b.dts > med * 1.5 ? C.amber : "rgba(79,209,139,.7)";
      let x0, bw;
      if (isTime()) { const xp = P(b.prev); x0 = xp; bw = Math.max(1, x - xp - (x - xp > 3 ? 1 : 0)); }
      else { bw = Math.max(1, Math.min(6, V.k * 0.7)); x0 = x - bw / 2; }
      ctx.fillRect(x0, base - bh, bw, bh);
    }
    const my = base - Math.min(1, med / vmax) * bhMax;
    ctx.strokeStyle = C.faint; ctx.setLineDash([2, 3]); ctx.beginPath(); ctx.moveTo(GUT, my); ctx.lineTo(w, my); ctx.stroke(); ctx.setLineDash([]);
    for (let i = 0; i < r.step.length; i++) {
      const u = posOf(r.step[i]); if (u == null || !inView(u)) continue;
      if (r.img[i]) { ctx.fillStyle = C.cyan; ctx.fillRect(X(u) - .5, y + 1, 1, 3); }
      if (r.rev[i] > 0) { ctx.fillStyle = C.amber; ctx.fillRect(X(u) + 1, y + 1, 2, 2); }
    }
    gut.client = [msText(D.med)];
  }

  // ---- inference request: a segment that starts at the head frame, length = the processing time control measured;
  // inside the segment, coloured by stage
  function drawInfer(F) {
    const { d, D, gut } = F;
    const ms = (d.requests || []).map((q) => q.ms), med = pct(ms, 0.5) || 1, per = D.med || 66.7;
    for (const q of d.requests || []) drawRequest(F, q, med, per);
    if (ms.length) gut.infer = [msText(pct(ms, 0.5))];
  }
  function drawRequest({ ctx, V, X, L, inView }, q, med, per) {
    const { y, h: lh } = L.infer, by = y + 3, bh = lh - 6;
    const u0 = posOf(q.step); if (u0 == null) return;
    // step axis: converted into "how many steps long" by the median frame interval, as a proportion only
    const sc = isTime() ? 1 : 1 / per;
    const len = q.ms * sc;
    if (!inView(u0, u0 + len)) return;
    const x0 = X(u0), wpx = Math.max(2, len * V.k);
    ctx.fillStyle = "#16202a"; ctx.fillRect(x0, by, wpx, bh);
    for (const [stage, off, dur] of q.spans || []) {
      if (dur * sc * V.k < 0.4) continue;
      ctx.fillStyle = STAGE_COLOR[stage] || "#9aa7b4";
      ctx.fillRect(x0 + off * sc * V.k, by + 1, dur * sc * V.k, bh - 2);
    }
    const bad = q.status !== "ok" || q.ms > med * 2.5, warn = q.ms > med * 1.5;
    ctx.strokeStyle = bad ? C.red : warn ? C.amber : "rgba(63,184,255,.5)";
    ctx.lineWidth = bad || warn ? 1.6 : 1; ctx.strokeRect(x0 + .5, by + .5, Math.max(1, wpx - 1), bh - 1);
    // head frame (client timestamp)
    ctx.fillStyle = "rgba(215,224,234,.4)"; ctx.fillRect(x0, by - 2, 1, bh + 4);
    if (wpx > 44) text(ctx, msText(q.ms), x0 + 4, by + bh / 2, bad ? C.red : warn ? C.amber : C.text, 9);
  }

  // ---- action chunks: only the steps that are covered and that the client reported are drawn
  function drawChunks({ ctx, d, D, V, X, L, gut, inView }) {
    const { y, h: lh } = L.chunk, rh = (lh - 4) / 2;
    (d.chunks || []).forEach((c, i) => {
      const a = posOf(c.start); if (a == null) return;
      let lastS = null;
      for (let s = c.start + c.n - 1; s >= c.start; s--) if (posOf(s) != null) { lastS = s; break; }
      const b = posOf(lastS) + cellOf(lastS);
      if (!inView(a, b)) return;
      const ry = y + 2 + (i % 2) * rh, col = epochColor(c.epoch);
      ctx.strokeStyle = col; ctx.lineWidth = 1; ctx.globalAlpha = .7;
      ctx.strokeRect(X(a) + .5, ry + .5, Math.max(1, (b - a) * V.k - 1), rh - 1);
      ctx.globalAlpha = .12; ctx.fillStyle = col; ctx.fillRect(X(a), ry, (b - a) * V.k, rh); ctx.globalAlpha = 1;
      for (const e of D.execBy.get(c.step) || []) {
        const u = posOf(e.step); if (u == null) continue;
        ctx.fillStyle = col; ctx.fillRect(X(u) + .5, ry + 1.5, Math.max(1, cellOf(e.step) * V.k - 1), rh - 3);
      }
    });
    // the client did not report executed_action: only the covered range
    if (!D.reported) gut.chunk = ["no exec", C.amber];
  }

  // ---- progress (only real points are connected)
  function drawProgress({ ctx, d, X, L, cs, gut }) {
    const { y, h: lh } = L.progress;
    ctx.strokeStyle = C.violet; ctx.lineWidth = 1.4; ctx.fillStyle = C.violet;
    let prev = null;
    for (const c of d.chunks || []) {
      const u = posOf(c.step);
      if (c.progress == null || u == null) { prev = null; continue; }
      const px = X(u), py = y + lh - 4 - c.progress * (lh - 8);
      if (prev) { ctx.beginPath(); ctx.moveTo(prev[0], prev[1]); ctx.lineTo(px, py); ctx.stroke(); }
      ctx.fillRect(px - 1.5, py - 1.5, 3, 3); prev = [px, py];
    }
    const last = cs == null ? null : [...(d.chunks || [])].reverse().find((c) => c.step <= cs && c.progress != null);
    if (last) gut.progress = [num(last.progress, 2), C.violet];
  }

  // ---- goal
  function drawGoals({ ctx, V, X, L, inView }, gsegs) {
    const { y, h: lh } = L.goal;
    for (const { g, a, b, has } of gsegs) {
      if (!inView(a, b)) continue;
      ctx.fillStyle = has ? epochColor(g.epoch) : C.faint;
      ctx.globalAlpha = has ? .35 : .25; ctx.fillRect(X(a), y + 4, Math.max(1, (b - a) * V.k), lh - 8); ctx.globalAlpha = 1;
      ctx.fillRect(X(a), y + 2, 2, lh - 4);
      ctx.save(); ctx.beginPath(); ctx.rect(X(a), y, Math.max(0, (b - a) * V.k - 4), lh); ctx.clip();
      text(ctx, has ? `e${g.epoch} ${g.text}` : `e${g.epoch} (None)`, Math.max(X(a), GUT) + 5, y + lh / 2, has ? C.text : C.dim);
      ctx.restore();
    }
  }

  // ---- events
  const eventColor = (e) => (e.kind === "presence" ? ((e.payload || {}).mark === "enter" ? C.green : C.violet)
    : ["#8fb3d9", C.amber, "#ff8a4c", C.red][Math.min(3, e.severity)] || C.amber);
  function drawEvents({ ctx, w, d, L, PL, marks }) {
    const { y, h: lh } = L.evt, my = y + lh - 10, place = placer(2);
    // the moment a surprise is produced: a faint red vertical line; whether it woke the cognition_sys2 shows in
    // whether there is a review event next to it
    for (const s of d.surprises || []) {
      const x = PL(s.step); if (x == null || x < GUT - 10 || x > w + 10) continue;
      ctx.fillStyle = "rgba(255,92,108,.3)"; ctx.fillRect(x - .5, y, 1, lh);
    }
    const evs = (d.events || []).map((e) => ({ e, x: PL(e.step), xk: PL(e.known ?? e.step) }))
      .filter((o) => o.x != null).sort((a, b) => a.x - b.x);
    for (const { e, x, xk } of evs) {
      if (Math.max(x, xk ?? x) < GUT - 10 || x > w + 10) continue;
      const col = eventColor(e);
      if (xk != null && xk > x) { ctx.strokeStyle = col; ctx.lineWidth = 1; ctx.globalAlpha = .55; ctx.beginPath(); ctx.moveTo(x, my); ctx.lineTo(xk, my); ctx.stroke(); ctx.globalAlpha = 1; }
      const lx = Math.max(GUT + 2, x - 3), k = e.label ? place(lx, textW(ctx, e.label, 10)) : -1;
      if (k >= 0) {
        const ly = y + 8 + k * 12;
        ctx.fillStyle = col; ctx.globalAlpha = .35; ctx.fillRect(x - .5, ly + 5, 1, my - ly - 10); ctx.globalAlpha = 1;
        text(ctx, e.label, lx, ly, col, 10);
      }
      diamond(ctx, x, my, 5, col);
      marks.push({ lane: "evt", x, item: e });
    }
  }

  // ---- commands / reports
  function drawCommands({ ctx, w, d, L, PL, marks }) {
    const { y, h: lh } = L.cmd, my = y + lh - 9, place = placer(2);
    const rpt = new Map((d.reports || []).map((x) => [x.cmd_id, x]));
    const cmds = (d.commands || []).map((c) => ({ c, x: PL(c.known ?? c.step) })).filter((o) => o.x != null).sort((a, b) => a.x - b.x);
    for (const { c, x } of cmds) {
      const rr = rpt.get(c.id), xr = rr ? PL(rr.known ?? rr.step) : null;
      if (Math.max(x, xr ?? x) < GUT - 10 || x > w + 10) continue;
      const col = c.issuer === "operator" ? C.cyan : c.issuer === "cognition_sys2" ? C.violet : C.amber;
      if (xr != null && xr > x) { ctx.strokeStyle = C.faint; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x, my); ctx.lineTo(xr, my); ctx.stroke(); }
      tri(ctx, x, my, 5, col);
      if (rr && xr != null) { ctx.fillStyle = rr.status === "ok" ? C.green : C.red; ctx.beginPath(); ctx.arc(xr + 7, my, 3.2, 0, Math.PI * 2); ctx.fill(); }
      const lx = Math.max(GUT + 2, x - 3), k = place(lx, textW(ctx, c.kind, 10));
      if (k >= 0) text(ctx, c.kind, lx, y + 7 + k * 11, col, 10);
      marks.push({ lane: "cmd", x, item: c, report: rr });
    }
  }

  // ---- cursor
  function drawCursor({ ctx, h, cs, PL }) {
    const xc = cs == null ? null : PL(cs);
    if (xc != null) {
      ctx.strokeStyle = S.locked != null ? C.cursor : "rgba(230,237,243,.35)"; ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(xc, 0); ctx.lineTo(xc, h); ctx.stroke(); ctx.setLineDash([]);
    }
    if (S.hover != null && S.hover.step !== cs) {
      const xh = PL(S.hover.step);
      if (xh != null) { ctx.strokeStyle = "rgba(63,184,255,.5)"; ctx.beginPath(); ctx.moveTo(xh, 0); ctx.lineTo(xh, h); ctx.stroke(); }
    }
  }

  /* ================================================================ tooltip */
  function laneAt(yPix) { let y = 0; for (const l of LANES) { if (yPix >= y && yPix < y + l.h) return l; y += l.h; } return null; }
  const stepAtPix = (x) => (S.geom ? stepAtU(S.geom.V.x0 + (x - GUT) / S.geom.V.k) : null);

  function tipFor(lane, stepF, xPix) {
    const d = S.data, D = S.D; if (!d || !D) return null;
    const s = Math.round(stepF), i = D.idx.get(s), r = D.r;
    const head = `<b>step ${s}</b>` + (i != null ? `  client +${((r.ts[i] - D.ts0) / 1e9).toFixed(3)}s` : "  (the client did not report this step)");
    return (TIPS[lane.id] || tipHelp)({ lane, d, D, r, s, i, xPix, out: [head] });
  }
  // the mark of this lane nearest to xPix, within 7 px
  function nearMark(lane, xPix) {
    let best = null, bd = 1e9;
    for (const m of S.geom.marks) if (m.lane === lane.id) {
      const dd = m.x2 != null && xPix >= m.x && xPix <= m.x2 ? 0 : Math.abs(m.x - xPix);
      if (dd < bd) { bd = dd; best = m; }
    }
    return bd <= 7 ? best : null;
  }
  // one per lane: the lines below the step line `out`, all joined
  const tipHelp = ({ lane, out }) => out.concat(lane.help).join("\n");
  function tipFrame({ lane, D, r, s, i, out }) {
    if (i == null) return out.concat(lane.help).join("\n");
    const b = D.beats.find((x) => x.s === s);
    out.push(b ? (b.jump === 1 ? `client time since step ${b.prev}: ${msText(b.dts)} (median ${msText(D.med)})`
      : `the previous frame is step ${b.prev}: a jump of ${b.jump} steps, client time difference ${msText(b.dts)}`) : "the first frame of this session");
    out.push(`first carried by request @${r.req[i]}${r.rev[i] ? `, revised ${r.rev[i]} times since` : ""}`);
    out.push(`control received: ${clock(r.recv[i])}${r.img[i] ? " · with images" : ""}`);
    const m = r.exec[i];
    out.push(m == null ? "executed_action: not reported by the client" : m[0] == null ? "executed_action: reported, but equal to no action sent"
      : `executed_action = action ${m[1] + 1} of chunk @${m[0]}`);
    return out.join("\n");
  }
  function tipInfer({ d, D, s, i, out }) {
    let q = D.reqBy.get(s);
    // time axis: falling inside the segment of some request counts too
    if (!q && isTime() && i != null) {
      for (const x of d.requests || []) { const u = posOf(x.step); if (u != null && D.u[i] >= u && D.u[i] <= u + x.ms) q = x; }
    }
    if (!q) return out.concat("this step is no request's head step").join("\n");
    const st = (q.spans || []).map(([k, off, v]) => `${k} ${msText(v)}  (+${msText(off)})`);
    return out.concat(`request ${q.trace} @step ${q.step}  control took ${msText(q.ms)}  ${q.status}`, ...st,
      `new frames in this request ${q.frames_new ?? "–"} · revised ${q.frames_revised ?? 0} · conflicts ${q.frame_conflicts ?? 0}`).join("\n");
  }
  function tipChunk({ d, r, s, i, out }) {
    const cs = (d.chunks || []).filter((c) => s >= c.start && s < c.start + c.n);
    if (!cs.length) return out.concat("no chunk covers this step").join("\n");
    const m = i != null ? r.exec[i] : null;
    return out.concat(...cs.map((c) => `chunk @${c.step}: ${c.start}..${c.start + c.n - 1} action ${s - c.start + 1} · e${c.epoch}` +
      (m && m[0] === c.step ? "  ← the client reported executing this one" : "")),
      m == null ? "(the client did not report executed_action)" : m[0] == null ? "(the reported executed_action equals no action sent)" : "").filter(Boolean).join("\n");
  }
  function tipProgress({ d, s, out }) {
    const c = (d.chunks || []).find((x) => x.step === s && x.progress != null);
    return out.concat(c ? `progress ${num(c.progress, 4)} (request @${c.step})` : "no progress record at this step").join("\n");
  }
  function tipGoal({ d, s, out }) {
    let g = null; for (const x of d.goals || []) if (x.carry || x.step <= s) g = x;
    return out.concat(g ? `epoch ${g.epoch} · ${g.text ?? "None"} · by ${g.issuer} · recorded at step ${g.step}${g.carry ? " · set before this session" : ""}` : "no goal record").join("\n");
  }
  function tipSignal({ lane, D, s, xPix, out }) {
    const m = nearMark(lane, xPix);
    if (m) {
      const e = m.item;
      return out.concat(`${e.label} raised · step ${e.step} · control knew step ${e.known ?? "–"} when it was written`,
        "a surprise candidate of the trigger (before cooldown / priority / gate); a matching review event exists only if it woke the cognition_sys2",
        Object.entries(e.payload || {}).map(([k, v]) => `${k}=${v}`).join("  ")).join("\n");
    }
    const p = sigAt(D.sig[lane.key].pts, s), t = thrAt(lane, s);
    if (!p) return out.concat(lane.help).join("\n");
    return out.concat(`${lane.key} = ${num(p[1], lane.dec + 1)}  (trigger.signal @step ${p[0]}${p[0] !== s ? ", the latest at or before this step" : ""})`,
      t != null ? `threshold ${lane.thr} = ${t}${p[1] >= t ? "  ← over" : ""}` : lane.id === "vis" ? "no sub-task: the observation threshold is the trigger's internal dynamic baseline, not on the stream" : "trigger_config unknown",
      lane.help).join("\n");
  }
  function tipEvent({ lane, xPix, out }) {
    const m = nearMark(lane, xPix); if (!m) return out.concat(lane.help).join("\n");
    const e = m.item;
    return out.concat(`${e.label || e.kind} sev ${e.severity} · event step ${e.step} · control knew step ${e.known ?? "–"} when it was written`, e.text,
      Object.entries(e.payload || {}).map(([k, v]) => `${k}=${v}`).join("  ")).join("\n");
  }
  function tipCommand({ lane, xPix, out }) {
    const m = nearMark(lane, xPix); if (!m) return out.concat(lane.help).join("\n");
    const c = m.item, rr = m.report;
    return out.concat(`${c.issuer} → ${c.kind} ${JSON.stringify(c.args)}`,
      `recorded at step ${c.step} · based_on_step ${c.based_on_step ?? "–"} · control knew step ${c.known ?? "–"} when it was written`,
      rr ? `report ${rr.status} ${rr.detail || ""} (step ${rr.known ?? "–"} known when written)` : "no report yet").join("\n");
  }
  const TIPS = {
    ruler: tipFrame, client: tipFrame, infer: tipInfer, chunk: tipChunk, progress: tipProgress, goal: tipGoal,
    vis: tipSignal, state: tipSignal, evt: tipEvent, cmd: tipCommand,
  };
  function showTip(e, html) {
    const tip = $("tip"); if (!html) { tip.hidden = true; return; }
    tip.hidden = false; tip.innerHTML = html.split("\n").map((l) => l.startsWith("<b>") ? l : esc(l)).join("<br>");
    const pad = 14; tip.style.left = e.clientX + pad + "px"; tip.style.top = e.clientY + pad + "px";
    const rc = tip.getBoundingClientRect();
    if (rc.right > innerWidth - 8) tip.style.left = e.clientX - rc.width - pad + "px";
    if (rc.bottom > innerHeight - 8) tip.style.top = e.clientY - rc.height - pad + "px";
  }

  /* ================================================================ interaction */
  cv.addEventListener("mousemove", (e) => {
    const rc = cv.getBoundingClientRect(), x = e.clientX - rc.left, y = e.clientY - rc.top;
    if (S.drag) {
      if (Math.abs(x - S.drag.x) > 3) S.drag.moved = true;
      if (S.drag.moved && S.geom) { S.follow = false; S.x1 = S.drag.x1 - (x - S.drag.x) / S.geom.V.k; syncLiveBtn(); draw(); }
      return;
    }
    if (x < GUT || !S.geom) { S.hover = null; showTip(e, null); draw(); return; }
    const st = stepAtPix(x), lane = laneAt(y);
    if (st == null) return;
    S.hover = { step: st }; draw();
    showTip(e, lane ? tipFor(lane, st, x) : null);
  });
  cv.addEventListener("mouseleave", () => { S.hover = null; S.drag = null; showTip({}, null); draw(); });
  cv.addEventListener("mousedown", (e) => { const rc = cv.getBoundingClientRect(); S.drag = { x: e.clientX - rc.left, x1: S.x1, moved: false }; });
  window.addEventListener("mouseup", (e) => {
    const drag = S.drag; S.drag = null;
    if (!drag || drag.moved) return;
    const rc = cv.getBoundingClientRect(), x = e.clientX - rc.left, y = e.clientY - rc.top;
    if (x < GUT || y < 0 || y > rc.height) return;
    const st = stepAtPix(x); if (st != null) lock(st);
  });
  const MIN_SPAN = () => (isTime() ? 1000 : 20), MAX_SPAN = () => (isTime() ? 1800000 : 12000);
  const setSpan = (v) => { if (isTime()) S.spanT = v; else S.span = v; };
  const getSpan = () => (isTime() ? S.spanT : S.span);
  cv.addEventListener("wheel", (e) => {
    if (!S.geom) return;
    e.preventDefault();
    const rc = cv.getBoundingClientRect(), x = e.clientX - rc.left;
    const V = S.geom.V, anchor = x > GUT ? V.x0 + (x - GUT) / V.k : S.x1;
    const span = Math.max(MIN_SPAN(), Math.min(MAX_SPAN(), getSpan() * (e.deltaY > 0 ? 1.2 : 1 / 1.2)));
    const frac = (anchor - (S.x1 - getSpan())) / getSpan();
    S.x1 = anchor + (1 - frac) * span; setSpan(span);
    if (x > GUT && anchor < headU() - span * 0.2) S.follow = false;
    syncLiveBtn(); draw();
  }, { passive: false });
  window.addEventListener("keydown", (e) => {
    if (e.target && ["INPUT", "TEXTAREA"].includes(e.target.tagName)) return;
    if (e.key === "Escape") { goLive(); return; }
    if (e.key === "i" || e.key === "I") { if (!e.repeat) sendMark("enter"); return; }
    if (e.key === "o" || e.key === "O") { if (!e.repeat) sendMark("leave"); return; }
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault(); const c = cursorStep(); if (c == null) return;
      lock(c + (e.key === "ArrowLeft" ? -1 : 1) * (e.shiftKey ? 15 : 1));
    }
  });
  $("btn-zoom-in").onclick = () => { setSpan(Math.max(MIN_SPAN(), getSpan() / 1.5)); draw(); };
  $("btn-zoom-out").onclick = () => { setSpan(Math.min(MAX_SPAN(), getSpan() * 1.5)); draw(); };
  $("btn-fit").onclick = () => {
    const D = S.D; if (!D || !D.r.step.length) return;
    const full = isTime() ? D.u[D.u.length - 1] - D.u[0] : D.r.step[D.r.step.length - 1] - D.r.step[0];
    setSpan(Math.max(MIN_SPAN(), full * 1.06)); S.follow = true; syncLiveBtn(); draw();
  };
  $("btn-axis").onclick = () => {
    const keep = cursorStep();
    S.axis = isTime() ? "step" : "time";
    $("btn-axis").textContent = isTime() ? "Axis: client time" : "Axis: step";
    S.x1 = null;
    if (!S.follow && keep != null) { const u = posLE(keep); if (u != null) S.x1 = u + getSpan() / 2; }
    draw();
  };
  $("btn-live").onclick = goLive;
  function goLive() { S.follow = true; S.locked = null; syncLiveBtn(); draw(); refreshInspect(true); }
  function lock(step) {
    S.locked = step;
    const g = S.geom, u = posLE(step);
    if (g && u != null && (u < g.V.x0 || u > g.V.x1)) { S.follow = false; S.x1 = u + getSpan() / 2; }
    syncLiveBtn(); draw(); refreshInspect(true);
  }
  function syncLiveBtn() { const on = S.follow && S.locked == null; $("btn-live").classList.toggle("on", on); $("btn-live").textContent = on ? "Live" : "Back to live"; }

  /* ================================================================ top bar (all statistics, no judgement) */
  // steps per second of client time over the newest 150 steps
  function clientRate(r) {
    if (r.step.length <= 1) return null;
    let i = r.step.length - 1; while (i > 0 && r.step[r.step.length - 1] - r.step[i - 1] <= 150) i--;
    const dt = (r.ts[r.ts.length - 1] - r.ts[i]) / 1e9;
    return dt > 0 ? (r.step[r.step.length - 1] - r.step[i]) / dt : null;
  }
  function renderTop() {
    const d = S.data, D = S.D; if (!d || !D) return;
    const r = D.r, k = [];
    const push = (label, val, cls = "") => k.push(`<div class="kpi ${cls}"><b>${esc(val)}</b><span>${esc(label)}</span></div>`);
    push("step", d.head_step ?? "–");
    const rate = clientRate(r);
    push("client step rate (client clock)", rate == null ? "–" : `${rate.toFixed(2)}/s`);
    const last = D.beats.filter((b) => b.jump === 1).slice(-150).map((b) => b.dts);
    push("frame interval p50 / max", last.length ? `${msText(pct(last, .5))} / ${msText(Math.max(...last))}` : "–");
    const ms = (d.requests || []).slice(-60).map((q) => q.ms);
    push("control processing p50 / p95", ms.length ? `${msText(pct(ms, .5))} / ${msText(pct(ms, .95))}` : "–");
    const jumps = D.beats.filter((b) => b.jump !== 1).length;
    push("skipped steps", jumps, jumps ? "warn" : "");
    const conf = (d.requests || []).reduce((a, q) => a + (q.frame_conflicts || 0), 0);
    push("frame conflicts", conf, conf ? "bad" : "");
    push("executed reported", `${D.reported}/${r.step.length}`);
    $("kpis").innerHTML = k.join("");
    renderGoalBar(d, r);
  }
  function renderGoalBar(d, r) {
    const g = (d.goals || []).slice(-1)[0];
    $("goal-text").textContent = g && g.text ? g.text : "(goal=None · PerAction's default behavior)";
    $("goal-text").className = "goal-text" + (g && g.text ? "" : " none");
    $("goal-meta").textContent = g ? `epoch ${g.epoch} · by ${g.issuer}${g.carry ? " · set before this session" : ""}` : "";
    const lastRecv = r.recv.length ? r.recv[r.recv.length - 1] : null;
    $("client-mode").textContent = lastRecv ? `last frame received by control at ${clock(lastRecv)}` : "no client";
    $("client-mode").className = "pill dim";
  }

  /* ================================================================ inspect: the step at the cursor */
  let inspectTimer = null;
  function refreshInspect(force) {
    const step = cursorStep(); if (step == null) return;
    $("cur-title").textContent = `${S.locked != null ? "Locked" : "Latest"} · step ${step}`;
    $("cur-sub").textContent = S.locked != null ? "← → steps (Shift ×15), Esc back to live" : "following the latest step; click anywhere on the stream to lock";
    renderNear(step); renderSys2(step); renderStages();
    const now = Date.now();
    if (!force && S.locked == null && now - S.frameT < 600) return;
    S.frameT = now; clearTimeout(inspectTimer);
    inspectTimer = setTimeout(() => loadStep(step), force ? 0 : 30);
  }
  async function loadStep(step) {
    loadFrames(step);
    const key = String(step);
    let res = S.locked != null ? S.stepCache.get(key) : null;
    if (!res) {
      res = await rpc("step", { step });
      if (res && S.locked != null) { S.stepCache.set(key, res); if (S.stepCache.size > 200) S.stepCache.delete(S.stepCache.keys().next().value); }
    }
    if (cursorStep() !== step || !res) return;
    renderReq(res, step); renderChunk(res, step);
  }
  function loadFrames(step) {
    const cams = (S.live && S.live.cameras) || [], box = $("frames");
    if (!cams.length) { box.innerHTML = `<div class="empty">no obs.image.*</div>`; return; }
    if (box.dataset.cams !== cams.join(",")) {
      box.dataset.cams = cams.join(",");
      box.innerHTML = cams.map((c) => `<div class="frame" data-cam="${esc(c)}"><img alt="${esc(c)}"/><span class="lab">${esc(c)}</span></div>`).join("");
    }
    box.querySelectorAll(".frame").forEach(async (f) => {
      const cam = f.dataset.cam, img = f.querySelector("img"), lab = f.querySelector(".lab");
      try {
        const resp = await fetch(`/api/frame/${encodeURIComponent(cam)}?step=${step}&_=${Date.now()}`);
        if (!resp.ok) { img.removeAttribute("src"); lab.textContent = `${cam} · no image at or before step ${step}`; lab.className = "lab stale"; return; }
        const got = resp.headers.get("X-Apexio-Step"), url = URL.createObjectURL(await resp.blob());
        const old = img.src; img.src = url; if (old && old.startsWith("blob:")) URL.revokeObjectURL(old);
        const gs = got === "" || got == null ? null : +got;
        lab.textContent = gs == null ? cam : gs === step ? `${cam} · step ${gs}` : `${cam} · step ${gs} (no image at this step: the latest one before it)`;
        lab.className = "lab" + (gs != null && gs !== step ? " stale" : "");
      } catch { /* ignore */ }
    });
    $("frames-note").textContent = "(only the frames the client actually reported)";
  }
  function renderReq(res, step) {
    const node = $("req-card"), fr = res.frame, q = res.request;
    const parts = [];
    if (!fr) parts.push(`<div class="empty">the client never reported step ${step}</div>`);
    else {
      const ef = fr.executed_from;
      parts.push(`<dl class="kv">
        <dt>client ts</dt><dd>${fr.ts}</dd>
        <dt>control received</dt><dd>${clock(fr.recv_t)}</dd>
        <dt>carried by</dt><dd>first @${res.carried_by.req_step} (${esc(res.carried_by.req_id)})${fr.revision ? ` · revised ${fr.revision} times, last @${fr.req_step}` : ""}</dd>
        <dt>images</dt><dd>${fr.cams.length ? esc(fr.cams.join(", ")) : "none"}</dd>
        <dt>state[0:8]</dt><dd>${fr.state_head.map((v) => num(v, 3)).join(", ")} <span class="dim">(dim ${fr.state_dim})</span></dd>
        <dt>executed</dt><dd class="${ef && ef.chunk_step == null ? "warn" : ""}">${fr.executed_head == null ? "not reported by the client"
          : `${fr.executed_head.map((v) => num(v, 3)).join(", ")}<br>${ef.chunk_step == null ? "equals no action sent" : `= action ${ef.index + 1} of chunk @${ef.chunk_step}${ef.ambiguous > 1 ? ` (${ef.ambiguous} candidates, the last sent is taken)` : ""}`}`}</dd>
      </dl>`);
    }
    if (q) {
      const total = Math.max(q.ms, 1e-6);
      const rows = q.spans.map((s) => {
        const left = ((s.t0 - q.t0) / 1e6) / total * 100, wd = Math.max(0.8, s.ms / total * 100);
        const col = s.status !== "ok" ? C.red : s.ms / total > .5 ? C.amber : C.cyan;
        return `<span>${esc(s.stage)}</span><span class="track"><i style="left:${left.toFixed(2)}%;width:${wd.toFixed(2)}%;background:${col}"></i></span><span class="ms">${msText(s.ms)}</span>`;
      }).join("");
      parts.push(`<h3 style="margin-top:10px">this step is a request head: control took ${msText(q.ms)} · ${esc(q.status)}</h3>
        <dl class="kv">${Object.entries(q.meta || {}).map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("")}</dl><div class="wf">${rows}</div>`);
    } else if (fr) parts.push(`<div class="dim tiny" style="margin-top:8px">this step is no request head, so it has no inference trace.</div>`);
    node.innerHTML = parts.join("");
  }
  function renderChunk(res, step) {
    const node = $("chunk-card"), cs = res.chunks || [], ef = res.frame && res.frame.executed_from;
    if (!cs.length) { node.innerHTML = `<div class="empty">no chunk covers step ${step}</div>`; return; }
    node.innerHTML = cs.slice().reverse().map((c) => `<dl class="kv" style="margin-bottom:8px">
      <dt>chunk</dt><dd>@${c.chunk_step} · ${c.start}..${c.start + c.n - 1} (${c.n} steps)${ef && ef.chunk_step === c.chunk_step ? ` <span style="color:${C.green}">← the client reported executing this chunk</span>` : ""}</dd>
      <dt>this step</dt><dd>action ${c.index + 1} / ${c.n}</dd>
      <dt>action[0:12]</dt><dd>${c.action_head ? c.action_head.map((v) => num(v, 3)).join(", ") : "–"}</dd>
      <dt>progress / goal</dt><dd>${c.progress == null ? "–" : num(c.progress, 3)} · e${c.goal_epoch} ${esc(c.goal_id ?? "None")}</dd>
      <dt>PerAction inference</dt><dd>${msText(c.latency_ms)}</dd></dl>`).join("")
      + (ef == null ? `<div class="dim tiny">the client did not report executed_action for this step, so which action of which chunk ran is unknown.</div>` : "");
  }
  // the rows of the "near" list: { s: step, h: heading html, t: text }
  function nearItems(d) {
    const items = [];
    for (const e of d.events || []) items.push({ s: e.step,
      h: `<span class="kind sev${Math.min(3, e.severity)}">◆ ${esc(e.label || e.kind)}</span>`,
      t: e.text || Object.entries(e.payload || {}).map(([k, v]) => `${k}=${v}`).join("  ") });
    for (const x of d.surprises || []) items.push({ s: x.step,
      h: `<span class="kind" style="color:${C.red};font-weight:600">┃ ${esc(x.label)} raised</span>`,
      t: Object.entries(x.payload || {}).map(([k, v]) => `${k}=${v}`).join("  ") });
    items.push(...nearCommands(d));
    for (const g of d.goals || []) items.push({ s: g.step, h: `<span class="kind" style="color:${epochColor(g.epoch)}">■ goal e${g.epoch}</span>`, t: `${g.text ?? "None"} · by ${g.issuer}${g.carry ? " · set before this session" : ""}` });
    return items;
  }
  function nearCommands(d) {
    const rpt = new Map((d.reports || []).map((x) => [x.cmd_id, x]));
    return (d.commands || []).map((c) => {
      const rr = rpt.get(c.id);
      return { s: c.known ?? c.step, h: `<span class="kind">▼ ${esc(c.issuer)}→${esc(c.kind)}</span>`, t: `${JSON.stringify(c.args)}${rr ? `  → ${rr.status} ${rr.detail || ""}` : "  (no report)"}` };
    });
  }
  function renderNear(step) {
    const d = S.data; if (!d) return;
    const W = 45, items = nearItems(d);
    const near = items.filter((x) => Math.abs(x.s - step) <= W).sort((a, b) => b.s - a.s);
    const list = near.length ? near : items.filter((x) => x.s <= step).sort((a, b) => b.s - a.s).slice(0, 6);
    const html = list.map((x) => `<li data-step="${x.s}"><span class="h">${x.h}<span class="dim">step ${x.s}${x.s !== step ? ` (${x.s > step ? "+" : ""}${x.s - step})` : ""}</span></span><span class="txt">${esc(x.t || "")}</span></li>`).join("")
      || `<li class="empty">no events / commands / cognition_sys2 within ${W} steps of this one</li>`;
    if ($("near-list")._h !== html) { $("near-list")._h = html; $("near-list").innerHTML = html; }
  }
  $("near-list").addEventListener("click", (e) => { const li = e.target.closest("li[data-step]"); if (li) lock(+li.dataset.step); });

  /* cognition_sys2 beside the picture: the wake-ups / replies (say) / decisions (the commands it issued) / reports
   * of this frame and before; when a past step is locked, the few that follow right after it are appended */
  // the wake-ups and replies of the cognition_sys2
  function sys2Wakes(d) {
    const items = [];
    for (const e of d.events || []) {
      if (e.kind === "presence") continue;
      const say = e.kind === "say";
      // fields already in the label and long values such as keyframes / sequences are not listed again
      const facts = Object.entries(e.payload || {})
        .filter(([k, v]) => !["reason", "signal", "phase", "gate"].includes(k) && String(v).length <= 24);
      items.push({ s: e.step, cls: say ? "say" : "wake", h: say ? "reply" : `wake · ${e.label || e.kind}`,
        t: e.text || (say ? "" : facts.map(([k, v]) => `${k}=${v}`).join("  ")) });
    }
    return items;
  }
  // the commands it issued, with their reports
  function sys2Decisions(d) {
    const rpt = new Map((d.reports || []).map((x) => [x.cmd_id, x])), items = [];
    for (const c of d.commands || []) {
      if (c.issuer !== "cognition_sys2") continue;
      const rr = rpt.get(c.id);
      items.push({ s: c.known ?? c.step, cls: "cmd", h: `decision · ${c.kind}`, t: Object.keys(c.args || {}).length ? JSON.stringify(c.args) : "",
        r: rr ? (rr.status === "ok" ? "ok" : "bad") : null, rt: rr ? `→ ${rr.status}${rr.detail ? " " + rr.detail : ""}` : "→ no report yet" });
    }
    return items;
  }
  function renderSys2(step) {
    const d = S.data; if (!d) return;
    const items = [...sys2Wakes(d), ...sys2Decisions(d)];
    // within one step, sorted in reverse order of occurrence: wake-up → reply → decision
    const rank = { cmd: 0, say: 1, wake: 2 };
    items.sort((a, b) => (b.s - a.s) || (rank[a.cls] - rank[b.cls]));
    const after = items.filter((x) => x.s > step && x.s - step <= 150).slice(-3);
    const before = items.filter((x) => x.s <= step).slice(0, 10);
    const cur = new Set([before.find((x) => x.cls === "say"), before.find((x) => x.cls === "cmd")]);
    const li = (x, extra) => `<li data-step="${x.s}" class="${x.cls}${extra}"><span class="h"><span class="kind">${esc(x.h)}</span>` +
      `<span class="dim">step ${x.s}${x.s !== step ? ` (${x.s > step ? "+" : ""}${x.s - step})` : ""}</span></span>` +
      (x.t ? `<span class="txt">${esc(x.t)}</span>` : "") + (x.rt ? `<span class="rpt ${x.r || "dim"}">${esc(x.rt)}</span>` : "") + "</li>";
    const html = after.map((x) => li(x, " future")).join("")
      + (after.length ? `<li class="now">▲ after this frame · step ${step} · before ▼</li>` : "")
      + (before.map((x) => li(x, cur.has(x) ? " cur" : "")).join("") || `<li class="empty">no cognition_sys2 reply or decision at or before step ${step}</li>`);
    if ($("sys2-list")._h !== html) { $("sys2-list")._h = html; $("sys2-list").innerHTML = html; }
  }
  $("sys2-list").addEventListener("click", (e) => { const li = e.target.closest("li[data-step]"); if (li) lock(+li.dataset.step); });

  function renderStages() {
    const d = S.data; if (!d) return;
    const reqs = d.requests || [], by = {};
    for (const q of reqs) for (const [k, v] of Object.entries(q.stages)) (by[k] = by[k] || []).push(v);
    const totals = reqs.map((q) => q.ms), sum = totals.reduce((a, b) => a + b, 0) || 1;
    const rows = Object.entries(by).map(([k, v]) => ({ k, p50: pct(v, .5), p95: pct(v, .95), max: Math.max(...v), share: v.reduce((a, b) => a + b, 0) / sum })).sort((a, b) => b.share - a.share);
    const html = rows.length ? `<table class="tbl"><thead><tr><th>stage</th><th class="num">p50</th><th class="num">p95</th><th class="num">max</th><th class="num">share</th></tr></thead><tbody>` +
      [{ k: "whole request", p50: pct(totals, .5), p95: pct(totals, .95), max: Math.max(...totals), share: 1 }, ...rows].map((x) =>
        `<tr class="${x.share > .5 && x.k !== "whole request" ? "hot" : ""}"><td>${esc(x.k)}</td><td class="num">${msText(x.p50)}</td><td class="num">${msText(x.p95)}</td><td class="num">${msText(x.max)}</td><td class="num">${(x.share * 100).toFixed(0)}%</td></tr>`).join("") + "</tbody></table>"
      : `<div class="empty">no request trace yet</div>`;
    if ($("stage-table")._h !== html) { $("stage-table")._h = html; $("stage-table").innerHTML = html; }
  }
  // [label, value] of the system panel
  function sysPairs(cb, ctl, tele) {
    return [
      ["source", S.session?.source || "in-process"],
      ["control.lane", ctl.lane ? `${ctl.lane.source}(${ctl.lane.reason || ctl.lane.issuer})` : "–"],
      ["control.action", ctl.action ? `${ctl.action.source}${ctl.action.source !== ctl.action.selected ? " (fallback)" : ""} · step ${ctl.action.start_step}` : "–"],
      ["policy.output", cb.present ? `step ${cb.step}` : "no output"],
      ["Δ_vis", cb.vision_error == null ? "–" : num(cb.vision_error, 3)],
      ["state_error", cb.state_error == null ? "–" : num(cb.state_error, 4)],
      ...(tele ? Object.entries(tele.values).slice(0, 6).map(([k, v]) => [k, num(v, 2)]) : []),
    ];
  }
  function renderSys() {
    const L = S.live; if (!L) return;
    const cb = L.policy || {}, ctl = L.control || {}, tele = (L.diagnostics || {}).telemetry;
    const task = ctl.task;
    $("task-status").textContent = task ? `Task: ${task.text} · ${task.status}/${task.phase}${task.reason ? " · " + task.reason : ""}` : "Task: —";
    $("sys-kv").innerHTML = sysPairs(cb, ctl, tele).map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("");
    const mb = $("lane-badge"), src = ctl.lane ? ctl.lane.source : "–";
    mb.textContent = `LANE ${src}${ctl.lane && ctl.lane.source !== "policy" ? " · " + ctl.lane.issuer : ""}`;
    mb.className = "badge mono" + (src !== "policy" && src !== "–" ? " hold" : "");
    $("chan-tbl").querySelector("tbody").innerHTML = (L.channels || []).map((c) => {
      const readers = (c.readers || []).map((x) => `${x.name}:${x.lag}${x.gap ? "(gap)" : ""}`).join(" ") || "–";
      return `<tr><td>${esc(c.name)}</td><td class="num">${c.n}</td><td class="num">${c.total}</td><td>${c.n ? `${c.oldest_step}..${c.newest_step}` : "–"}</td><td>${esc(readers)}</td></tr>`;
    }).join("");
  }

  /* ================================================================ WS */
  function rpc(op, payload = {}, timeoutMs = 5000) {
    return new Promise((resolve) => {
      if (!S.ws || S.ws.readyState !== 1) return resolve(null);
      const req = S.reqId++; S.pending.set(req, resolve);
      S.ws.send(JSON.stringify({ op, req, ...payload }));
      setTimeout(() => { if (S.pending.has(req)) { S.pending.delete(req); resolve(null); } }, timeoutMs);
    });
  }
  function connect() {
    const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
    S.ws = ws;
    ws.onopen = () => { S.retry = 0; badge(true); };
    ws.onclose = () => { badge(false); S.retry = Math.min(S.retry + 1, 8); setTimeout(connect, 300 * S.retry); };
    ws.onerror = () => { try { ws.close(); } catch { /* */ } };
    ws.onmessage = (m) => {
      lagSeen(m.data.length);
      let o; try { o = JSON.parse(m.data); } catch { return; }
      if (o && o.op === "reply") { const cb = S.pending.get(o.req); S.pending.delete(o.req); if (cb) cb(o.result); return; }
      apply(o);
    };
  }
  /* stall diagnosis: when the pushes have a gap > 1.5 s or the main thread is held > 1 s, report it to the backend
   * after recovery, to be written into apexio_console.jsonl */
  const LAG = { last: performance.now(), tick: performance.now(), gap: 0, size: 0 };
  function lagSeen(size) {
    const now = performance.now();
    if (now - LAG.last > 1500) lagReport("push_gap", now - LAG.last, size);
    LAG.last = now;
  }
  function lagReport(kind, ms, size) {
    if (S.ws && S.ws.readyState === 1)
      S.ws.send(JSON.stringify({ op: "lag", kind, ms: Math.round(ms), size, hidden: document.hidden, step: S.data && S.data.head_step }));
  }
  setInterval(() => {
    const now = performance.now(), late = now - LAG.tick - 250;
    if (late > 1000) lagReport("main_thread_blocked", late, 0);
    LAG.tick = now;
  }, 250);
  function badge(on) { const b = $("conn-badge"); b.textContent = !on ? "OFFLINE" : S.replay ? "REPLAY" : "LIVE"; b.className = "badge " + (on ? "on" : "off"); }
  function apply(o) {
    if (!o || !(o.stream || (o.delta && S.data))) return;
    const d = o.stream || merge(S.data, o.delta);
    if (d.session !== S.sess) { S.sess = d.session; S.stepCache.clear(); S.locked = null; S.follow = true; syncLiveBtn(); }
    S.data = d; S.live = o.live; S.session = o.session; S.D = derive(S.data);
    if (!S.drag) draw();
    renderTop(); renderSys(); renderTrigCfg(); refreshInspect(false);
  }

  /* ================================================================ operator */
  async function sendText(t) {
    // An empty string / whitespace is handed to the backend: TaskRouter treats it as clear_goal.
    t = (t || "").trim();
    const st = $("operator-status"), btn = $("send-btn");
    st.textContent = "sending…"; btn.disabled = true;
    try {
      const ack = await rpc("input", { text: t });
      st.textContent = ack ? (ack.kind === "clear_goal" ? "clear_goal sent" : `sent ${ack.via}:${ack.kind} @ step ${ack.step}`) : "send failed";
      if (ack) $("text-input").value = "";
    } finally { btn.disabled = false; setTimeout(() => { st.textContent = "idle"; }, 2500); }
  }
  document.querySelectorAll(".task-btn").forEach((b) => {
    b.onclick = async () => {
      const ack = await rpc("task", { action: b.dataset.task });
      $("operator-status").textContent = ack && !ack.error ? "task request sent; the result shows in the task status" : "task request failed";
    };
  });
  $("send-btn").onclick = () => sendText($("text-input").value);

  /* Presence marker: person enters / person leaves. Only writes one evt (presence), which lands in the recording
   * and the experiment session; it does not drive the cognition_sys2. */
  async function sendMark(mark) {
    const st = $("operator-status");
    const ack = await rpc("presence", { mark });
    st.textContent = ack && !ack.error
      ? `recorded ${mark === "enter" ? "person in" : "person out"} @ step ${ack.step}`
      : `mark failed${ack && ack.error ? ": " + ack.error : ""}`;
    setTimeout(() => { st.textContent = "idle"; }, 2500);
  }
  document.querySelectorAll("[data-mark]").forEach((b) => { b.onclick = () => sendMark(b.dataset.mark); });
  document.querySelectorAll("[data-ctl]").forEach((b) => {
    b.onclick = async () => {
      const kind = b.dataset.ctl, st = $("operator-status");
      if (kind === "estop_release" && !confirm("Release the e-stop latch? The robot keeps holding; resuming is a separate step.")) return;
      const ack = await rpc("control", { kind });
      st.textContent = ack && !ack.error ? `sent cmd:${kind} (result in rpt)` : `send failed${ack && ack.error ? ": " + ack.error : ""}`;
      setTimeout(() => { st.textContent = "idle"; }, 2500);
    };
  });
  $("text-input").addEventListener("keydown", (e) => { if (e.key === "Enter") sendText($("text-input").value); });

  /* trigger thresholds: the input boxes show the values currently in effect in the trigger (meta.trigger_config)
   * and are refreshed from the pushes only while they are not being edited */
  const cfgInputs = [...document.querySelectorAll("[data-cfg]")];
  function renderTrigCfg() {
    const cfg = (S.live || {}).trigger_config, box = $("trig-cfg"), h = JSON.stringify(cfg);
    if (!cfg || box._h === h || box.contains(document.activeElement)) return;
    box._h = h;
    cfgInputs.forEach((i) => { if (cfg[i.dataset.cfg] != null) i.value = cfg[i.dataset.cfg]; });
  }
  async function applyTrigCfg() {
    const st = $("operator-status"), cfg = {};
    cfgInputs.forEach((i) => { if (i.value !== "") cfg[i.dataset.cfg] = Number(i.value); });
    const ack = await rpc("trigger_config", { cfg });
    st.textContent = ack && !ack.error ? "trigger thresholds updated" : `threshold update failed${ack && ack.error ? ": " + ack.error : ""}`;
    if (ack && !ack.error) $("trig-cfg")._h = null;           // the next push fills the values in effect back in
    setTimeout(() => { st.textContent = "idle"; }, 2500);
  }
  $("trig-apply").onclick = applyTrigCfg;
  cfgInputs.forEach((i) => i.addEventListener("keydown", (e) => { if (e.key === "Enter") applyTrigCfg(); }));

  /* ================================================================ speech to text: once recognised, sent directly
   * as an operator instruction */
  // Hold to talk; on release, recognise and send. Key name = KeyboardEvent.key, can be overridden with ?ptt=F2,F8;
  // the device's key must be able to be "held" (a sustained keydown→keyup); a headset button that only sends a
  // momentary media key is taken as an accidental press.
  const PTT_KEYS = new Set((new URLSearchParams(location.search).get("ptt") || "F2").split(","));
  // shorter than this counts as an accidental press: not recognised, not sent
  const MIN_HOLD_MS = 500;
  const M = { rec: null, starting: false, held: false };
  const micStatus = (t, ms = 0) => { $("operator-status").textContent = t; if (ms) setTimeout(() => { $("operator-status").textContent = "idle"; }, ms); };
  async function micStart() {
    M.held = true;
    if (M.rec || M.starting) return;
    if (!navigator.mediaDevices || !window.MediaRecorder) { micStatus("microphone unavailable: open the page on localhost or https", 4000); return; }
    M.starting = true;
    let stream;
    try { stream = await navigator.mediaDevices.getUserMedia({ audio: true }); }
    catch (e) { micStatus(`could not open the microphone: ${e.name}`, 4000); return; }
    finally { M.starting = false; }
    if (!M.held) { stream.getTracks().forEach((t) => t.stop()); micStatus("held too briefly, ignored", 2000); return; }
    const rec = new MediaRecorder(stream), chunks = [], t0 = Date.now();
    rec.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data); };
    rec.onstop = async () => {
      stream.getTracks().forEach((t) => t.stop());
      $("mic-btn").classList.remove("rec"); $("mic-btn").textContent = "Hold to talk";
      if (Date.now() - t0 < MIN_HOLD_MS || !chunks.length) { micStatus("held too briefly, ignored", 2000); return; }
      micStatus("processing…");
      const blob = new Blob(chunks, { type: rec.mimeType });
      const audio = await new Promise((ok) => { const fr = new FileReader(); fr.onload = () => ok(String(fr.result).split(",")[1] || ""); fr.readAsDataURL(blob); });
      const res = await rpc("asr", { audio, mime: rec.mimeType }, 35000);
      if (!res || res.error) { micStatus(`transcription failed${res && res.error ? ": " + res.error : ""}`, 4000); return; }
      if (res.sent) { micStatus(`sent the recording to the cognition_sys2 @ step ${res.sent.step}`, 2500); return; }
      if (!res.text) { micStatus("no speech recognized", 2500); return; }
      const box = $("text-input"); box.value = box.value.trim() ? `${box.value.trim()} ${res.text}` : res.text;
      sendText(box.value);
    };
    rec.start(); M.rec = rec;
    $("mic-btn").classList.add("rec"); $("mic-btn").textContent = "Release to send"; micStatus("recording… release to send");
  }
  function micStop() { M.held = false; const r = M.rec; M.rec = null; if (r && r.state !== "inactive") r.stop(); }
  const mic = $("mic-btn");
  mic.addEventListener("pointerdown", (e) => { if (e.button) return; mic.setPointerCapture(e.pointerId); micStart(); });
  mic.addEventListener("pointerup", micStop);
  mic.addEventListener("pointercancel", micStop);
  // after switching away from the window no keyup arrives; do not keep recording
  window.addEventListener("blur", micStop);
  window.addEventListener("keydown", (e) => {
    if (!PTT_KEYS.has(e.key)) return;
    e.preventDefault(); if (!e.repeat) micStart();
  });
  window.addEventListener("keyup", (e) => { if (PTT_KEYS.has(e.key)) { e.preventDefault(); micStop(); } });
  function setRoute(mode) {
    $("route-badge").textContent = `ROUTE ${mode === "event" ? "system.event" : "control.command"}`;
  }

  window.addEventListener("resize", draw);
  connect();
  fetch("/api/meta").then((r) => r.json()).then((m) => {
    setRoute(m.task_mode || "passthrough");
    S.replay = m.mode === "replay";
    if (S.replay) { document.querySelector(".operator-bar").style.display = "none"; badge(true); }  // a recording: nothing to command
  }).catch(() => {});
  draw();
})();
