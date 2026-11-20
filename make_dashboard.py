"""Generate a self-contained dashboard.html from versions/*.json.

No server, no CDN: open the file directly in a browser.
"""
import datetime
import json
from pathlib import Path

WORK = Path(__file__).resolve().parent
VERSIONS = WORK / "versions"

TEMPLATE = r"""<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FloorSet 版本看板</title>
<style>
  :root { --ink:#1c1f23; --muted:#6b7280; --line:#e5e7eb; --bg:#fbfbfa; --accent:#8a2b2b; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--ink);
         font:14px/1.55 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif; }
  header { padding:26px 32px 14px; border-bottom:1px solid var(--line); }
  h1 { margin:0 0 4px; font-size:21px; letter-spacing:.2px; }
  .sub { color:var(--muted); font-size:12.5px; }
  main { padding:8px 32px 60px; max-width:1180px; }
  section { margin-top:26px; }
  h2 { font-size:15px; font-weight:600; margin:0 0 10px; }
  .hint { color:var(--muted); font-size:12px; margin:-4px 0 10px; }
  .cards { display:grid; grid-template-columns:repeat(auto-fill,minmax(230px,1fr)); gap:10px; }
  .card { border:1px solid var(--line); background:#fff; border-radius:8px; padding:11px 13px;
          cursor:pointer; transition:box-shadow .15s, border-color .15s; }
  .card:hover { border-color:#c9ccd2; }
  .card.on { border-color:var(--accent); box-shadow:0 0 0 2px rgba(138,43,43,.12); }
  .card .id { font-weight:650; font-size:13px; }
  .card .nm { color:var(--muted); font-size:12px; margin:2px 0 8px; min-height:32px; }
  .card .sc { font-size:22px; font-weight:650; letter-spacing:-.3px; }
  .card .meta { color:var(--muted); font-size:11.5px; margin-top:3px; }
  .bad { color:#a4262c; } .good { color:#1d6f42; }
  .panel { border:1px solid var(--line); background:#fff; border-radius:8px; padding:12px 14px; }
  .row { display:flex; gap:18px; flex-wrap:wrap; }
  .row > div { flex:1 1 420px; min-width:320px; }
  select { font:inherit; padding:3px 7px; border:1px solid var(--line); border-radius:5px; background:#fff; }
  table { border-collapse:collapse; width:100%; font-size:12.5px; }
  th,td { text-align:right; padding:4px 8px; border-bottom:1px solid var(--line); }
  th:first-child, td:first-child { text-align:left; }
  th { color:var(--muted); font-weight:500; }
  .legend { display:flex; gap:14px; flex-wrap:wrap; font-size:12px; color:var(--muted); margin-top:6px; }
  .dot { display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:5px; vertical-align:1px; }
  footer { color:var(--muted); font-size:11.5px; padding:0 32px 40px; max-width:1180px; }
  code { background:#f1f2f4; padding:1px 5px; border-radius:4px; font-size:12px; }
  .fx { font-size:15px; line-height:1.9; font-family:"Cambria Math","Times New Roman",serif; }
  .fx .big { font-size:17px; }
  .fx .op { color:var(--muted); margin:0 4px; }
  .fx .muted { color:var(--muted); font-size:12.5px; font-family:inherit; }
  h3 { font-size:13px; font-weight:600; margin:18px 0 6px; }
  table.ft { margin-bottom:4px; }
  table.ft th, table.ft td { text-align:left; vertical-align:top; }
  table.ft td:nth-child(1) { white-space:nowrap; font-weight:600; }
  table.ft td:nth-child(2) { font-family:"Cambria Math","Consolas",monospace; font-size:12px; }
  table.ft td:nth-child(3) { color:#40454c; }
</style>
</head>
<body>
<header>
  <h1>FloorSet 版本看板</h1>
  <div class="sub" id="sub"></div>
</header>
<main>
  <section id="formula">
    <h2>评分公式</h2>
    <div class="hint">每个 test case 独立算一个 <code>cost</code>，最后按块数加权平均。所有本地数字都把 RuntimeFactor 钉成 1.0。</div>
    <div class="panel">
      <div class="fx">
        cost<sub>c</sub> =
        <span class="big">(1 + α·(ΔHPWL + ΔArea))</span>
        <span class="op">×</span>
        <span class="big">exp(β·V<sub>rel</sub>)</span>
        <span class="op">×</span>
        <span class="big">max(0.7, R<sup>γ</sup>)</span>
      </div>
      <div class="fx" style="margin-top:6px">
        cost<sub>c</sub> = M = 10 &nbsp;&nbsp;<span class="muted">（只要有任何一个硬约束被违反 → 直接判 10 分）</span>
      </div>
      <div class="fx" style="margin-top:14px">
        总评分 = <span class="big">Σ<sub>c</sub> cost<sub>c</sub> · exp(n<sub>c</sub>/12)</span>
        &nbsp;/&nbsp; <span class="big">Σ<sub>c</sub> exp(n<sub>c</sub>/12)</span>
      </div>

      <h3>系数</h3>
      <table class="ft">
        <thead><tr><th>符号</th><th>值</th><th>含义 / 为什么是这个值</th></tr></thead>
        <tbody>
          <tr><td>α</td><td>0.5</td><td>质量项的权重。<b>ΔHPWL 或 ΔArea 每恶化 1%（相对 GT），cost 只涨 0.5%</b>，所以两个 gap 要一起看；单看一个会误判。</td></tr>
          <tr><td>β</td><td>2.0</td><td>软约束的惩罚指数。<b>V_rel = 0.35 就已经把 cost 乘了 e<sup>0.7</sup> ≈ 2.01</b>，是单项里最狠的。这就是为什么 V 从 0.34 降到 0.17 比 HPWL 优化更值钱。</td></tr>
          <tr><td>γ</td><td>0.3</td><td>运行时间的次线性指数（跑了 10 倍慢只乘 2 倍）。</td></tr>
          <tr><td>M</td><td>10.0</td><td>不可行罚分，且可行解被压在 9.999999 以下 —— 任何可行解都严格优于不可行。</td></tr>
          <tr><td>exp(n/12)</td><td>—</td><td>按块数的加权。<b>n=112 的 case 权重 ≈ 11000，n=21 的只有 6</b>，所以 20 个大 case 就占了总分约 80%。优化必须盯大 case。</td></tr>
        </tbody>
      </table>

      <h3>各项怎么算</h3>
      <table class="ft">
        <thead><tr><th>符号</th><th>定义</th><th>注意</th></tr></thead>
        <tbody>
          <tr><td>ΔHPWL</td><td>(HPWL − HPWL<sub>GT</sub>) / HPWL<sub>GT</sub></td><td>基线就是 GT 自己的线长，所以<b>不可能为负</b>；负值被 clamp 成 0，"比 GT 好"不给分。</td></tr>
          <tr><td>HPWL</td><td>Σ<sub>b2b</sub> w<sub>ij</sub>(|Δc<sub>x</sub>|+|Δc<sub>y</sub>|) + Σ<sub>p2b</sub> w<sub>ip</sub>(|c<sub>ix</sub>−x<sub>p</sub>|+|c<sub>iy</sub>−y<sub>p</sub>|)</td><td>块用<b>中心</b>，引脚用自身坐标；权重 w 全都来自输入。</td></tr>
          <tr><td>ΔArea</td><td>(bbox − bbox<sub>GT</sub>) / bbox<sub>GT</sub></td><td>bbox = (max(x+w) − min x)·(max(y+h) − min y)，即<b>外包矩形的面积</b>，不是块面积之和。同样 clamp 到 ≥0。</td></tr>
          <tr><td>V<sub>rel</sub></td><td>(V<sub>boundary</sub> + V<sub>grouping</sub> + V<sub>MIB</sub>) / N<sub>soft</sub></td><td>归一化到 [0,1]，见下。</td></tr>
          <tr><td>N<sub>soft</sub></td><td>n<sub>boundary</sub> + Σ<sub>group</sub>(|G|−1) + Σ<sub>mib</sub>(|M|−1)</td><td>每组的最坏违约数。fixed / preplaced <b>不</b>计入（它们是硬约束）。</td></tr>
          <tr><td>R</td><td>本方案运行时间 / 该 case 全体提交的中位运行时间</td><td>本地评测没有跨提交中位，所以统一取 R = 1.0。排行榜上越快越占便宜，但有 0.7 的地板。</td></tr>
        </tbody>
      </table>

      <h3>三类软约束</h3>
      <table class="ft">
        <thead><tr><th>约束</th><th>违反的判定</th><th>性质</th></tr></thead>
        <tbody>
          <tr><td>boundary</td><td>块必须与指定边<b>相交</b>。code 的位：1=左 2=右 4=上 8=下，5/6/9/10 是四个角（要求两条边）</td><td>纯位置性质，在序列对里有精确的排序等价（见 docs/08 §4.2）</td></tr>
          <tr><td>grouping</td><td>同 cluster 的块并集必须是<b>单连通多边形</b>（`unary_union` 不能是多块）</td><td>要求成员相邻贴边，是<b>邻接</b>性质</td></tr>
          <tr><td>MIB</td><td>同组块必须<b>形状完全相同</b>(w,h)</td><td>只和尺寸有关，和位置无关</td></tr>
        </tbody>
      </table>

      <h3>三个硬约束（违反 = 直接 10 分）</h3>
      <table class="ft">
        <thead><tr><th>约束</th><th>判定</th></tr></thead>
        <tbody>
          <tr><td>无重叠</td><td>任意两块交集面积 &gt; 1e-6 就算违规（贴边不算）</td></tr>
          <tr><td>面积容差</td><td>软块 |w·h − a| / a ≤ 1%。fixed / preplaced 不查这条（它们查下面的精确尺寸）</td></tr>
          <tr><td>固定尺寸 / 预放置</td><td>fixed-shape：(w,h) 与输入一致（1e-4）；preplaced：(x,y,w,h) <b>全部</b>与输入一致</td></tr>
        </tbody>
      </table>
    </div>
  </section>
  <section>
    <h2>版本</h2>
    <div class="hint">点卡片切换「当前版本」；下面的散点图 / 违约图跟着当前版本走。</div>
    <div class="cards" id="cards"></div>
    <div class="panel" style="margin-top:12px"><div id="chartVersions"></div></div>
  </section>

  <section>
    <h2>cost 随规模变化</h2>
    <div class="hint">每条线是一个版本；越靠下越好。10 分线 = 不可行。</div>
    <div class="panel"><div id="chartCostN"></div><div class="legend" id="legendCost"></div></div>
  </section>

  <section>
    <h2>因子散点：HPWL gap × Area gap</h2>
    <div class="hint">每个点是一个 test case；点越靠左下越好，尺寸 ∝ 软约束违反比例，颜色 = cost。</div>
    <div class="panel"><div id="chartScatter"></div><div class="legend" id="legendScatter"></div></div>
  </section>

  <section>
    <h2>违约来源</h2>
    <div class="hint">每个版本把 100 个 case 的三类软约束违约数累加；v0 没有分项数据。</div>
    <div class="panel"><div id="chartViol"></div><div class="legend" id="legendViol"></div></div>
  </section>

  <section>
    <h2>版本对比</h2>
    <div class="hint">选两个版本，看每个 case 的 cost 变化，按变差排序。</div>
    <div class="panel">
      <div style="margin-bottom:10px">
        <select id="selA"></select> <span style="color:var(--muted)">→</span> <select id="selB"></select>
      </div>
      <div id="diff"></div>
    </div>
  </section>
</main>
<footer>
  数据来自 <code>work/versions/*.json</code>；新增版本：<code>python run_eval.py --optimizer ... --id vN --name "..."</code>，
  然后 <code>python make_dashboard.py</code> 重新生成本页。
</footer>

<script>
const DATA = __DATA__;
const V = DATA.versions, C = DATA.cases;
const COLORS = ["#8a2b2b","#2b6a8a","#3f7d3f","#8a6a2b","#6a2b8a","#2b8a7a","#8a2b5e","#555b66"];
const NS = "http://www.w3.org/2000/svg";

function svgIn(host, w, h) {
  const s = document.createElementNS(NS, "svg");
  s.setAttribute("viewBox", `0 0 ${w} ${h}`);
  s.setAttribute("width", "100%"); s.setAttribute("height", h);
  s.style.display = "block";
  host.innerHTML = ""; host.appendChild(s);
  return s;
}
function add(s, tag, a, text) {
  const e = document.createElementNS(NS, tag);
  for (const k in a) e.setAttribute(k, a[k]);
  if (text !== undefined) e.textContent = text;
  s.appendChild(e); return e;
}
function axes(s, w, h, pad, xmin, xmax, ymin, ymax, xlab, ylab, fmtX, fmtY) {
  const X = v => pad.l + (v - xmin) / (xmax - xmin || 1) * (w - pad.l - pad.r);
  const Y = v => h - pad.b - (v - ymin) / (ymax - ymin || 1) * (h - pad.t - pad.b);
  for (let i = 0; i <= 4; i++) {
    const yv = ymin + (ymax - ymin) * i / 4, y = Y(yv);
    add(s, "line", {x1: pad.l, x2: w - pad.r, y1: y, y2: y, stroke: "#eee", "stroke-width": 1});
    add(s, "text", {x: pad.l - 6, y: y + 4, "text-anchor": "end", "font-size": 10, fill: "#8b8f96"},
        fmtY ? fmtY(yv) : yv.toFixed(1));
  }
  for (let i = 0; i <= 4; i++) {
    const xv = xmin + (xmax - xmin) * i / 4, x = X(xv);
    add(s, "line", {x1: x, x2: x, y1: h - pad.b, y2: h - pad.b + 4, stroke: "#c9ccd2"});
    add(s, "text", {x: x, y: h - pad.b + 16, "text-anchor": "middle", "font-size": 10, fill: "#8b8f96"},
        fmtX ? fmtX(xv) : xv.toFixed(1));
  }
  if (xlab) add(s, "text", {x: (w + pad.l - pad.r) / 2, y: h - 4, "text-anchor": "middle",
                            "font-size": 11, fill: "#6b7280"}, xlab);
  if (ylab) add(s, "text", {x: 12, y: (h - pad.b + pad.t) / 2, "text-anchor": "middle",
                            "font-size": 11, fill: "#6b7280",
                            transform: `rotate(-90 12 ${(h - pad.b + pad.t) / 2})`}, ylab);
  return {X, Y};
}
function costColor(c) {
  if (c >= 9.999) return "#b3b3b3";
  const t = Math.max(0, Math.min(1, (c - 0.9) / 3.0));
  const r = Math.round(40 + t * 175), g = Math.round(140 - t * 110), b = Math.round(90 - t * 60);
  return `rgb(${r},${g},${b})`;
}

/* ---------- cards ---------- */
let focus = V.length ? V[V.length - 1].id : null;
function renderCards() {
  const host = document.getElementById("cards");
  host.innerHTML = "";
  V.forEach((v, i) => {
    const d = document.createElement("div");
    d.className = "card" + (v.id === focus ? " on" : "");
    const feas = v.num_feasible, cls = feas === 100 ? "good" : (feas === 0 ? "bad" : "");
    d.innerHTML = `<div class="id">${v.id} · ${v.name}</div>
      <div class="nm">${(v.notes || "").slice(0, 90)}</div>
      <div class="sc ${cls}">${v.total_score.toFixed(3)}</div>
      <div class="meta">可行 ${feas}/100 · 平均 ${(v.avg_runtime * 1000).toFixed(0)} ms ·
        ${v.git ? "git " + v.git : "no git"}</div>`;
    d.onclick = () => { focus = v.id; renderCards(); drawScatter(); };
    host.appendChild(d);
  });
}

/* ---------- version bars ---------- */
function drawVersions() {
  const host = document.getElementById("chartVersions");
  const w = 900, h = 190, pad = {l: 40, r: 14, t: 12, b: 34};
  const s = svgIn(host, w, h);
  const {X, Y} = axes(s, w, h, pad, -0.5, V.length - 0.5, 0, 10.5, "", "total score",
                      () => "", v => v.toFixed(0));
  add(s, "line", {x1: pad.l, x2: w - pad.r, y1: Y(1), y2: Y(1), stroke: "#cfd3d9", "stroke-dasharray": "3 3"});
  add(s, "text", {x: w - pad.r - 2, y: Y(1) - 5, "text-anchor": "end", "font-size": 10, fill: "#8b8f96"}, "1.0 = 完美");
  const bw = Math.min(58, (w - pad.l - pad.r) / V.length * 0.55);
  V.forEach((v, i) => {
    const x = X(i), y = Y(Math.min(10, v.total_score));
    add(s, "rect", {x: x - bw / 2, y: y, width: bw, height: Y(0) - y, rx: 3,
                    fill: v.num_feasible === 100 ? "#8a2b2b" : "#b9a3a3", opacity: v.id === focus ? 1 : 0.55});
    add(s, "text", {x: x, y: y - 6, "text-anchor": "middle", "font-size": 11, fill: "#1c1f23"},
        v.total_score.toFixed(2));
    add(s, "text", {x: x, y: h - pad.b + 16, "text-anchor": "middle", "font-size": 10, fill: "#8b8f96"}, v.id);
  });
}

/* ---------- cost vs n ---------- */
function drawCostN() {
  const host = document.getElementById("chartCostN");
  const w = 900, h = 340, pad = {l: 46, r: 16, t: 14, b: 40};
  const s = svgIn(host, w, h);
  const {X, Y} = axes(s, w, h, pad, 20, 122, 0, 10.5, "block count n", "cost", v => v.toFixed(0), v => v.toFixed(1));
  add(s, "line", {x1: pad.l, x2: w - pad.r, y1: Y(1), y2: Y(1), stroke: "#cfd3d9", "stroke-dasharray": "3 3"});
  V.forEach((v, i) => {
    const cs = C[v.id] || [];
    const pts = cs.map(c => `${X(c.n)},${Y(Math.min(10, c.cost))}`).join(" ");
    add(s, "polyline", {points: pts, fill: "none", stroke: COLORS[i % COLORS.length],
                        "stroke-width": v.id === focus ? 2.2 : 1.2, opacity: v.id === focus ? 1 : 0.65});
  });
  const lg = document.getElementById("legendCost");
  lg.innerHTML = V.map((v, i) =>
    `<span><span class="dot" style="background:${COLORS[i % COLORS.length]}"></span>${v.id} ${v.name}</span>`).join("");
}

/* ---------- scatter ---------- */
function drawScatter() {
  const host = document.getElementById("chartScatter");
  const cs = C[focus] || [];
  const w = 900, h = 340, pad = {l: 50, r: 18, t: 14, b: 42};
  const xmax = Math.max(0.5, Math.min(4, Math.max(...cs.map(c => c.hpwl_gap)) * 1.05));
  const ymax = Math.max(0.3, Math.min(2, Math.max(...cs.map(c => c.area_gap)) * 1.05));
  const s = svgIn(host, w, h);
  const {X, Y} = axes(s, w, h, pad, 0, xmax, 0, ymax, "HPWL gap", "area gap",
                      v => v.toFixed(2), v => v.toFixed(2));
  cs.forEach(c => {
    const x = X(Math.max(0, Math.min(xmax, c.hpwl_gap)));
    const y = Y(Math.max(0, Math.min(ymax, c.area_gap)));
    const r = 3 + 10 * Math.min(1, c.v_rel || 0);
    add(s, "circle", {cx: x, cy: y, r: r, fill: costColor(c.cost), "fill-opacity": 0.55,
                      stroke: costColor(c.cost), "stroke-width": 0.7});
    add(s, "title", {}, `${c.idx}: n=${c.n} cost=${c.cost.toFixed(3)} hpwl=${c.hpwl_gap.toFixed(3)} area=${c.area_gap.toFixed(3)} V=${(c.v_rel || 0).toFixed(2)}`);
  });
  add(s, "text", {x: w - pad.r, y: pad.t + 10, "text-anchor": "end", "font-size": 11, fill: "#6b7280"},
      `${focus} · ${cs.length} cases`);
  const lg = document.getElementById("legendScatter");
  lg.innerHTML = `<span>颜色：<span class="dot" style="background:${costColor(1.0)}"></span>cost≈1
      <span class="dot" style="background:${costColor(2.0)}"></span>2
      <span class="dot" style="background:${costColor(4.0)}"></span>4
      <span class="dot" style="background:${costColor(10)}"></span>不可行</span>
      <span>半径 ∝ 软约束违反比例</span>`;
}

/* ---------- violations ---------- */
function drawViol() {
  const host = document.getElementById("chartViol");
  const w = 900, h = 66 + V.length * 44, pad = {l: 210, r: 30, t: 20, b: 26};
  const s = svgIn(host, w, h);
  const tot = V.map(v => {
    const cs = C[v.id] || [];
    const b = cs.reduce((a, c) => a + (c.v_boundary || 0), 0);
    const g = cs.reduce((a, c) => a + (c.v_grouping || 0), 0);
    const m = cs.reduce((a, c) => a + (c.v_mib || 0), 0);
    return {v, b, g, m, t: b + g + m, known: cs.some(c => c.v_boundary !== null && c.v_boundary !== undefined)};
  });
  const xmax = Math.max(1, ...tot.map(t => t.t));
  const X = v => pad.l + v / xmax * (w - pad.l - pad.r);
  // legend note: three stacked categories
  const parts = [["b", "boundary", "#8a2b2b"], ["g", "grouping", "#2b6a8a"], ["m", "mib", "#3f7d3f"]];
  tot.forEach((t, i) => {
    const y = pad.t + i * 44;
    const label = `${t.v.id}  ${t.v.name}`;
    add(s, "text", {x: pad.l - 12, y: y + 14, "text-anchor": "end", "font-size": 11.5, fill: "#1c1f23"},
        label.length > 26 ? label.slice(0, 25) + "…" : label);
    if (!t.known) {
      add(s, "text", {x: pad.l + 2, y: y + 14, "font-size": 10.5, fill: "#9aa0a6"}, "无分项数据");
      return;
    }
    let acc = 0;
    parts.forEach(([k, , col]) => {
      const wd = X(acc + t[k]) - X(acc);
      if (wd > 0.4) add(s, "rect", {x: X(acc), y: y, width: wd, height: 20, fill: col, opacity: 0.88});
      acc += t[k];
    });
    add(s, "text", {x: X(acc) + 7, y: y + 14, "font-size": 10.5, fill: "#6b7280"}, String(t.t));
  });
  document.getElementById("legendViol").innerHTML = parts.map(([, lab, c]) =>
    `<span><span class="dot" style="background:${c}"></span>${lab}</span>`).join("");
}

/* ---------- diff ---------- */
function drawDiff() {
  const a = document.getElementById("selA").value, b = document.getElementById("selB").value;
  const ca = C[a] || [], cb = C[b] || [];
  const map = {}; ca.forEach(c => map[c.idx] = c);
  const rows = cb.map(c => {
    const o = map[c.idx];
    return {idx: c.idx, n: c.n, da: o ? c.cost - o.cost : null, a: o ? o.cost : null, b: c.cost};
  }).filter(r => r.da !== null).sort((x, y) => y.da - x.da);
  const worse = rows.slice(0, 8), better = rows.slice(-8).reverse();
  const fmt = r => `<tr><td>${r.idx}</td><td>${r.n}</td><td>${r.a.toFixed(3)}</td>
      <td>${r.b.toFixed(3)}</td><td class="${r.da > 0 ? "bad" : "good"}">${r.da > 0 ? "+" : ""}${r.da.toFixed(3)}</td></tr>`;
  document.getElementById("diff").innerHTML = `
    <div class="row">
      <div><h3 style="font-size:12.5px;margin:4px 0 6px">变差最多（${a} → ${b}）</h3>
        <table><thead><tr><th>case</th><th>n</th><th>${a}</th><th>${b}</th><th>Δ</th></tr></thead>
        <tbody>${worse.map(fmt).join("")}</tbody></table></div>
      <div><h3 style="font-size:12.5px;margin:4px 0 6px">变好最多</h3>
        <table><thead><tr><th>case</th><th>n</th><th>${a}</th><th>${b}</th><th>Δ</th></tr></thead>
        <tbody>${better.map(fmt).join("")}</tbody></table></div>
    </div>`;
}

function init() {
  document.getElementById("sub").textContent =
    `${V.length} 个版本 · 100 个验证 case · 生成于 ${DATA.generated}`;
  renderCards(); drawVersions(); drawCostN(); drawScatter(); drawViol();
  const selA = document.getElementById("selA"), selB = document.getElementById("selB");
  V.forEach(v => {
    selA.insertAdjacentHTML("beforeend", `<option value="${v.id}">${v.id} ${v.name}</option>`);
    selB.insertAdjacentHTML("beforeend", `<option value="${v.id}">${v.id} ${v.name}</option>`);
  });
  if (V.length > 1) { selA.value = V[V.length - 2].id; selB.value = V[V.length - 1].id; }
  selA.onchange = drawDiff; selB.onchange = drawDiff;
  drawDiff();
}
init();
</script>
</body>
</html>
"""


def main():
    idx = json.loads((VERSIONS / "index.json").read_text(encoding="utf-8"))
    versions, cases = [], {}
    for rec in idx:
        r = json.loads((VERSIONS / f"{rec['id']}.json").read_text(encoding="utf-8"))
        cases[r["id"]] = r["cases"]
        versions.append({k: r[k] for k in
                         ("id", "name", "notes", "date", "total_score", "num_feasible",
                          "avg_runtime", "max_runtime", "git", "optimizer")})
    versions.sort(key=lambda v: v["id"])
    data = {
        "versions": versions,
        "cases": cases,
        "generated": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    html = TEMPLATE.replace("__DATA__", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    out = WORK / "dashboard.html"
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out}  ({out.stat().st_size/1024:.0f} KB, {len(versions)} versions)")


if __name__ == "__main__":
    main()
