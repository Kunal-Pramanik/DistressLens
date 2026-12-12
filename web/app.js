/* Bankruptcy Predictor v2 dashboard. Reads data/results.json. */
const C = { blue: "#257de0", orange: "#f47230", aqua: "#00b894", violet: "#6a4ce2", ink: "#191919", muted: "#8a919b", grid: "#eef0f3", red: "#d93a3b" };
const CONFIG = { displayModeBar: false, responsive: true };
const NAMES = { v1_random_forest: "v1 Random Forest", logistic_regression: "Logistic regression (balanced)",
  random_forest_balanced: "Random Forest (balanced)", lightgbm: "LightGBM (weighted)" };
const COLORS = { v1_random_forest: C.muted, logistic_regression: C.aqua, random_forest_balanced: C.violet, lightgbm: C.blue };
let R = null;
const $ = (id) => document.getElementById(id);
const pct = (v, d = 1) => `${(100 * v).toFixed(d)}%`;
const fmt = (v, d = 2) => (v === null || v === undefined) ? "" : Number(v).toLocaleString("en-IN", { minimumFractionDigits: d, maximumFractionDigits: d });

function layout(extra = {}) {
  return Object.assign({
    margin: { l: 52, r: 16, t: 10, b: 40 }, paper_bgcolor: "white", plot_bgcolor: "white",
    font: { family: "ui-sans-serif, system-ui, sans-serif", size: 12, color: "#5f6670" },
    hoverlabel: { bgcolor: "white", bordercolor: "#e6e8ec", font: { color: C.ink } },
    legend: { orientation: "h", x: 0, y: 1.14, traceorder: "normal" },
    xaxis: { gridcolor: C.grid, zeroline: false }, yaxis: { gridcolor: C.grid, zeroline: false },
  }, extra);
}

function table(el, rows, cols, opts = {}) {
  const head = cols.map(c => `<th class="${c.num ? "num" : ""}">${c.label}</th>`).join("");
  const body = rows.map((r, i) => `<tr class="${[opts.rowClass ? opts.rowClass(r) : "", opts.onClick ? "click" : ""].join(" ")}" data-i="${i}">` +
    cols.map(c => `<td class="${c.num ? "num" : ""}">${c.render ? c.render(r[c.key], r) : (c.num ? fmt(r[c.key], c.d ?? 3) : r[c.key])}</td>`).join("") + "</tr>").join("");
  el.innerHTML = `<table class="tbl"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
  if (opts.onClick) el.querySelectorAll("tbody tr").forEach(tr => tr.addEventListener("click", () => opts.onClick(rows[+tr.dataset.i], tr)));
}

function cm(el, s) {
  el.innerHTML = `<div class="cm">
    <div></div><div class="h">Flagged</div><div class="h">Not flagged</div>
    <div class="rh">Went bankrupt</div><div class="c tp"><b>${s.tp}</b>caught</div><div class="c fn"><b>${s.fn}</b>missed</div>
    <div class="rh">Stayed solvent</div><div class="c fp"><b>${s.fp}</b>false alarms</div><div class="c tn"><b>${s.tn}</b>correctly cleared</div></div>`;
}

function confusion(th) {
  const p = R.test_predictions.p, y = R.test_predictions.y;
  let tp = 0, fp = 0, fn = 0, tn = 0;
  for (let i = 0; i < p.length; i++) {
    const f = p[i] >= th;
    if (y[i]) f ? tp++ : fn++; else f ? fp++ : tn++;
  }
  return { tp, fp, fn, tn, recall: tp / (tp + fn), precision: tp + fp ? tp / (tp + fp) : 0 };
}

/* ---------- header + overview ---------- */
function renderOverview() {
  const f = R.final, v1 = R.reference_v1, m = R.meta, cost = m.cost;
  const c1 = v1.fn * cost.missed_bankruptcy + v1.fp * cost.false_alarm, c2 = f.fn * cost.missed_bankruptcy + f.fp * cost.false_alarm;
  $("meta").innerHTML = `<span><b>${R.audit.rows.toLocaleString("en-IN")}</b> firms</span><span><b>${R.audit.features}</b> financial ratios</span><span>test set <b>${m.test}</b> (${m.test_bankrupt} bankrupt)</span>`;
  const k = [
    ["Bankruptcies caught (test)", `${f.tp} / ${m.test_bankrupt}`, `v1 caught <b>${v1.tp}</b>`],
    ["Recall on bankrupt firms", pct(f.recall), `95% CI ${pct(f.recall_ci95[0], 0)}–${pct(f.recall_ci95[1], 0)} · v1 ${pct(v1.recall)}`],
    ["Expected cost of mistakes", `${pct(1 - c2 / c1, 0)} lower`, `${c2} vs ${c1} cost units (${cost.missed_bankruptcy}:${cost.false_alarm})`],
    ["PR-AUC (ranking quality)", fmt(f.pr_auc, 3), `ROC-AUC ${fmt(f.roc_auc, 3)} · baseline PR-AUC ${fmt(m.test_bankrupt / m.test, 3)}`],
  ];
  $("kpis").innerHTML = k.map(([a, b, c]) => `<div class="kpi"><div class="k">${a}</div><div class="v">${b}</div><div class="s">${c}</div></div>`).join("");
  $("story").innerHTML = `<b>v1 looked ${pct(v1.accuracy)} accurate but caught only ${v1.tp} of ${m.test_bankrupt} firms that went bankrupt.</b>
    With ${pct(R.audit.bankrupt_pct / 100)} of firms bankrupt, a model that never predicts bankruptcy already scores ${pct(1 - R.audit.bankrupt_pct / 100)}.
    v2 compares models by cross-validated PR-AUC, sets the decision threshold by the cost of each mistake, and explains every score:
    it now catches <b>${f.tp} of ${m.test_bankrupt}</b>, at the price of ${f.fp} false alarms out of ${f.fp + f.tn} healthy firms.`;
  cm($("cm-v1"), v1); cm($("cm-v2"), f);
  $("cm-v2-h").innerHTML = `v2: ${NAMES[m.model]}, threshold ${m.threshold} <span class="sub">same test set</span>`;
  $("cm-v1-s").textContent = `Recall ${pct(v1.recall)} · precision ${pct(v1.precision)} · accuracy ${pct(v1.accuracy)}`;
  $("cm-v2-s").textContent = `Recall ${pct(f.recall)} · precision ${pct(f.precision)} · accuracy ${pct(f.accuracy)}`;
  const imp = R.importance.slice().reverse();
  Plotly.react("imp-chart", [{ type: "bar", orientation: "h", x: imp.map(r => r.share), y: imp.map(r => r.feature), marker: { color: C.blue },
    hovertemplate: "%{y}: %{x:.1f}%<extra></extra>" }], layout({ margin: { l: 300, r: 16, t: 10, b: 30 }, xaxis: { gridcolor: C.grid, ticksuffix: "%" }, yaxis: { gridcolor: "white", automargin: true } }), CONFIG);
}

/* ---------- threshold explorer ---------- */
function renderThreshold() {
  const th = +$("thr").value, ratio = +$("ratio").value || 1, s = confusion(th);
  $("thr-v").textContent = th.toFixed(2);
  const cost = s.fn * ratio + s.fp;
  $("thr-stats").innerHTML = [["Recall", pct(s.recall)], ["Precision", pct(s.precision)], ["Caught", `${s.tp} / ${s.tp + s.fn}`],
    ["False alarms", s.fp], ["Expected cost", cost.toLocaleString("en-IN")]].map(([a, b]) => `<div>${a}<b>${b}</b></div>`).join("");
  cm($("cm-live"), s);
  const ts = [], costs = [], rec = [], prec = [];
  for (let t = 0.01; t <= 0.991; t += 0.01) { const q = confusion(t); ts.push(+t.toFixed(2)); costs.push(q.fn * ratio + q.fp); rec.push(q.recall); prec.push(q.precision); }
  const best = ts[costs.indexOf(Math.min(...costs))];
  const marks = (yref) => [
    { type: "line", x0: th, x1: th, yref, y0: 0, y1: 1, line: { color: C.blue, width: 1.5 } },
    { type: "line", x0: R.meta.threshold, x1: R.meta.threshold, yref, y0: 0, y1: 1, line: { color: C.muted, width: 1, dash: "dot" } }];
  Plotly.react("cost-chart", [{ x: ts, y: costs, line: { color: C.orange, width: 2 }, hovertemplate: "threshold %{x}: cost %{y}<extra></extra>" }],
    layout({ showlegend: false, shapes: marks("paper"), xaxis: { title: { text: "threshold" }, gridcolor: C.grid },
      annotations: [{ x: best, y: Math.min(...costs), text: `min on test: ${best}`, showarrow: true, arrowhead: 0, ay: -30, font: { size: 11 } }] }), CONFIG);
  Plotly.react("pr-thr-chart", [
    { x: ts, y: rec, name: "recall", line: { color: C.blue, width: 2 }, hovertemplate: "%{y:.1%}" },
    { x: ts, y: prec, name: "precision", line: { color: C.orange, width: 2 }, hovertemplate: "%{y:.1%}" }],
    layout({ hovermode: "x unified", shapes: marks("paper"), yaxis: { gridcolor: C.grid, tickformat: ".0%", range: [0, 1.02] }, xaxis: { title: { text: "threshold" }, gridcolor: C.grid } }), CONFIG);
}

/* ---------- models ---------- */
function renderModels() {
  table($("cmp-table"), R.comparison, [
    { key: "model", label: "Model", render: v => NAMES[v] + (v === R.meta.model ? ' <span class="pill f">selected</span>' : "") },
    { key: "cv_pr_auc_mean", label: "CV PR-AUC", num: true, render: (v, r) => `${fmt(v, 3)} ± ${fmt(r.cv_pr_auc_std, 3)}` },
    { key: "cv_roc_auc_mean", label: "CV ROC-AUC", num: true },
    { key: "cv_threshold", label: "Cost-based threshold", num: true, d: 2 },
    { key: "test_recall_at_0.5", label: "Test recall @0.5", num: true, render: v => pct(v) },
    { key: "test_recall_at_threshold", label: "Test recall @threshold", num: true, render: v => pct(v) },
    { key: "test_precision_at_threshold", label: "Precision @threshold", num: true, render: v => pct(v) },
    { key: "test_cost_at_threshold", label: "Test cost @threshold", num: true, d: 0 },
  ], { rowClass: r => r.model === R.meta.model ? "best" : "" });
  const tr = Object.entries(R.pr_curves).map(([k, v]) => ({ x: v.recall, y: v.precision, name: NAMES[k], line: { color: COLORS[k], width: k === R.meta.model ? 2.6 : 1.6 },
    hovertemplate: "recall %{x:.0%} · precision %{y:.0%}<extra>" + NAMES[k] + "</extra>" }));
  tr.push({ x: [0, 1], y: [R.meta.test_bankrupt / R.meta.test, R.meta.test_bankrupt / R.meta.test], name: "random guess", line: { color: C.muted, dash: "dot", width: 1 }, hoverinfo: "skip" });
  Plotly.react("pr-chart", tr, layout({ xaxis: { title: { text: "recall" }, tickformat: ".0%", gridcolor: C.grid }, yaxis: { title: { text: "precision" }, tickformat: ".0%", gridcolor: C.grid } }), CONFIG);
}

/* ---------- explain ---------- */
function renderExplain() {
  const th = R.meta.threshold, f = $("filt").value;
  const keep = { flagged: c => c.p >= th, bankrupt: c => c.y === 1, missed: c => c.y === 1 && c.p < th, false: c => c.y === 0 && c.p >= th, all: () => true }[f];
  const rows = R.companies.filter(keep).sort((a, b) => b.p - a.p);
  $("filt-n").textContent = `${rows.length} companies`;
  table($("co-table"), rows, [
    { key: "id", label: "Firm #", num: true, d: 0, render: v => v },
    { key: "p", label: "Risk score", num: true, render: v => `<span class="risk ${v >= th ? "high" : "low"}">${pct(v)}</span>` },
    { key: "p", label: "Model says", render: v => v >= th ? '<span class="pill b">flag</span>' : '<span class="pill s">clear</span>' },
    { key: "y", label: "Actual", render: v => v ? '<span class="pill b">bankrupt</span>' : '<span class="pill s">solvent</span>' },
    { key: "reasons", label: "Top driver", render: v => v[0].feature },
  ], { onClick: (r, tr) => selectCompany(r, tr) });
  if (rows.length) selectCompany(rows[0], $("co-table").querySelector("tbody tr"));
}

function selectCompany(c, tr) {
  document.querySelectorAll("#co-table tr.sel").forEach(x => x.classList.remove("sel"));
  if (tr) tr.classList.add("sel");
  $("co-title").innerHTML = `Firm #${c.id} <span class="sub">why the model scored it ${pct(c.p)}</span>`;
  const rs = c.reasons.slice().reverse();
  Plotly.react("co-chart", [{ type: "bar", orientation: "h", x: rs.map(r => r.contribution), y: rs.map(r => r.feature),
    marker: { color: rs.map(r => r.contribution > 0 ? C.orange : C.blue) },
    customdata: rs.map(r => Math.abs(r.value) >= 1e5 ? r.value.toExponential(2) : r.value.toFixed(4)),
    hovertemplate: "%{y}<br>value %{customdata}<br>contribution %{x:+.2f} log-odds<extra></extra>" }],
    layout({ margin: { l: 300, r: 16, t: 10, b: 36 }, xaxis: { title: { text: "← lowers risk · raises risk →" }, gridcolor: C.grid, zeroline: true, zerolinecolor: "#c9ced6" }, yaxis: { automargin: true, gridcolor: "white" } }), CONFIG);
  const th = R.meta.threshold;
  const outcome = c.y ? (c.p >= th ? "Caught: went bankrupt and was flagged" : "Missed: went bankrupt but was cleared")
                      : (c.p >= th ? "False alarm: flagged but stayed solvent" : "Correctly cleared");
  $("co-facts").innerHTML = `<div>Risk score<b>${pct(c.p)}</b></div><div>Threshold<b>${pct(th, 0)}</b></div><div>Outcome<b style="font-size:13px">${outcome}</b></div>`;
}

/* ---------- data ---------- */
function renderData() {
  const a = R.audit;
  Plotly.react("bal-chart", [{ type: "bar", x: ["Stayed solvent", "Went bankrupt"], y: [a.rows - a.bankrupt, a.bankrupt], marker: { color: [C.blue, C.orange] },
    text: [`${a.rows - a.bankrupt} (${(100 - a.bankrupt_pct).toFixed(1)}%)`, `${a.bankrupt} (${a.bankrupt_pct}%)`], textposition: "outside",
    hovertemplate: "%{x}: %{y}<extra></extra>" }], layout({ showlegend: false, yaxis: { gridcolor: C.grid, range: [0, (a.rows - a.bankrupt) * 1.15] } }), CONFIG);
  table($("audit"), [
    { k: "Firms", v: a.rows.toLocaleString("en-IN") }, { k: "Financial ratios used", v: a.features },
    { k: "Bankrupt firms", v: `${a.bankrupt} (${a.bankrupt_pct}%)` }, { k: "Missing values", v: a.missing_values },
    { k: "Duplicate rows", v: a.duplicates }, { k: "Dropped (constant)", v: a.dropped_constant.join(", ") || "none" },
    { k: "Cells above 10⁶ in ratio columns", v: a.extreme_cells.toLocaleString("en-IN") },
    { k: "Train / test", v: `${R.meta.train} / ${R.meta.test} (stratified)` },
  ], [{ key: "k", label: "" }, { key: "v", label: "" }]);
  table($("mixed"), Object.entries(a.mixed_scale_columns).map(([k, v]) => ({ k, v })), [
    { key: "k", label: "Column" }, { key: "v", label: "Cells above 10⁶", num: true, d: 0 },
    { key: "v", label: "Share of firms", num: true, render: v => pct(v / a.rows) }]);
}

/* ---------- tabs ---------- */
const done = {};
function showTab(name) {
  document.querySelectorAll(".tabs button").forEach(b => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".panel").forEach(p => p.classList.toggle("active", p.id === `tab-${name}`));
  if (!done[name]) { done[name] = true; ({ threshold: renderThreshold, models: renderModels, explain: renderExplain, data: renderData }[name] || (() => {}))(); }
  document.querySelectorAll(`#tab-${name} .js-plotly-plot`).forEach(el => Plotly.Plots.resize(el));
  history.replaceState(null, "", `#${name}`);
}

async function main() {
  R = await (await fetch("data/results.json")).json();
  $("thr").value = R.meta.threshold;
  $("ratio").value = R.meta.cost.missed_bankruptcy / R.meta.cost.false_alarm;
  $("thr").addEventListener("input", renderThreshold);
  $("ratio").addEventListener("input", renderThreshold);
  $("thr-reset").addEventListener("click", () => { $("thr").value = R.meta.threshold; renderThreshold(); });
  $("filt").addEventListener("change", renderExplain);
  document.querySelectorAll(".tabs button").forEach(b => b.addEventListener("click", () => showTab(b.dataset.tab)));
  renderOverview();
  done.overview = true;
  const start = location.hash.slice(1);
  if (start && $(`tab-${start}`)) showTab(start);
}

window.addEventListener("DOMContentLoaded", () => main().catch(e => {
  document.querySelector("main").insertAdjacentHTML("afterbegin", `<div class="card">Could not load data: ${e.message}. Run <code>python run.py</code> first.</div>`);
}));
