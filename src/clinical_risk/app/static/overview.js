/* Results: 30-day readmission, with the evidence behind each claim. */
"use strict";

const MODEL_NAMES = { logistic: "Logistic regression", lightgbm: "LightGBM", lightgbm_cal: "LightGBM + isotonic", lace: "LACE-like score" };
const MODEL_COLOUR = { logistic: "logistic", lightgbm: "boosting", lightgbm_cal: "forest", lace: "oracle" };
const label = (value, digits = 3) => value.toFixed(digits);

function renderOverview(root) {
  const { readmission: r, survival: s, findings } = App.results;
  if (!r) { root.append(noResults()); return; }
  root.append(hero(r), kpis(r, s), modelSection(r, findings.readmission), workListSection(r), decisionSection(r), leakageSection(r));
}

function hero(r) {
  const steps = [["Real hospital data", `${r.n_encounters.toLocaleString("en")} diabetes stays of ${r.n_patients.toLocaleString("en")} patients, ${pct(r.readmission_rate)} readmitted within 30 days`],
    ["Honest evaluation", "Split by patient, intervals that resample patients, paired tests"],
    ["Clinical utility", "A work-list and decision curve, not just AUC"], ["Fairness audit", "By race, gender and age, with the model blind to all three"]];
  return h("section", { class: "hero" },
    h("div", {},
      h("div", { class: "eyebrow" }, "Clinical risk · calibration · fairness"),
      h("h1", {}, "Risk models, ", h("span", { class: "grad" }, "audited.")),
      h("p", { class: "lede" }, "30-day readmission after a hospital stay and survival in lung cancer, on public clinical data. Discrimination, calibration, usefulness and fairness, each with its uncertainty."),
      h("div", { class: "hero-actions" }, h("a", { class: "btn primary", href: "#/stay" }, "Score a stay"), h("a", { class: "btn", href: "#/fairness" }, "Open the fairness audit"))),
    h("div", { class: "card", style: { alignSelf: "stretch", display: "grid", alignContent: "center", gap: "12px" } },
      h("div", { class: "eyebrow" }, "What is inside"),
      ...steps.map(([t, d], i) => h("div", { style: { display: "flex", gap: "12px", alignItems: "flex-start" } }, h("span", { class: "badge good num" }, i + 1), h("div", {}, h("div", { style: { fontWeight: 620 } }, t), h("div", { class: "muted", style: { fontSize: "13px" } }, d))))));
}

function kpis(r, s) {
  const lg = r.summary.lightgbm_cal, top = r.top_share.find((t) => t.model === "lightgbm_cal" && Math.abs(t.budget - 0.2) < 1e-9);
  const cards = [
    ["ROC-AUC", lg.auc.mean, 3, `LightGBM + isotonic · ${r.n_test.toLocaleString("en")} stays of unseen patients`, "var(--accent)", "", ""],
    ["Caught in top 20%", top.sensitivity.value * 100, 1, `of 30-day readmissions; ${top.lift.value.toFixed(2)}× the base rate`, "var(--boosting)", "", "%"],
    ["vs LACE-like score", r.paired.find((p) => p.a === "lightgbm" && p.b === "lace").mean, 3, "ROC-AUC difference, paired bootstrap", "var(--forest)", "+", ""],
  ];
  if (s) cards.push(["Survival C-index", s.summary.full.c_index.mean, 3, `Cox model, ${s.n_patients} lung-cancer patients, out of fold`, "var(--cal)", "", ""]);
  const grid = h("div", { class: "grid cols-4", style: { marginTop: "36px" } });
  for (const [lbl, value, digits, sub, colour, prefix, suffix] of cards) {
    const out = h("div", { class: "value num" }, "–");
    grid.append(h("div", { class: "card kpi", style: { "--kpi": colour } }, h("div", { class: "label" }, lbl), out, h("div", { class: "sub" }, sub)));
    countUp(out, Math.abs(value), digits, value < 0 ? "−" : prefix, 900);
    if (suffix) setTimeout(() => out.append(h("span", { class: "unit" }, suffix)), 950);
  }
  return grid;
}

function modelSection(r, findings) {
  const names = ["logistic", "lightgbm", "lightgbm_cal", "lace"];
  const lo = Math.floor((Math.min(...names.map((n) => r.summary[n].auc.low)) - 0.02) * 50) / 50, hi = Math.ceil((Math.max(...names.map((n) => r.summary[n].auc.high)) + 0.01) * 50) / 50;
  const rows = names.map((n) => ({ label: MODEL_NAMES[n], sub: r.summary[n].brier ? `Brier ${r.summary[n].brier.mean.toFixed(4)} · slope ${r.summary[n].slope.toFixed(2)}` : "no probabilities", value: r.summary[n].auc.mean, low: r.summary[n].auc.low, high: r.summary[n].auc.high, text: label(r.summary[n].auc.mean), color: hex(MODEL_COLOUR[n]) }));
  const series = ["logistic", "lightgbm", "lightgbm_cal"].map((n) => ({ id: n, name: MODEL_NAMES[n], color: hex(MODEL_COLOUR[n]), points: r.summary[n].calibration.bins.map((b, i) => ({ x: i + 1, y: b.observed - b.predicted })) }));
  const chart = h("div");
  lineChart(chart, { series, marker: true, height: 280, label: "Calibration gap by risk decile",
    x: { domain: [0.6, 10.4], ticks: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], label: "risk decile (10 = highest predicted risk)" },
    y: { domain: [-0.06, 0.06], ticks: [-0.06, -0.03, 0, 0.03, 0.06], format: (v) => (v > 0 ? "+" : "") + (v * 100).toFixed(0) + " pts", tooltipFormat: (v) => (v > 0 ? "+" : "") + (v * 100).toFixed(1) + " pts", label: "observed − predicted" },
    tooltipTitle: (x) => `Risk decile ${x}` });
  return h("section", { class: "section" },
    sectionHead("How well can readmission be predicted?", `Test set of ${r.n_test.toLocaleString("en")} stays from ${r.n_test_patients.toLocaleString("en")} patients never seen in training. Intervals resample patients, not stays.`),
    h("div", { class: "two" },
      h("div", { class: "card" }, h("p", { class: "sub-title" }, "Discrimination: ROC-AUC with 95% interval"), barRows(rows, { min: lo, max: hi }), h("p", { class: "note" }, `Axis starts at ${lo.toFixed(2)}. Chance level is 0.50.`)),
      h("div", { class: "card" }, h("p", { class: "sub-title" }, "Calibration gap by risk decile"), chart, h("p", { class: "note" }, "Zero means predicted and observed readmission agree."))),
    findingsList(findings));
}

function workListSection(r) {
  const budgets = [...new Set(r.top_share.map((t) => t.budget))].sort((a, b) => a - b);
  const series = ["lightgbm_cal", "logistic", "lace"].map((n) => ({ id: n, name: MODEL_NAMES[n], color: hex(MODEL_COLOUR[n]),
    points: budgets.map((b) => { const t = r.top_share.find((x) => x.model === n && x.budget === b); return { x: b * 100, y: t.sensitivity.value, lo: t.sensitivity.low, hi: t.sensitivity.high, ppv: t.ppv.value, lift: t.lift.value }; }) }));
  const chart = h("div");
  lineChart(chart, { series, marker: true, height: 300, label: "Readmissions caught by the share of discharges flagged",
    x: { domain: [5, 35], ticks: budgets.map((b) => b * 100), format: (v) => v + "%", label: "share of discharges flagged (highest predicted risk)" },
    y: { domain: [0, 0.6], ticks: [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6], format: (v) => pct(v, 0), tooltipFormat: (v) => pct(v), label: "readmissions caught" },
    tooltipTitle: (x) => `Flag the top ${x}%` });
  const table = h("table", { class: "t" }, h("thead", {}, h("tr", {}, ["Flag", "Model", "Caught", "Precision", "Lift"].map((t, i) => h("th", { class: i > 1 ? "num" : "" }, t)))),
    h("tbody", {}, r.top_share.filter((t) => t.model !== "logistic").map((t) => h("tr", {}, h("td", {}, pct(t.budget, 0)), h("td", {}, MODEL_NAMES[t.model]), h("td", { class: "num" }, pct(t.sensitivity.value)), h("td", { class: "num" }, pct(t.ppv.value)), h("td", { class: "num" }, t.lift.value.toFixed(2) + "×")))));
  return h("section", { class: "section" },
    sectionHead("Is it useful as a work-list?", "A care-transition programme can follow up a limited share of discharges. Flag the highest-risk ones and count the readmissions that were among them."),
    h("div", { class: "two" }, h("div", { class: "card" }, h("p", { class: "sub-title" }, "Readmissions caught, with 95% band"), chart), h("div", { class: "card" }, h("p", { class: "sub-title" }, "Caught, precision and lift"), table)));
}

function decisionSection(r) {
  const mk = (id, name, colour, key, dash) => ({ id, name, color: colour, dash, points: r.decision_curve.map((c) => ({ x: c.threshold * 100, y: c[key] })) });
  const series = [mk("m", MODEL_NAMES.lightgbm_cal, hex("forest"), "lightgbm_cal"), mk("l", MODEL_NAMES.logistic, hex("logistic"), "logistic"), mk("all", "Flag everyone", hex("oracle"), "treat_all", "5 4"), mk("none", "Flag no one", hex("text"), "treat_none", "2 4")];
  const ys = series.flatMap((s) => s.points.map((p) => p.y)), top = Math.ceil(Math.max(...ys) * 100) / 100, bottom = Math.floor(Math.min(...ys) * 100) / 100;
  const chart = h("div");
  lineChart(chart, { series, marker: true, height: 290, label: "Decision curve",
    x: { domain: [3, 32], ticks: r.decision_curve.map((c) => c.threshold * 100), format: (v) => v + "%", label: "probability above which a patient is flagged" },
    y: { domain: [bottom, top], ticks: Array.from({ length: Math.round((top - bottom) / 0.01) + 1 }, (_, i) => +(bottom + i * 0.01).toFixed(2)), format: (v) => v.toFixed(2), tooltipFormat: (v) => v.toFixed(4), label: "net benefit" },
    tooltipTitle: (x) => `Threshold ${x}%` });
  return h("section", { class: "section" },
    sectionHead("Does acting on the model beat acting on everyone?", "Decision-curve analysis weighs a true flag against a false one at the threshold a clinic would use. A model is useful where its line is above both references."),
    h("div", { class: "card" }, chart));
}

function leakageSection(r) {
  const l = r.leakage, shap = r.importance, max = shap[0].mean_abs_shap * 1.08;
  const lo = Math.min(l.auc_by_patient.low, l.auc_by_encounter.low) - 0.02, hi = Math.max(l.auc_by_patient.high, l.auc_by_encounter.high) + 0.02;
  const rows = [{ label: "Split by encounter", sub: `${pct(l.share_of_test_with_seen_patient, 0)} of test stays have a patient seen in training`, value: l.auc_by_encounter.mean, low: l.auc_by_encounter.low, high: l.auc_by_encounter.high, text: label(l.auc_by_encounter.mean), color: hex("forest") },
    { label: "Split by patient", sub: "no patient on both sides", value: l.auc_by_patient.mean, low: l.auc_by_patient.low, high: l.auc_by_patient.high, text: label(l.auc_by_patient.mean), color: hex("boosting") }];
  return h("section", { class: "section" },
    sectionHead("What the model relies on, and a leakage check", "The same patient can be admitted several times. Splitting stays at random would let the model see a patient in training and test."),
    h("div", { class: "two" },
      h("div", { class: "card" }, h("p", { class: "sub-title" }, `ROC-AUC under two splits (${l.repeats} repeats)`), barRows(rows, { min: lo, max: hi }), h("p", { class: "note" }, `Axis starts at ${lo.toFixed(2)}.`)),
      h("div", { class: "card" }, h("p", { class: "sub-title" }, "Mean absolute TreeSHAP value (log-odds)"), barRows(shap.slice(0, 7).map((i) => ({ label: i.feature, value: i.mean_abs_shap, text: i.mean_abs_shap.toFixed(3), color: "var(--accent)" })), { min: 0, max }))));
}
