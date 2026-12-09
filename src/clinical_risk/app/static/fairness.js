/* Fairness audit: who gets flagged, who is missed, and what group thresholds change. */
"use strict";

const ATTR_NAMES = { race: "Race", gender: "Gender", age_band: "Age band" };
const RULE_NAMES = { none: "One global threshold", selection: "Equal flag rate per group", tpr: "Equal sensitivity per group" };
const gap = (g) => (g ? `${(g.mean * 100 >= 0 ? "+" : "−")}${Math.abs(g.mean * 100).toFixed(1)} pts` : "reference");
const excludesZero = (g) => g && (g.low > 0 || g.high < 0);

function renderFairness(root) {
  const { readmission: r, findings } = App.results;
  if (!r) { root.append(noResults()); return; }
  const attrs = Object.keys(r.fairness.attributes);
  let current = attrs[0];
  const body = h("div");
  const chips = h("div", { class: "attr-row" });
  const draw = () => {
    chips.replaceChildren(...attrs.map((a) => h("button", { class: "chip" + (a === current ? " on" : ""), onclick: () => { current = a; draw(); } }, ATTR_NAMES[a] || a)));
    body.replaceChildren(attributeView(r, current), mitigationView(r, current));
  };
  root.append(
    sectionHead("Fairness audit", `Race, gender and age band are never inputs to the model. Here the model flags the top ${pct(r.fairness.budget, 0)} of discharges, and each group is compared with the largest group. Intervals resample patients.`),
    chips, body, h("div", { class: "section" }, findingsList(findings.fairness)),
    h("p", { class: "note" }, "A gap is not proof of unfair treatment and a closed gap is not proof of fairness: groups differ in case mix, and this dataset records no outcome of the care itself. Treat it as a screening audit."));
  draw();
}

function attributeView(r, attr) {
  const a = r.fairness.attributes[attr], names = Object.keys(a.groups);
  const rows = (key, colour) => names.map((n) => ({ label: n, sub: `${a.groups[n].n.toLocaleString("en")} stays · ${pct(a.groups[n].prevalence)} readmitted`, value: a.groups[n][key], text: pct(a.groups[n][key]), color: colour }));
  const max = Math.max(...names.map((n) => Math.max(a.groups[n].selection, a.groups[n].tpr))) * 1.12;
  const table = h("table", { class: "t" },
    h("thead", {}, h("tr", {}, ["Group", "Flagged vs " + a.reference, "Caught vs " + a.reference, "False-positive rate"].map((t, i) => h("th", { class: i ? "num" : "" }, t)))),
    h("tbody", {}, names.map((n) => {
      const g = a.gaps[n];
      const cell = (m) => h("td", { class: "num " + (excludesZero(m) ? "sig" : "insig"), title: m ? `95% CI ${(m.low * 100).toFixed(1)} to ${(m.high * 100).toFixed(1)}` : "" }, gap(m));
      return h("tr", {}, h("td", {}, n), cell(g && g.selection), cell(g && g.tpr), h("td", { class: "num" }, pct(a.groups[n].fpr)));
    })));
  return h("div", { class: "two" },
    h("div", { class: "card" }, h("p", { class: "sub-title" }, "Share of each group flagged"), barRows(rows("selection", hex("boosting")), { min: 0, max }),
      h("p", { class: "sub-title", style: { marginTop: "20px" } }, "Share of its readmissions caught (sensitivity)"), barRows(rows("tpr", hex("cal")), { min: 0, max })),
    h("div", { class: "card" }, h("p", { class: "sub-title" }, "Gaps against the largest group"), table,
      h("p", { class: "note" }, "Red: the 95% interval excludes zero. Grey: it does not, so the data cannot separate the gap from noise.")));
}

function mitigationView(r, attr) {
  const m = r.mitigation[attr];
  if (!m) return h("div");
  const rows = Object.keys(m).map((k) => h("tr", {}, h("td", {}, RULE_NAMES[k]), h("td", { class: "num" }, pct(m[k].flagged)), h("td", { class: "num" }, pct(m[k].sensitivity)), h("td", { class: "num" }, pct(m[k].ppv)),
    h("td", { class: "num" }, (m[k].selection_gap * 100).toFixed(1) + " pts"), h("td", { class: "num" }, (m[k].tpr_gap * 100).toFixed(1) + " pts")));
  return h("section", { class: "section" },
    sectionHead("What would group thresholds change?", "Post-processing: a separate cut-off per group, learned on training data only. Closing one gap costs something elsewhere."),
    h("div", { class: "card" }, h("table", { class: "t" },
      h("thead", {}, h("tr", {}, ["Rule", "Flagged", "Caught", "Precision", "Flag-rate gap", "Sensitivity gap"].map((t, i) => h("th", { class: i ? "num" : "" }, t)))), h("tbody", {}, rows)),
      h("p", { class: "note" }, "Gaps are the largest difference between any audited group and the largest group. Using group-specific thresholds requires the attribute at scoring time, which is a policy and legal decision, not only a statistical one.")));
}
