/* Survival: Cox model for a profile, plus the out-of-fold evidence. */
"use strict";

async function renderSurvival(root) {
  const s = App.results.survival;
  if (!s) { root.append(noResults()); return; }
  root.append(sectionHead("Survival in advanced lung cancer", `${s.n_patients} patients, ${s.events} deaths (NCCTG trial). Cox proportional-hazards models scored out of fold, ${s.repeats} repeats of 5-fold cross-validation.`));
  root.append(evidence(s), h("div", { id: "profile" }, loading("Preparing the profile tool")));
  const target = root.querySelector("#profile");
  let schemaData;
  try { schemaData = await schema(); } catch (error) { target.replaceChildren(h("div", { class: "loading-screen err" }, error.message)); return; }
  target.replaceChildren(profile(schemaData));
}

function evidence(s) {
  const names = { ecog: "ECOG only", age_sex: "Age + sex", karnofsky_ecog: "ECOG + Karnofsky", full: "All seven covariates" };
  const ids = Object.keys(names);
  const lo = Math.floor((Math.min(...ids.map((i) => s.summary[i].c_index.low)) - 0.02) * 20) / 20, hi = Math.ceil((Math.max(...ids.map((i) => s.summary[i].c_index.high)) + 0.01) * 20) / 20;
  const bars = barRows(ids.map((i) => ({ label: names[i], sub: s.summary[i].covariates.join(", "), value: s.summary[i].c_index.mean, low: s.summary[i].c_index.low, high: s.summary[i].c_index.high, text: s.summary[i].c_index.mean.toFixed(3), color: hex(i === "full" ? "forest" : "logistic") })), { min: lo, max: hi, marker: 0.5, markerLabel: "chance" });
  const groups = s.risk_groups, colours = { low: hex("good"), medium: hex("cal"), high: hex("bad") };
  const series = ["low", "medium", "high"].map((g) => ({ id: g, name: `${g} risk (n=${groups.groups[g].n})`, color: colours[g], step: true, points: groups.grid.map((t, i) => ({ x: t, y: groups.groups[g].curve[i] })) }));
  const chart = h("div");
  lineChart(chart, { series, height: 290, label: "Kaplan–Meier by out-of-fold risk group", x: { domain: [0, groups.grid[groups.grid.length - 1]], ticks: [0, 200, 400, 600, 800, 1000], label: "days" },
    y: { domain: [0, 1], ticks: [0, 0.25, 0.5, 0.75, 1], format: (v) => pct(v, 0), tooltipFormat: (v) => pct(v), label: "alive" }, tooltipTitle: (x) => `Day ${Math.round(x)}` });
  const hr = h("table", { class: "t" }, h("thead", {}, h("tr", {}, ["Covariate", "Hazard ratio per unit", "p"].map((t, i) => h("th", { class: i ? "num" : "" }, t)))),
    h("tbody", {}, s.hazard_ratios.map((x) => h("tr", {}, h("td", {}, x.label), h("td", { class: "num" }, `${x.hr.toFixed(2)} (${x.low.toFixed(2)}–${x.high.toFixed(2)})`), h("td", { class: "num " + (x.p < 0.05 ? "sig" : "insig") }, x.p < 0.001 ? "<0.001" : x.p.toFixed(3))))));
  return h("div", {},
    h("div", { class: "two" },
      h("div", { class: "card" }, h("p", { class: "sub-title" }, "Concordance index, 95% interval"), bars, h("p", { class: "note" }, `Axis starts at ${lo.toFixed(2)}; dashed line is chance (0.50).`)),
      h("div", { class: "card" }, h("p", { class: "sub-title" }, "Survival by out-of-fold risk tertile"), chart, h("p", { class: "note" }, `Log-rank p = ${groups.logrank.p.toFixed(4)}.`))),
    h("div", { class: "card", style: { marginTop: "18px" } }, h("p", { class: "sub-title" }, "Full model fitted on all patients"), hr),
    findingsList(App.results.findings.survival));
}

function profile(schemaData) {
  const values = {};
  const out = h("div", { class: "card", "aria-live": "polite" });
  const fields = schemaData.patient.map((f) => {
    values[f.name] = f.default;
    const input = f.type === "choice"
      ? h("select", { id: "p-" + f.name, onchange: (e) => { values[f.name] = e.target.value; update(); } }, f.options.map((o) => h("option", { value: o, ...(o === f.default ? { selected: true } : {}) }, o)))
      : h("input", { id: "p-" + f.name, type: "number", min: f.min, max: f.max, step: 1, value: Math.round(f.default), oninput: (e) => { values[f.name] = e.target.value === "" ? f.default : +e.target.value; update(); } });
    return h("div", { class: "field" }, h("label", { for: "p-" + f.name }, f.label), input);
  });
  let ticket = 0;
  const update = debounce(async () => {
    const mine = ++ticket;
    try {
      const r = await api("/api/survival", { patient: values });
      if (mine !== ticket) return;
      const chart = h("div");
      out.replaceChildren(h("p", { class: "sub-title" }, "Predicted survival for this profile"),
        h("div", { class: "stat-row" },
          h("div", { class: "stat" }, h("div", { class: "k" }, `Alive at ${r.horizon_days} days`), h("div", { class: "v num" }, pct(r.survival_at_horizon, 0))),
          h("div", { class: "stat" }, h("div", { class: "k" }, "Median survival"), h("div", { class: "v num" }, r.median_days ? Math.round(r.median_days) + " d" : "beyond follow-up")),
          h("div", { class: "stat" }, h("div", { class: "k" }, "Risk group"), h("div", { class: "v" }, r.group), h("div", { class: "n" }, `${(r.hazard_vs_average).toFixed(2)}× average hazard`))),
        chart, h("p", { class: "note" }, "Cox model on 228 trial patients. A demonstration of the method, not a prognosis."));
      lineChart(chart, { series: [{ id: "p", name: "This profile", color: hex("accent"), step: true, points: r.grid.map((t, i) => ({ x: t, y: r.survival[i] })) }], height: 240, label: "Predicted survival curve",
        x: { domain: [0, r.grid[r.grid.length - 1]], ticks: [0, 200, 400, 600, 800, 1000], label: "days" }, y: { domain: [0, 1], ticks: [0, 0.25, 0.5, 0.75, 1], format: (v) => pct(v, 0), tooltipFormat: (v) => pct(v), label: "alive" }, tooltipTitle: (x) => `Day ${Math.round(x)}` });
    } catch (error) { if (mine === ticket) out.replaceChildren(h("p", { class: "err" }, error.message)); }
  }, 250);
  update();
  return h("section", { class: "section" }, sectionHead("Try a profile", "Change the covariates to see the model's predicted survival curve."), h("div", { class: "two" }, h("div", { class: "card form" }, h("div", { class: "fields" }, fields)), out));
}
