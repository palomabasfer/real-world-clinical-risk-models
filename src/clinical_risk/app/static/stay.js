/* Score a hospital stay: probability, where it sits in the population, and what drives it. */
"use strict";

async function renderStay(root) {
  root.append(sectionHead("Score a stay", "Enter a discharge and see the model's 30-day readmission probability with the factors behind it. The model was fitted on all 99,340 stays; it is a demo, not a clinical tool."), loading("Fitting the model on first use"));
  let schemaData;
  try { schemaData = await schema(); } catch (error) { root.lastChild.replaceWith(h("div", { class: "loading-screen err" }, error.message)); return; }
  root.lastChild.remove();
  const values = {};
  const out = h("div", { class: "card", "aria-live": "polite" }, h("p", { class: "muted" }, "Calculating…"));
  const fieldFor = (f) => {
    values[f.name] = f.default;
    let input;
    if (f.type === "choice") {
      input = h("select", { id: "s-" + f.name, onchange: (e) => { values[f.name] = e.target.value; update(); } }, f.options.map((o) => h("option", { value: o, ...(o === f.default ? { selected: true } : {}) }, o)));
    } else {
      input = h("input", { id: "s-" + f.name, type: "number", min: f.min, max: f.max, step: 1, value: f.default, oninput: (e) => { values[f.name] = e.target.value === "" ? f.default : +e.target.value; update(); } });
    }
    return h("div", { class: "field" }, h("label", { for: "s-" + f.name }, f.label), input);
  };
  const main = schemaData.stay.filter((f) => f.main), rest = schemaData.stay.filter((f) => !f.main);
  const form = h("div", { class: "card form" }, h("div", { class: "fields" }, main.map(fieldFor)),
    h("details", { class: "more" }, h("summary", {}, "More inputs"), h("div", { class: "fields" }, rest.map(fieldFor))),
    h("div", { class: "hero-actions" }, h("button", { class: "btn", onclick: () => { App.schema = null; renderStayReset(root); } }, "Reset")));
  root.append(h("div", { class: "two" }, form, out));
  let ticket = 0;
  const update = debounce(async () => {
    const mine = ++ticket;
    try {
      const r = await api("/api/readmission", { stay: values });
      if (mine === ticket) out.replaceChildren(...stayResult(r));
    } catch (error) { if (mine === ticket) out.replaceChildren(h("p", { class: "err" }, error.message)); }
  }, 250);
  update();
}

function renderStayReset(root) { root.replaceChildren(); renderStay(root); }

function stayResult(r) {
  const top = Math.max(0.5, Math.ceil(r.probability * 10) / 10 + 0.1), maxContribution = Math.max(...r.drivers.map((d) => Math.abs(d.contribution)), 0.01);
  const verdict = r.flagged ? h("span", { class: "verdict no" }, `Inside the top ${pct(r.budget, 0)} · would be flagged`) : h("span", { class: "verdict yes" }, `Below the top ${pct(r.budget, 0)} cut-off`);
  const drivers = r.drivers.map((d) => {
    const w = (Math.abs(d.contribution) / maxContribution) * 50, up = d.contribution > 0;
    return h("div", { class: "drv" }, h("div", {}, d.feature, h("small", {}, d.value)),
      h("div", { class: "axis" }, h("div", { class: "bar", style: { left: (up ? 50 : 50 - w) + "%", width: w + "%", background: up ? "var(--bad)" : "var(--good)" } })),
      h("div", { class: "num" }, (up ? "+" : "−") + Math.abs(d.contribution).toFixed(2)));
  });
  return [
    h("div", { class: "eyebrow" }, "30-day readmission probability"), h("div", { class: "bigp num" }, pct(r.probability)), verdict,
    h("div", { class: "gauge", title: "0% to " + pct(top, 0) }, h("div", { class: "base", style: { left: (r.base_rate / top) * 100 + "%" }, title: "average" }), h("div", { class: "pin", style: { left: Math.min(100, (r.probability / top) * 100) + "%" } })),
    h("div", { class: "stat-row" },
      h("div", { class: "stat" }, h("div", { class: "k" }, "vs average"), h("div", { class: "v num" }, r.relative_risk.toFixed(2) + "×"), h("div", { class: "n" }, `average is ${pct(r.base_rate)}`)),
      h("div", { class: "stat" }, h("div", { class: "k" }, "Risk percentile"), h("div", { class: "v num" }, (r.percentile * 100).toFixed(0)), h("div", { class: "n" }, "higher than this % of stays"))),
    h("p", { class: "sub-title", style: { marginTop: "22px" } }, "What pushes the score (log-odds, TreeSHAP)"), h("div", { style: { display: "grid", gap: "8px" } }, drivers),
    h("p", { class: "note" }, "Red raises the risk, green lowers it. Contributions are relative to the average stay and describe the model, not causes."),
  ];
}
