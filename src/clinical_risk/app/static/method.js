/* Method: what was done, and what it cannot say. */
"use strict";

function renderMethod(root) {
  const r = App.results.readmission, s = App.results.survival;
  const card = (t, items) => h("div", { class: "card" }, h("h3", {}, t), h("ul", { class: "findings" }, items.map((x) => h("li", { html: inline(x) }))));
  root.append(sectionHead("Method and limits", "Everything on these pages is computed by `make benchmark report` from two public datasets."),
    h("div", { class: "two" },
      card("30-day readmission", [
        "**Data**: Diabetes 130-US hospitals (UCI), 1999–2008. Stays ending in death or hospice are excluded; the target is readmission within 30 days.",
        "**Split by patient**: a patient can have several stays, so train and test never share a patient. Intervals resample **patients**.",
        "**Models**: logistic regression, LightGBM (grouped cross-validated grid, log loss), isotonic-calibrated LightGBM, and a LACE-like score (the C term is approximated by the number of diagnoses).",
        "**Utility**: work-list sensitivity at fixed flag budgets and decision-curve net benefit.",
        "**Fairness**: race, gender and age band are audited, never inputs. Gaps use patient-cluster bootstrap intervals; group thresholds are learned on out-of-fold training scores.",
      ]),
      card("Survival", [
        "**Data**: NCCTG advanced lung cancer, 228 patients, 165 deaths.",
        "**Models**: Cox proportional hazards (Breslow ties) on standardised covariates with training-median imputation.",
        "**Evaluation**: own Harrell C-index on out-of-fold scores averaged over repeated cross-validation; paired bootstrap over patients with Benjamini–Hochberg correction.",
        "**Checks**: out-of-fold risk groups with log-rank test, and Schoenfeld-residual trend tests for proportional hazards.",
      ])),
    h("div", { class: "card", style: { marginTop: "18px" } }, h("h3", {}, "What this cannot tell you"), h("ul", { class: "findings" }, [
      "Neither dataset has dates, so there is **no temporal validation**; performance on later years or other hospitals is unknown.",
      "The diabetes data comes from one US hospital network; the lung data from one trial. Results do not transfer automatically.",
      "Readmission is an outcome of the care system as well as of the patient; the model predicts, it does not explain causes.",
      "This is a portfolio demo and gives no medical advice.",
    ].map((x) => h("li", { html: inline(x) })))));
}
