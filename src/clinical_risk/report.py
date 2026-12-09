"""Turn results/*.json into tables, figures, generated findings and the README results block."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .config import Config  # noqa: E402

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
NAMES = {
    "logistic": "Logistic regression",
    "lightgbm": "LightGBM",
    "lightgbm_cal": "LightGBM + isotonic",
    "lace": "LACE-like score",
    "ecog": "ECOG only",
    "age_sex": "Age + sex",
    "karnofsky_ecog": "ECOG + Karnofsky",
    "full": "All seven covariates",
}
COLOUR = {
    "logistic": "#2563eb",
    "lightgbm": "#059669",
    "lightgbm_cal": "#d97706",
    "lace": "#64748b",
}
ATTRIBUTE = {"race": "race", "gender": "gender", "age_band": "age band"}


def _load(config: Config, name: str):
    path = Path(config.results_dir) / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def ci(v, d=3):
    return f"{v['mean']:.{d}f} ({v['low']:.{d}f}–{v['high']:.{d}f})"


def sig(p):
    return "significant" if p < 0.05 else "not significant"


# ------------------------------------------------------------------ tables
def model_table(r):
    rows = [
        "| Model | ROC-AUC (95% CI) | PR-AUC | Brier | Calibration slope |",
        "|---|---|---|---|---|",
    ]
    for n, s in r["summary"].items():
        brier = f"{s['brier']['mean']:.4f}" if "brier" in s else "–"
        slope = f"{s['slope']:.2f}" if "slope" in s else "–"
        rows.append(
            f"| {NAMES[n]} | {ci(s['auc'])} | {s['pr_auc']['mean']:.3f} | {brier} | {slope} |"
        )
    return "\n".join(rows)


def paired_table(r):
    rows = ["| Comparison | Metric | Difference (95% CI) | p (BH-adjusted) |", "|---|---|---|---|"]
    for p in r["paired"]:
        rows.append(
            f"| {NAMES[p['a']]} − {NAMES[p['b']]} | {p['metric'].upper() if p['metric'] == 'auc' else 'Brier'} "
            f"| {p['mean']:+.4f} ({p['low']:+.4f}, {p['high']:+.4f}) | {p['p_adjusted']:.3f} ({sig(p['p_adjusted'])}) |"
        )
    return "\n".join(rows)


def top_table(r):
    rows = [
        "| Flag the highest-risk | Model | Readmissions caught | Precision | Lift |",
        "|---|---|---|---|---|",
    ]
    for t in r["top_share"]:
        rows.append(
            f"| {pct(t['budget'], 0)} | {NAMES[t['model']]} | {pct(t['sensitivity']['value'])} "
            f"({pct(t['sensitivity']['low'])}–{pct(t['sensitivity']['high'])}) "
            f"| {pct(t['ppv']['value'])} | {t['lift']['value']:.2f}× |"
        )
    return "\n".join(rows)


def curve_table(r):
    rows = [
        "| Threshold | LightGBM + isotonic | Logistic | Treat everyone | Treat no one |",
        "|---|---|---|---|---|",
    ]
    for c in r["decision_curve"]:
        rows.append(
            f"| {pct(c['threshold'], 0)} | {c['lightgbm_cal']:.4f} | {c['logistic']:.4f} | {c['treat_all']:.4f} | 0 |"
        )
    return "\n".join(rows)


def leakage_table(r):
    leak = r["leakage"]
    return "\n".join(
        [
            "| Evaluation split | ROC-AUC, mean (range over repeats) |",
            "|---|---|",
            f"| Random by encounter ({pct(leak['share_of_test_with_seen_patient'], 0)} of test stays belong to a patient seen in training) | {ci(leak['auc_by_encounter'])} |",
            f"| By patient (no patient on both sides) | {ci(leak['auc_by_patient'])} |",
        ]
    )


def fairness_table(r, attribute):
    a = r["fairness"]["attributes"][attribute]
    rows = [
        f"| {ATTRIBUTE[attribute].capitalize()} | Patients | Readmitted | Flagged | Caught (TPR) | False-positive rate | Δ flagged vs {a['reference']} | Δ TPR vs {a['reference']} |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, g in a["groups"].items():
        gap = a["gaps"].get(name)
        ds = (
            f"{gap['selection']['mean'] * 100:+.1f} pts ({gap['selection']['low'] * 100:+.1f}, {gap['selection']['high'] * 100:+.1f})"
            if gap
            else "reference"
        )
        dt = (
            f"{gap['tpr']['mean'] * 100:+.1f} pts ({gap['tpr']['low'] * 100:+.1f}, {gap['tpr']['high'] * 100:+.1f})"
            if gap
            else "reference"
        )
        rows.append(
            f"| {name} | {g['n']:,} | {pct(g['prevalence'])} | {pct(g['selection'])} | {pct(g['tpr'])} | {pct(g['fpr'])} | {ds} | {dt} |"
        )
    return "\n".join(rows)


def mitigation_table(r):
    rows = [
        "| Attribute | Rule | Flagged | Readmissions caught | Precision | Selection-rate gap | TPR gap |",
        "|---|---|---|---|---|---|---|",
    ]
    labels = {
        "none": "one global threshold",
        "selection": "equal flag rate per group",
        "tpr": "equal sensitivity per group",
    }
    for attribute, rules in r["mitigation"].items():
        for rule, m in rules.items():
            rows.append(
                f"| {ATTRIBUTE[attribute]} | {labels[rule]} | {pct(m['flagged'])} | {pct(m['sensitivity'])} | {pct(m['ppv'])} | {m['selection_gap'] * 100:.1f} pts | {m['tpr_gap'] * 100:.1f} pts |"
            )
    return "\n".join(rows)


def survival_table(s):
    rows = [
        "| Cox model | Covariates | C-index (95% CI) | Spread over repeats (SD) |",
        "|---|---|---|---|",
    ]
    for n, m in s["summary"].items():
        rows.append(
            f"| {NAMES[n]} | {', '.join(m['covariates'])} | {ci(m['c_index'])} | {m['c_index_repeat_sd']:.3f} |"
        )
    return "\n".join(rows)


def survival_paired_table(s):
    rows = ["| Comparison | C-index difference (95% CI) | p (BH-adjusted) |", "|---|---|---|"]
    for p in s["paired"]:
        rows.append(
            f"| {NAMES[p['a']]} − {NAMES[p['b']]} | {p['mean']:+.3f} ({p['low']:+.3f}, {p['high']:+.3f}) | {p['p_adjusted']:.3f} ({sig(p['p_adjusted'])}) |"
        )
    return "\n".join(rows)


def hazard_table(s):
    rows = ["| Covariate | Hazard ratio per unit (95% CI) | p |", "|---|---|---|"]
    for h in s["hazard_ratios"]:
        rows.append(
            f"| {h['label']} | {h['hr']:.3f} ({h['low']:.3f}–{h['high']:.3f}) | {h['p']:.3f} |"
        )
    return "\n".join(rows)


def groups_table(s):
    rows = [
        "| Risk group (out-of-fold) | Patients | Deaths | Median survival (days) | Alive at one year (KM) |",
        "|---|---|---|---|---|",
    ]
    for name, g in s["risk_groups"]["groups"].items():
        median = f"{g['median_days']:.0f}" if g["median_days"] else "not reached"
        rows.append(
            f"| {name} | {g['n']} | {g['events']} | {median} | {pct(g['survival_at_horizon'], 0)} |"
        )
    return "\n".join(rows)


# ----------------------------------------------------------------- figures
def style(ax):
    ax.grid(alpha=0.25, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def figure_readmission(r, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    left.plot([0, 0.6], [0, 0.6], color="#94a3b8", lw=1, ls="--")
    for n in ("logistic", "lightgbm", "lightgbm_cal"):
        bins = r["summary"][n]["calibration"]["bins"]
        left.plot(
            [b["predicted"] for b in bins],
            [b["observed"] for b in bins],
            marker="o",
            ms=4,
            lw=1.4,
            color=COLOUR[n],
            label=NAMES[n],
        )
    left.set(
        xlabel="predicted 30-day readmission",
        ylabel="observed rate",
        title="Reliability (10 equal-count bins, test set)",
    )
    left.legend(fontsize=8, frameon=False)
    style(left)
    t = [c["threshold"] for c in r["decision_curve"]]
    for key, label, colour, ls in (
        ("lightgbm_cal", NAMES["lightgbm_cal"], COLOUR["lightgbm_cal"], "-"),
        ("logistic", NAMES["logistic"], COLOUR["logistic"], "-"),
        ("treat_all", "Treat everyone", "#94a3b8", "--"),
        ("treat_none", "Treat no one", "#0f172a", ":"),
    ):
        right.plot(
            t, [c[key] for c in r["decision_curve"]], lw=1.6, color=colour, ls=ls, label=label
        )
    right.set(
        xlabel="probability above which a patient is flagged",
        ylabel="net benefit",
        title="Decision curve",
    )
    right.legend(fontsize=8, frameon=False)
    style(right)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def figure_fairness(r, path):
    attributes = [a for a in ("race", "age_band") if a in r["fairness"]["attributes"]]
    fig, axes = plt.subplots(1, len(attributes), figsize=(11, 4), squeeze=False)
    for ax, attribute in zip(axes[0], attributes):
        groups = r["fairness"]["attributes"][attribute]["groups"]
        names = list(groups)
        x = range(len(names))
        ax.bar(
            [i - 0.2 for i in x],
            [groups[n]["selection"] for n in names],
            0.4,
            color="#2563eb",
            label="flagged",
        )
        ax.bar(
            [i + 0.2 for i in x],
            [groups[n]["tpr"] for n in names],
            0.4,
            color="#d97706",
            label="readmissions caught",
        )
        ax.set_xticks(list(x), names, fontsize=8, rotation=15)
        ax.set(
            title=f"By {ATTRIBUTE[attribute]} (top {pct(r['fairness']['budget'], 0)} flagged)",
            ylabel="share",
        )
        ax.legend(fontsize=8, frameon=False)
        style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def figure_survival(s, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    grid = s["risk_groups"]["grid"]
    for name, colour in (("low", "#059669"), ("medium", "#d97706"), ("high", "#dc2626")):
        left.step(
            grid,
            s["risk_groups"]["groups"][name]["curve"],
            where="post",
            color=colour,
            lw=1.8,
            label=f"{name} risk (n={s['risk_groups']['groups'][name]['n']})",
        )
    left.set(
        xlabel="days",
        ylabel="survival probability (Kaplan–Meier)",
        title="Out-of-fold risk groups of the Cox model",
        ylim=(0, 1.02),
    )
    left.legend(fontsize=8, frameon=False)
    style(left)
    rows = s["hazard_ratios"]
    for i, h in enumerate(rows):
        right.plot([h["low"] ** h["sd"], h["high"] ** h["sd"]], [i, i], color="#2563eb", lw=2)
        right.plot(h["hr_per_sd"], i, "o", color="#2563eb")
    right.axvline(1, color="#94a3b8", lw=1, ls="--")
    right.set_yticks(range(len(rows)), [h["label"] for h in rows], fontsize=8)
    right.invert_yaxis()
    right.set(
        xlabel="hazard ratio per standard deviation (95% CI)", title="Full Cox model", xscale="log"
    )
    style(right)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------- findings
def readmission_findings(r):
    s, paired = r["summary"], {(p["a"], p["b"], p["metric"]): p for p in r["paired"]}
    out = []

    def line(a, b, metric="auc"):
        p, d = paired[(a, b, metric)], (3 if metric == "auc" else 4)
        return f"{p['mean']:+.{d}f} (95% CI {p['low']:+.{d}f} to {p['high']:+.{d}f}; {sig(p['p_adjusted'])})"

    out.append(
        f"**Discrimination{' is modest' if max(s[m]['auc']['mean'] for m in ('lightgbm', 'logistic')) < 0.75 else ''}**: ROC-AUC is {s['lightgbm']['auc']['mean']:.3f} for LightGBM, "
        f"{s['logistic']['auc']['mean']:.3f} for logistic regression and {s['lace']['auc']['mean']:.3f} for a LACE-style score "
        f"on {r['n_test']:,} stays of {r['n_test_patients']:,} unseen patients. LightGBM against logistic: {line('lightgbm', 'logistic')}; "
        f"against the LACE-like score: {line('lightgbm', 'lace')}."
    )
    out.append(
        f"**Calibration**: LightGBM's calibration slope is {s['lightgbm']['slope']:.2f} and isotonic calibration changes its Brier score by {line('lightgbm_cal', 'lightgbm', 'brier')}."
    )
    mid = [
        t for t in r["top_share"] if t["model"] == "lightgbm_cal" and abs(t["budget"] - 0.2) < 1e-9
    ]
    lace = [t for t in r["top_share"] if t["model"] == "lace" and abs(t["budget"] - 0.2) < 1e-9]
    if mid and lace:
        out.append(
            f"**Use as a work-list**: flagging the 20% highest-risk discharges catches {pct(mid[0]['sensitivity']['value'])} of 30-day readmissions "
            f"(precision {pct(mid[0]['ppv']['value'])}, {mid[0]['lift']['value']:.2f}× the base rate of {pct(r['readmission_rate'])}); the LACE-like score catches {pct(lace[0]['sensitivity']['value'])}."
        )
    better = [
        c["threshold"] for c in r["decision_curve"] if c["lightgbm_cal"] > max(c["treat_all"], 0)
    ]
    if better:
        out.append(
            f"**Decision curve**: the calibrated model has higher net benefit than treating everyone or no one for thresholds from {pct(min(better), 0)} to {pct(max(better), 0)} among those tried."
        )
    else:
        out.append(
            "**Decision curve**: the calibrated model does not beat treating everyone or no one at any threshold tried."
        )
    leak = r["leakage"]
    inflation = leak["auc_by_encounter"]["mean"] - leak["auc_by_patient"]["mean"]
    verdict = (
        f"a difference of {inflation:+.3f}: leakage inflated the estimate by more than 0.005"
        if inflation > 0.005
        else f"a difference of {inflation:+.3f}: no sign that leakage inflates the estimate here"
    )
    out.append(
        f"**Patient leakage**: the same model scores {leak['auc_by_encounter']['mean']:.3f} when stays are split at random and {leak['auc_by_patient']['mean']:.3f} when no patient appears on both sides "
        f"({leak['repeats']} repeat(s); {pct(leak['share_of_test_with_seen_patient'], 0)} of randomly split test stays belong to a patient seen in training); {verdict}."
    )
    top = ", ".join(f"`{i['feature']}`" for i in r["importance"][:3])
    out.append(f"**Drivers** (mean absolute TreeSHAP value): {top}.")
    return out


def fairness_findings(r):
    out = []
    for attribute, a in r["fairness"]["attributes"].items():
        worst = None
        for name, gap in a["gaps"].items():
            for metric in ("selection", "tpr"):
                g = gap[metric]
                if worst is None or abs(g["mean"]) > abs(worst[2]["mean"]):
                    worst = (name, metric, g)
        if worst is None:
            continue
        name, metric, g = worst
        what = "flagged share" if metric == "selection" else "share of readmissions caught"
        out.append(
            f"**By {ATTRIBUTE[attribute]}**: the largest gap to {a['reference']} is in the {what} of {name}: {g['mean'] * 100:+.1f} points "
            f"(95% CI {g['low'] * 100:+.1f} to {g['high'] * 100:+.1f}; {'interval excludes 0' if g['low'] > 0 or g['high'] < 0 else 'interval includes 0'})."
        )
    for attribute, rules in r["mitigation"].items():
        base, eq = rules["none"], rules["tpr"]
        out.append(
            f"**Equalising sensitivity across {ATTRIBUTE[attribute]} groups** by group-specific thresholds changes the overall readmissions caught from {pct(base['sensitivity'])} to {pct(eq['sensitivity'])} "
            f"and precision from {pct(base['ppv'])} to {pct(eq['ppv'])}, while the TPR gap goes from {base['tpr_gap'] * 100:.1f} to {eq['tpr_gap'] * 100:.1f} points."
        )
    return out


def survival_findings(s):
    summ, paired = s["summary"], {(p["a"], p["b"]): p for p in s["paired"]}
    p = paired[("full", "ecog")]
    gr = s["risk_groups"]["groups"]
    out = [
        f"**Discrimination**: out-of-fold C-index is {summ['full']['c_index']['mean']:.3f} for the full Cox model, {summ['karnofsky_ecog']['c_index']['mean']:.3f} for ECOG + Karnofsky, "
        f"{summ['ecog']['c_index']['mean']:.3f} for ECOG alone and {summ['age_sex']['c_index']['mean']:.3f} for age and sex ({s['n_patients']} patients, {s['events']} deaths). "
        f"Full against ECOG alone: {p['mean']:+.3f} (95% CI {p['low']:+.3f} to {p['high']:+.3f}; {sig(p['p_adjusted'])}).",
        f"**Risk groups**: the log-rank test across tertiles of out-of-fold risk has p = {s['risk_groups']['logrank']['p']:.4f}; one-year survival is {pct(gr['low']['survival_at_horizon'], 0)} in the low group and {pct(gr['high']['survival_at_horizon'], 0)} in the high group.",
    ]
    significant = [h for h in s["hazard_ratios"] if h["p"] < 0.05]
    if significant:
        out.append(
            "**Significant covariates** (full model): "
            + "; ".join(
                f"{h['label']} HR {h['hr']:.2f} per unit (p = {h['p']:.3f})" for h in significant
            )
            + "."
        )
    violated = [h for h in s["proportional_hazards"] if h["p"] < 0.05]
    out.append(
        "**Proportional hazards**: "
        + (
            f"residual correlation with time is significant (p < 0.05) for {', '.join(h['feature'] for h in violated)}; hazard ratios for those covariates are averages over time."
            if violated
            else "no covariate shows a significant trend of its Schoenfeld residuals with time."
        )
    )
    return out


def build_report(config: Config, readme: str | Path | None = "README.md") -> dict:
    out = Path(config.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    r, s = _load(config, "readmission"), _load(config, "survival")
    parts, summary, findings = [], {}, {}
    if r:
        figure_readmission(r, out / "readmission.png")
        figure_fairness(r, out / "fairness.png")
        findings["readmission"], findings["fairness"] = (
            readmission_findings(r),
            fairness_findings(r),
        )
        parts += [
            "### 30-day readmission (Diabetes 130-US hospitals)",
            "",
            *[f"- {x}" for x in findings["readmission"]],
            "",
            f"{r['n_encounters']:,} stays of {r['n_patients']:,} patients; test set = {r['n_test_patients']:,} patients never seen in training. "
            "Intervals are 95% bootstrap intervals that resample **patients**, not stays.",
            "",
            model_table(r),
            "",
            "Paired comparisons, Benjamini–Hochberg correction:",
            "",
            paired_table(r),
            "",
            "![calibration and decision curve](results/readmission.png)",
            "",
            "Use as a work-list for a care-transition programme:",
            "",
            top_table(r),
            "",
            "Decision-curve net benefit:",
            "",
            curve_table(r),
            "",
            "Does leaking patients across the split matter?",
            "",
            leakage_table(r),
            "",
            "### Fairness audit (race, gender and age are never model inputs)",
            "",
            *[f"- {x}" for x in findings["fairness"]],
            "",
        ]
        for attribute in r["fairness"]["attributes"]:
            parts += [fairness_table(r, attribute), ""]
        parts += [
            "![flag rate and sensitivity by group](results/fairness.png)",
            "",
            "Post-processing with group thresholds (a demonstration, not a recommendation):",
            "",
            mitigation_table(r),
            "",
        ]
        summary["readmission"] = r
    if s:
        figure_survival(s, out / "survival.png")
        findings["survival"] = survival_findings(s)
        parts += [
            "### Survival (NCCTG advanced lung cancer)",
            "",
            *[f"- {x}" for x in findings["survival"]],
            "",
            f"{s['n_patients']} patients, {s['events']} deaths, median follow-up {s['median_follow_up_days']:.0f} days. "
            f"Out-of-fold scores from {s['repeats']} repeats of {5}-fold cross-validation; intervals resample patients.",
            "",
            survival_table(s),
            "",
            "Paired bootstrap, Benjamini–Hochberg correction:",
            "",
            survival_paired_table(s),
            "",
            groups_table(s),
            "",
            "Full model fitted on all patients:",
            "",
            hazard_table(s),
            "",
            "![risk groups and hazard ratios](results/survival.png)",
            "",
        ]
        summary["survival"] = s
    if summary:
        summary["findings"] = findings
    block = "\n".join(parts)
    (out / "tables.md").write_text(block)
    (out / "summary.json").write_text(json.dumps(summary))
    if readme and Path(readme).exists():
        text = Path(readme).read_text()
        if START in text and END in text:
            head, rest = text.split(START, 1)
            _, tail = rest.split(END, 1)
            Path(readme).write_text(f"{head}{START}\n{block}\n{END}{tail}")
    return summary
