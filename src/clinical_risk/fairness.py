"""Group fairness audit of a risk flag, written from the definitions (no fairness library).

The model never sees race or gender. The audit asks whether outcomes still differ by group when
the top `budget` share of discharges is flagged for a care-transition programme."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import auc, flag_top
from .statistics import interval_of, patient_weights, two_sided_p


def group_table(y, flagged, p, groups: pd.Series, w=None) -> pd.DataFrame:
    """Per-group selection rate, TPR, FPR, PPV, AUC and calibration at one operating point."""
    w = np.ones(len(y)) if w is None else w
    rows = []
    for name, index in groups.groupby(groups).groups.items():
        i = groups.index.get_indexer(index)
        wi, yi, fi, pi = w[i], y[i], flagged[i], p[i]
        pos, neg = (wi * yi).sum(), (wi * (1 - yi)).sum()
        rows.append(
            {
                "group": name,
                "n": int(len(i)),
                "prevalence": (wi * yi).sum() / wi.sum(),
                "selection": (wi * fi).sum() / wi.sum(),
                "tpr": (wi * fi * yi).sum() / pos if pos else np.nan,
                "fpr": (wi * fi * (1 - yi)).sum() / neg if neg else np.nan,
                "ppv": (wi * fi * yi).sum() / (wi * fi).sum() if (wi * fi).sum() else np.nan,
                "auc": auc(yi, pi, wi) if 0 < yi.sum() < len(yi) else np.nan,
                "mean_predicted": np.average(pi, weights=wi),
                "observed": (wi * yi).sum() / wi.sum(),
            }
        )
    return pd.DataFrame(rows).set_index("group")


def audit(
    y,
    p,
    audit_frame: pd.DataFrame,
    patient_codes,
    budget: float,
    draws: int,
    seed: int,
    min_group: int = 300,
) -> dict:
    """Group metrics with patient-cluster bootstrap intervals for the gaps to the reference group
    (the largest one): selection-rate difference, TPR difference and FPR difference."""
    flagged = flag_top(p, budget)
    result = {"budget": budget, "overall": {"selection": float(flagged.mean())}, "attributes": {}}
    for attribute in audit_frame.columns:
        groups = audit_frame[attribute].reset_index(drop=True)
        keep = groups.map(groups.value_counts()) >= min_group
        sub = np.flatnonzero(keep.to_numpy())
        if groups.iloc[sub].nunique() < 2:
            continue
        g = groups.iloc[sub].reset_index(drop=True)
        ys, fs, ps = y[sub], flagged[sub], p[sub]
        table = group_table(ys, fs, ps, g)
        if attribute == "age_band":
            table = table.reindex([b for b in ("<50", "50-69", "70+") if b in table.index])
        reference = table["n"].idxmax()
        codes = patient_codes[sub]
        gaps = {
            name: {"selection": [], "tpr": [], "fpr": []}
            for name in table.index
            if name != reference
        }
        for w in patient_weights(codes, draws, seed):
            t = group_table(ys, fs, ps, g, w)
            for name in gaps:
                for metric in gaps[name]:
                    gaps[name][metric].append(t.loc[name, metric] - t.loc[reference, metric])
        result["attributes"][attribute] = {
            "reference": reference,
            "groups": {
                name: {
                    **{k: (None if pd.isna(v) else float(v)) for k, v in row.items()},
                    "n": int(row["n"]),
                }
                for name, row in table.iterrows()
            },
            "gaps": {
                name: {
                    m: {
                        **interval_of(np.array(v)[~np.isnan(v)]),
                        "p": two_sided_p(np.array(v)[~np.isnan(v)]),
                    }
                    for m, v in metrics.items()
                }
                for name, metrics in gaps.items()
            },
        }
    return result


def group_thresholds(scores, groups: pd.Series, rule: str, budget: float, y=None) -> dict:
    """Post-processing thresholds learned on validation scores.

    `selection`: every group flags the same share (`budget`). `tpr`: every group gets the
    sensitivity the single global threshold reaches overall."""
    scores, y = np.asarray(scores), None if y is None else np.asarray(y)
    out = {}
    if rule == "selection":
        for name in groups.unique():
            out[name] = float(np.quantile(scores[(groups == name).to_numpy()], 1 - budget))
        return out
    cut = np.quantile(scores, 1 - budget)
    target = ((scores >= cut) & (y == 1)).sum() / (y == 1).sum()
    for name in groups.unique():
        m = ((groups == name).to_numpy()) & (y == 1)
        out[name] = float(np.quantile(scores[m], 1 - target)) if m.sum() else float(cut)
    return out


def apply_thresholds(scores, groups: pd.Series, thresholds: dict) -> np.ndarray:
    cut = groups.map(thresholds).to_numpy(float)
    return np.asarray(scores) >= cut
