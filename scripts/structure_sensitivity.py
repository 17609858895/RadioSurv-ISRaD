"""Compare held-out retention on fixed sets of structures and rescore by site."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score


def scores(predictions, observations, target, prediction):
    """Weight records equally, or give every site equal total weight within an endpoint."""
    by_site = observations.site_id
    weights = by_site.map(1.0 / by_site.value_counts()).to_numpy()
    answer = {}
    for (mode, family), group in predictions.groupby(["mode", "family"]):
        idx = group.idx.to_numpy()
        if not np.array_equal(np.sort(idx), np.arange(len(observations))):
            raise ValueError(f"Missing or repeated {target} records for {mode}/{family}")
        if not np.allclose(group.y, observations[target].to_numpy()[idx]):
            raise ValueError(f"Observation index mismatch for {target}")
        values = group[prediction]
        answer.setdefault(mode, {})[family] = {
            "record": r2_score(group.y, values),
            "site": r2_score(group.y, values, sample_weight=weights[idx]),
        }
    return answer


def within_margin(scores_by_family, weight, margin):
    best = max(row[weight] for row in scores_by_family.values())
    return sorted(name for name, row in scores_by_family.items() if row[weight] >= best - margin)


def summarize(project):
    proc = project / "data" / "processed"
    results = project / "results"
    bulk = pd.read_parquet(proc / "layer_bulk14c.parquet").query("treatment == 'control'")
    incubation = pd.read_parquet(proc / "incubation_resp14c.parquet")
    incubation = incubation.loc[
        incubation.treatment.eq("control") & incubation.inc_type.isin(["root-picked soil", "soil w/ dead roots"])
    ]
    bp = pd.read_parquet(results / "11_equifinality_oof_bulk.parquet")
    rp = pd.read_parquet(results / "11_equifinality_oof_resp.parquet")
    bulk_scores = scores(bp, bulk, "d14c", "bulk_pred")
    resp_scores = scores(rp, incubation, "d14c_resp", "resp_pred")
    screen = {}
    for weight in ["record", "site"]:
        eligible = within_margin(bulk_scores["joint"], weight, 0.02)
        passes_resp = within_margin(resp_scores["joint"], weight, 0.05)
        screen[weight] = sorted(set(eligible).intersection(passes_resp))
    original = within_margin(bulk_scores["bulk"], "record", 0.02)
    shared = sorted(set(original).intersection(within_margin(bulk_scores["joint"], "record", 0.02)))
    panel = bp.pivot(index=["idx", "fold"], columns=["mode", "family"], values="S100")
    if len(panel) != len(bulk) or panel.isna().any().any():
        raise ValueError("The comparison requires a complete retention panel on the same layers and folds")
    fixed = {}
    for key, families in [("initial_bulk_screen", original), ("common_bulk_screen", shared)]:
        summaries = {}
        for mode in ["bulk", "joint"]:
            values = panel[mode][families]
            span = 100 * (values.max(axis=1) - values.min(axis=1))
            summaries[mode] = {
                "q25_median_q75_pp": span.quantile([.25, .5, .75]).tolist(),
                "median_by_fold_pp": span.groupby(level="fold").median().to_dict(),
            }
        fixed[key] = {"families": families, **summaries}
    return {
        "n_bulk": len(bulk), "bulk_sites": int(bulk.site_id.nunique()),
        "n_incubation": len(incubation), "incubation_sites": int(incubation.site_id.nunique()),
        "bulk_R2": bulk_scores, "incubation_R2": resp_scores,
        "passes_both_joint": screen, "fixed_sets": fixed,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    project = parser.parse_args().project
    output = project / "results" / "structure_sensitivity.json"
    output.write_text(json.dumps(summarize(project), indent=2) + "\n", encoding="utf8")
    print(output)
