"""Select the dense (multicut) parameters of a Hiera-U cells decoder on the neurite tuning volumes only.

The dense search of a decoder ('<session>/dense') selects one combination on eight volumes, two of which are not
neurites (platynereis_cells, synapsenet_compartments). This script selects again, with the rule of the search
(`parameter_search.select_combos`: the best mean relative CREMI score), from the combinations that the search
already swept, on the six neurite volumes. No new sweep is run. The result goes to
'<session>/dense_neurites/best_parameters.json', in the format of the search, for 'evaluate_decoder.py --params'.
A second set, selected on the two serial-section TEM volumes (TEM), goes to '<session>/dense_neurites_tem'.

With '--groups' it also prints the check of a rule with one combination per anisotropy group (see GROUPS).

    python reselect_dense_neurites.py <session folder> [--groups]
"""

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

NEURITES = ["cremi", "fafb", "hemibrain", "zebrafinch_j0126", "liconn", "xpress"]
TEM = ["cremi", "fafb"]
# The tuning volumes by their z/xy voxel ratio, from the acquisition of the datasets (not read from the data):
# cremi and fafb are ssTEM with 4 nm pixels and 40 nm sections; hemibrain (FIB-SEM, 8 nm), xpress (X-ray
# nanotomography) and liconn (expansion microscopy) are close to isotropic, zebrafinch_j0126 is SBEM with 9 nm
# pixels and 20 nm sections.
GROUPS = {"anisotropic": ["cremi", "fafb"], "isotropic": ["hemibrain", "zebrafinch_j0126", "liconn", "xpress"]}


def load_scores(session):
    """The mean CREMI score per combination (rows) and tuning volume (columns) over all stages of the search."""
    columns = {}
    for path in glob.glob(os.path.join(session, "dense", "tuning", "dense", "*", "ais", "*", "*", "*.per_image.npz")):
        name = os.path.basename(path)[:-len(".per_image.npz")]
        if ".shard" in name:
            continue
        data = np.load(path)
        params = [json.dumps(p, sort_keys=True) for p in json.loads(str(data["params"]))]
        columns.setdefault(name, []).append(pd.Series(data["scores"].mean(axis=1), index=params))
    scores = {name: pd.concat(parts) for name, parts in columns.items()}
    return pd.DataFrame({name: series[~series.index.duplicated()] for name, series in scores.items()})


def select(scores):
    """The winner of `parameter_search.select_combos` for a score where lower is better, and its summary."""
    n_combos = len(scores)
    scores = scores.dropna()
    relative = scores.min(axis=0) / scores
    mean = relative.mean(axis=1).sort_values(ascending=False)
    winner = mean.index[0]
    lodo = {}
    for name in relative.columns if relative.shape[1] > 1 else []:
        held_out_winner = relative.drop(columns=name).mean(axis=1).idxmax()
        lodo[name] = (held_out_winner == winner, relative.loc[held_out_winner, name], scores.loc[held_out_winner, name])
    summary = {
        "params": json.loads(winner), "n_datasets": relative.shape[1], "n_combos": len(scores),
        "n_combos_dropped": n_combos - len(scores), "mean_relative_score": float(mean.iloc[0]),
        "min_relative_score": float(relative.loc[winner].min()), "worst_dataset": relative.loc[winner].idxmin(),
        "lodo_same_winner": int(sum(same for same, *_ in lodo.values())),
        "lodo_mean_relative_score": float(np.mean([value for _, value, _ in lodo.values()])) if lodo else None,
        "scores": {name: float(scores.loc[winner, name]) for name in scores.columns},
    }
    return winner, summary, {name: float(score) for name, (_, _, score) in lodo.items()}


def main():
    session = os.path.abspath(sys.argv[1])
    scores = load_scores(session)
    with open(os.path.join(session, "dense", "best_parameters.json")) as f:
        stored = json.load(f)
    winner_all, _, _ = select(scores[stored["datasets"]])
    if json.loads(winner_all) != stored["params"]:
        raise RuntimeError(f"The selection on all volumes gives {winner_all}, not the stored {stored['params']}.")
    print(f"All {len(stored['datasets'])} volumes: {winner_all} (as stored)")

    winner, summary, lodo = select(scores[NEURITES])
    print(f"Neurites only: {winner}")
    table = pd.DataFrame({
        "all volumes": scores.loc[winner_all, NEURITES], "neurites only": scores.loc[winner, NEURITES],
        "neurites only, volume left out": pd.Series(lodo), "own best": scores[NEURITES].min(),
    })
    table.loc["mean"] = table.mean()
    print(table.round(3).to_string())

    if "--groups" in sys.argv:
        rule, held_out = {}, {}
        for group, names in GROUPS.items():
            group_winner, _, group_lodo = select(scores[names])
            print(f"Group '{group}' {names}: {group_winner}")
            rule.update(scores.loc[group_winner, names])
            held_out.update(group_lodo)
        check = pd.DataFrame({"one combination per group": pd.Series(rule), "volume left out": pd.Series(held_out)})
        check.loc["mean"] = check.mean()
        print(check.loc[NEURITES + ["mean"]].round(3).to_string())
        return

    # The second set: for serial-section TEM volumes, selected on the two ssTEM tuning volumes. The grouping was found
    # on the tuning data after the fact; the voxel ratios do not explain it (cremi 10, fafb 2.5 at 16x16x40 nm).
    _, summary_tem, _ = select(scores[TEM])
    sets = {
        "dense_neurites": (NEURITES, summary, "Selected again on the neurite volumes"),
        "dense_neurites_tem": (TEM, summary_tem, "Selected on the serial-section TEM neurite tuning volumes, for "
                               "the ssTEM test volumes (cremi, fafb, isbi2012, synapseweb, microns_basil),"),
    }
    for name, (datasets, set_summary, note) in sets.items():
        path = os.path.join(session, name, "best_parameters.json")
        if os.path.exists(path):
            with open(path) as f:
                if json.load(f)["params"] != set_summary["params"]:
                    raise RuntimeError(f"{path} holds other parameters than the selection: {set_summary['params']}.")
            print(f"Kept {path} (same parameters): {set_summary['params']}")
            continue
        result = {
            **{key: stored[key] for key in ("checkpoint", "checksum", "data", "check", "norm_percentiles", "n_samples")
               if key in stored},
            "mode": stored.get("mode", "ais"), "params": set_summary["params"], "min_size_per_dataset": {},
            "datasets": datasets, "summary": set_summary,
            "note": f"{note} from the sweeps of the 'dense' session of this folder "
                    "(reselect_dense_neurites.py, 2026-12-19).",
        }
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(result, f, indent=1)
        print(f"Wrote {path}: {set_summary['params']}")


if __name__ == "__main__":
    main()
