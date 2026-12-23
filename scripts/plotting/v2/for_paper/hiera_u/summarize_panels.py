"""Print the automatic panel scores of Figures 2, 3 and 6 from the tables in this folder (collect_figure*_results.py).

Per panel and domain: the mean score of every method of the panel (PANEL_METHODS and METHODS of the plotting scripts,
micro-sam in AIS like FIGURE_MODES), with micro-sam2 as the Hiera-U decoders in AIS (Figures 2 and 3: hvit_t, hvit_s,
hvit_l; Figure 6: hvit_s_em_mito / hvit_s_em_nuclei). Figures 2 and 3 average over the datasets; Figure 6 pools the
volumes of a group (POOLED) weighted by their test crops, then averages over the groups, as plots_for_figure6.py.
The score is the mSA, or the CREMI score (lower is better) for the EM neurites.

    python summarize_panels.py [output markdown]
"""

import ast
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def settings(figure):
    tree = ast.parse(open(os.path.join(HERE, "..", f"plots_for_{figure}.py")).read())
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except Exception:
                pass
    return out


def pick(table, method, models, mode):
    """The rows of a method: per dataset the first of 'models' that has a row."""
    rows = table[table["method"] == method]
    if mode is not None:
        rows = rows[rows["mode"].fillna("") == mode]
    else:
        rows = rows[rows["mode"].fillna("") == ""]
    out = []
    for dataset, group in rows.groupby("dataset"):
        for model in models:
            hit = group[group["model"] == model]
            if len(hit):
                out.append(hit.iloc[0])
                break
    return pd.DataFrame(out)


def panel_score(rows, datasets, metric, pooled=None):
    """The panel score and the datasets without a result."""
    scores = rows.set_index("dataset")[metric] if len(rows) else pd.Series(dtype=float)
    weights = rows.set_index("dataset")["n_samples"] if len(rows) else pd.Series(dtype=float)
    values, missing = [], []
    for name in datasets:
        members = (pooled or {}).get(name, [name])
        have = [m for m in members if m in scores.index and pd.notna(scores[m])]
        missing += [m for m in members if m not in have]
        if not have:
            continue
        if len(members) == 1:
            values.append(scores[have[0]])
        else:
            values.append(sum(scores[m] * weights[m] for m in have) / sum(weights[m] for m in have))
    return (sum(values) / len(values) if values else float("nan")), missing


def figure_lines(figure, tables, micro_sam2_models):
    s = settings(figure)
    lines = []
    figure_modes = settings("figure2")["FIGURE_MODES"]
    for panel, domains in s["PANEL_DATASETS"].items():
        spec = s["PANELS"][panel]
        if figure == "figure6":
            table, metric, lower = tables[panel], "msa", False
        else:
            category, structure = spec[0], spec[1]
            metric = spec[3] if len(spec) > 3 else "msa"
            lower = metric == "cremi"
            table = tables[3 if figure == "figure3" else 2]
            table = table[(table["category"] == category) & (table["structure"] == structure)]
        pooled = s.get("POOLED") if figure == "figure6" else None
        for domain, datasets in domains.items():
            results = []
            for name in s["PANEL_METHODS"][panel]:
                method, models, mode = s["METHODS"][name]
                models = s.get("PANEL_MODELS", {}).get(panel, {}).get(name, models)
                if name == "micro-sam2":
                    continue
                mode = figure_modes.get(name, mode)
                score, missing = panel_score(pick(table, method, models, mode), datasets, metric, pooled)
                results.append((name, score, missing))
            ours = []
            for model in micro_sam2_models:
                score, missing = panel_score(pick(table, "micro-sam2", (model,), "ais"), datasets, metric, pooled)
                ours.append((f"micro-sam2 {model} Hiera-U", score, missing))
            baselines = [r for r in results if r[1] == r[1]]
            best = (min if lower else max)(baselines, key=lambda r: r[1]) if baselines else ("-", float("nan"), [])
            main = ours[-1]
            gap = (best[1] - main[1]) if lower else (main[1] - best[1])
            verdict = "ahead" if gap >= 0 else "BEHIND"
            ours_text = " / ".join(f"{r[0].split()[1]} {r[1]:.3f}" for r in ours)
            lines.append(
                f"| {figure[-1]} | {panel} {domain}{' (lower better)' if lower else ''} | {ours_text} | "
                f"{best[0]} {best[1]:.3f} | {gap:+.3f} | {verdict} |"
            )
            for name, score, missing in results + ours:
                if missing:
                    lines.append(f"|   | missing for {name}: {', '.join(missing)} | | | | |")
    return lines


def main():
    tables = {
        2: pd.read_csv(os.path.join(HERE, "cells_automatic_segmentation_2d_results.csv")),
        3: pd.read_csv(os.path.join(HERE, "cells_automatic_segmentation_3d_results.csv")),
        "em_mito": pd.read_csv(os.path.join(HERE, "em_mito_automatic_segmentation_3d_results.csv")),
        "em_nuclei": pd.read_csv(os.path.join(HERE, "em_nuc_automatic_segmentation_3d_results.csv")),
    }
    lines = [
        "| Fig | Panel | micro-sam2 Hiera-U AIS (t / s / l; Fig 6: s) | best baseline | micro-sam2 - best | |",
        "|---|---|---|---|---|---|",
    ]
    lines += figure_lines("figure2", tables, ("hvit_t", "hvit_s", "hvit_l"))
    lines += figure_lines("figure3", tables, ("hvit_t", "hvit_s", "hvit_l"))
    lines += figure_lines("figure6", tables, ("hvit_s",))
    text = "\n".join(lines)
    print(text)
    if len(sys.argv) > 1:
        open(sys.argv[1], "w").write(text + "\n")


if __name__ == "__main__":
    main()
