"""Final-report figures built from saved results (no recomputation).

    figures/fig_null_z.pdf        z-scores of distinct follow-ups under both null models
    figures/fig_coefficients.pdf  largest standardized weights of the full RQ3 model

Usage:
    python src/make_final_figures.py --figures figures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

PATTERNS = ("reciprocal", "repeated", "outward", "converging", "chain")
GROUP_COLORS = {"activity": "#009E73", "structure": "#0072B2", "patterns": "#D55E00"}
PATTERN_WORDS = ("reciprocal", "repeated", "outward", "converging", "chain")
STRUCTURE = {"past_uv", "past_vu", "neg_uv", "neg_vu", "common_neighbours", "jaccard",
             "adamic_adar", "pref_attachment"}
LABELS = {"past_uv": "past links u→v", "past_vu": "past links v→u", "neg_uv": "past negative u→v",
          "neg_vu": "past negative v→u", "common_neighbours": "common neighbours",
          "jaccard": "Jaccard", "adamic_adar": "Adamic-Adar", "pref_attachment": "pref. attachment"}


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .25, "axes.axisbelow": True})
    return plt


def group_of(feature: str) -> str:
    if feature in STRUCTURE:
        return "structure"
    return "patterns" if any(p in feature for p in PATTERN_WORDS) else "activity"


def label_of(feature: str) -> str:
    if feature in LABELS:
        return LABELS[feature]
    node, rest = feature.split("_", 1)
    return f"{node}: {rest.replace('_', ' ')}"


def null_z_figure(figures: Path, metric: str = "distinct_followups"):
    plt = _style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.1), sharey=True)
    colors = {1: "#9ecae1", 3: "#4292c6", 7: "#08519c"}
    for ax, (name, title) in zip(axes, (("time_shuffle", "Time shuffle"), ("sign_shuffle", "Sign shuffle"))):
        d = pd.read_csv(figures / f"{name}.csv")
        d = d[d["metric"] == metric]
        for j, delta in enumerate((1, 3, 7)):
            z = [float(d[(d.delta_days == delta) & (d.pattern == p)]["z_score"].iloc[0]) for p in PATTERNS]
            ax.bar([i + (j - 1) * 0.27 for i in range(5)], z, 0.27, color=colors[delta],
                   label=f"Δ = {delta} d")
        ax.axhline(0, color="#333333", lw=.6)
        for ref in (-2, 2):
            ax.axhline(ref, color="#999999", lw=.5, ls="--")
        ax.set_yscale("symlog", linthresh=2)
        ticks = [-20, -2, 0, 2, 10, 100]
        ax.set_yticks(ticks, [str(t) for t in ticks])
        ax.set_xticks(range(5), [p.capitalize() for p in PATTERNS])
        ax.set_title(title, fontsize=8)
    axes[0].set_ylabel("z-score (symlog)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=6.5, loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(figures / "fig_null_z.pdf")
    plt.close(fig)


def coefficient_figure(figures: Path, top: int = 16):
    plt = _style()
    r = json.loads((figures / "rq3_results.json").read_text())
    coef = r["models"]["activity+structure+patterns"]["coefficients"]
    items = sorted(coef.items(), key=lambda kv: -abs(kv[1]))[:top][::-1]
    fig, ax = plt.subplots(figsize=(3.3, 2.9))
    ax.barh([label_of(k) for k, _ in items], [v for _, v in items],
            color=[GROUP_COLORS[group_of(k)] for k, _ in items])
    ax.axvline(0, color="#333333", lw=.6)
    ax.set_xlabel("Standardized coefficient")
    ax.tick_params(axis="y", labelsize=6.5)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=g) for g, c in GROUP_COLORS.items()],
              frameon=False, fontsize=6.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(figures / "fig_coefficients.pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figures", type=Path, default=Path("figures"))
    a = ap.parse_args()
    null_z_figure(a.figures)
    coefficient_figure(a.figures)
    print("wrote", a.figures / "fig_null_z.pdf", "and", a.figures / "fig_coefficients.pdf")


if __name__ == "__main__":
    main()
