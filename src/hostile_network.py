"""Draw the network of the most hostile communities (negative links only).

Nodes are the communities with the highest negative degree (negative links sent plus
received). Edges are negative links between them, drawn when a directed pair has at
least --min-links negative events. Node size grows with negative links sent; edge width
grows with the number of negative links on the pair.

Usage:
    python src/hostile_network.py data/processed/edges.csv --out figures/fig_hostile_network.pdf
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

try:  # run as a script
    from prediction_setup import load_edges
except ImportError:  # imported as src.hostile_network (tests)
    from src.prediction_setup import load_edges


def hostile_subgraph(df: pd.DataFrame, top: int = 20, min_links: int = 40):
    """Return (nodes, negative sent, negative received, pair table) for the drawing."""
    neg = df[df["sign"] < 0]
    sent = neg.groupby("src").size()
    recv = neg.groupby("dst").size()
    total = sent.add(recv, fill_value=0)
    order = pd.DataFrame({"total": total, "name": total.index}).sort_values(
        ["total", "name"], ascending=[False, True])
    nodes = list(order.index[:top])
    inside = neg[neg["src"].isin(nodes) & neg["dst"].isin(nodes)]
    pairs = inside.groupby(["src", "dst"]).size().rename("links").reset_index()
    pairs = pairs[pairs["links"] >= min_links].reset_index(drop=True)
    return nodes, sent.reindex(nodes).fillna(0), recv.reindex(nodes).fillna(0), pairs


def draw(nodes, sent, recv, pairs, path):
    """Two columns: net senders of negative links (left) and net receivers (right)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch

    senders = sorted([n for n in nodes if sent[n] >= recv[n]], key=lambda n: -sent[n])
    targets = sorted([n for n in nodes if sent[n] < recv[n]], key=lambda n: -recv[n])
    pos = {}
    for col, group in ((0.0, senders), (1.0, targets)):
        for i, n in enumerate(group):
            pos[n] = (col, 1 - (i + 0.5) / max(len(group), 1))
    fig, ax = plt.subplots(figsize=(3.4, 3.3))
    top = pairs["links"].max()
    for r in pairs.sort_values("links").itertuples():
        (x0, y0), (x1, y1) = pos[r.src], pos[r.dst]
        same = x0 == x1
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=5,
                                     connectionstyle=f"arc3,rad={0.35 if same else 0.0}",
                                     lw=0.3 + 2.7 * r.links / top, color="#D55E00",
                                     alpha=0.25 + 0.6 * r.links / top, shrinkA=4, shrinkB=4))
    for n, (x, y) in pos.items():
        role_sent = x == 0.0
        size = 12 + 260 * (sent[n] if role_sent else recv[n]) / max(sent.max(), recv.max())
        ax.scatter([x], [y], s=size, color="#D55E00" if role_sent else "#0072B2", zorder=3, linewidths=0)
        label = f"{n} ({int(sent[n] if role_sent else recv[n]):,})"
        ax.text(x - 0.06 if role_sent else x + 0.06, y, label, fontsize=5.6, va="center",
                ha="right" if role_sent else "left")
    ax.text(0.0, 1.04, "mostly send", fontsize=6.5, ha="center", color="#D55E00", weight="bold")
    ax.text(1.0, 1.04, "mostly receive", fontsize=6.5, ha="center", color="#0072B2", weight="bold")
    ax.set_xlim(-0.85, 1.85)
    ax.set_ylim(-0.02, 1.08)
    ax.set_axis_off()
    fig.tight_layout(pad=0.2)
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("edges")
    ap.add_argument("--out", type=Path, default=Path("figures/fig_hostile_network.pdf"))
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--min-links", type=int, default=40)
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    nodes, sent, recv, pairs = hostile_subgraph(load_edges(a.edges), a.top, a.min_links)
    draw(nodes, sent, recv, pairs, a.out)
    summary = {"nodes": [{"community": n, "negative_sent": int(sent[n]), "negative_received": int(recv[n])}
                         for n in nodes],
               "edges": int(len(pairs)), "edge_negative_links": int(pairs["links"].sum()),
               "top_pairs": pairs.sort_values("links", ascending=False).head(10).to_dict("records")}
    a.out.with_suffix(".json").write_text(json.dumps(summary, indent=2, default=int))
    print(json.dumps(summary, indent=2, default=int))


if __name__ == "__main__":
    main()
