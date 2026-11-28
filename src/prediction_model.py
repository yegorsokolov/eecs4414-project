"""Role D (RQ3): features, baselines and the three-step logistic regression.

Builds on prediction_setup.py (weekly cut-offs, 90-day candidates, 7-day labels,
chronological split). For every candidate (u, v) at cut-off T, all features use only
events before T:

    activity   (24)  for u and v, over the last 7, 30 and 90 days:
                     sent, received, negative sent, negative received
    structure  (8)   past events u->v and v->u, past negative events u->v and v->u,
                     common neighbours, Jaccard, Adamic-Adar, preferential attachment
                     (undirected simple graph of the last 90 days)
    patterns   (20)  for u and v, the number of negative links in the last 7 days that
                     were a reciprocal / repeated / outward / converging / chain
                     follow-up (Delta = 7 days), with the node as sender or receiver

Models: logistic regression (L2) on log1p-transformed, standardized features, trained
in three steps (activity; + structure; + patterns), the penalty C chosen by validation
AUPRC. Baselines rank candidates by one structural score. Metrics: AUPRC (average
precision, pooled over test candidates) and Precision@100 (per week, averaged).

Usage:
    python src/prediction_model.py data/processed/edges.csv --outdir figures
    python src/prediction_model.py data/processed/edges.csv --outdir figures/title --provenance title
"""
from __future__ import annotations

import argparse
import json
import time
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.preprocessing import StandardScaler

try:  # run as a script: python src/prediction_model.py ...
    from prediction_setup import (HORIZON, LOOKBACK, candidates_and_labels, encode,
                                  load_edges, split_of, weekly_cutoffs)
except ImportError:  # imported as src.prediction_model (tests)
    from src.prediction_setup import (HORIZON, LOOKBACK, candidates_and_labels, encode,
                                      load_edges, split_of, weekly_cutoffs)

PATTERNS = ("reciprocal", "repeated", "outward", "converging", "chain")
PATTERN_WINDOW = pd.Timedelta(days=7)
ACTIVITY_WINDOWS = (7, 30, 90)
ACTIVITY = [f"{node}_{kind}_{w}d" for node in ("u", "v") for w in ACTIVITY_WINDOWS
            for kind in ("out", "in", "neg_out", "neg_in")]
STRUCTURE = ["past_uv", "past_vu", "neg_uv", "neg_vu", "common_neighbours", "jaccard",
             "adamic_adar", "pref_attachment"]
PATTERN_FEATURES = [f"{node}_{p}_{role}" for node in ("u", "v") for p in PATTERNS
                    for role in ("sent", "recv")]
FEATURE_SETS = {
    "activity": ACTIVITY,
    "activity+structure": ACTIVITY + STRUCTURE,
    "activity+structure+patterns": ACTIVITY + STRUCTURE + PATTERN_FEATURES,
}
BASELINES = {  # name -> feature used as the ranking score
    "common neighbours": "common_neighbours",
    "Jaccard": "jaccard",
    "Adamic-Adar": "adamic_adar",
    "preferential attachment": "pref_attachment",
    "past negative count": "neg_uv",
}
C_GRID = (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0)


# --------------------------------------------------------------------------- patterns
def pattern_flags(e: pd.DataFrame, window: pd.Timedelta = PATTERN_WINDOW) -> pd.DataFrame:
    """For every negative event e2=(x,y,t2), flag each pattern it completes.

    e2 is a follow-up of e1=(u,v,t1) when t2-window <= t1 < t2 (equal timestamps never
    count). Flags use earlier events only, so they never leak future information.
    The column sums equal the distinct follow-up counts D_P(window) of pattern_counts.py.
    """
    neg = e[e["neg"]]
    xs, ys = neg["u"].to_numpy(), neg["v"].to_numpy()
    ts = neg["ts"].to_numpy().astype("datetime64[ns]").astype("int64")  # pandas may store us
    w = int(window.value)
    out_t, in_t, pair_t = defaultdict(list), defaultdict(list), defaultdict(list)
    for x, y, t in zip(xs, ys, ts):  # events are time-sorted, so the lists are too
        out_t[x].append(t)
        in_t[y].append(t)
        pair_t[(x, y)].append(t)

    def n_in(lst, t):  # events in [t - w, t)
        return bisect_left(lst, t) - bisect_left(lst, t - w) if lst else 0

    flags = np.zeros((len(neg), 5), dtype=bool)
    empty = []
    for i, (x, y, t) in enumerate(zip(xs, ys, ts)):
        xy = n_in(pair_t.get((x, y), empty), t)          # earlier x->y
        yx = n_in(pair_t.get((y, x), empty), t)          # earlier y->x
        flags[i, 0] = yx > 0                              # reciprocal: e1 = (y, x)
        flags[i, 1] = xy > 0                              # repeated:   e1 = (x, y)
        flags[i, 2] = n_in(out_t.get(x, empty), t) - xy > 0   # outward:    e1 = (x, w), w != y
        flags[i, 3] = n_in(in_t.get(y, empty), t) - xy > 0    # converging: e1 = (w, y), w != x
        flags[i, 4] = n_in(in_t.get(x, empty), t) - yx > 0    # chain:      e1 = (w, x), w != y
    return pd.DataFrame(flags, columns=PATTERNS, index=neg.index)


# --------------------------------------------------------------------------- features
def _window(ts: np.ndarray, start, end) -> slice:
    return slice(np.searchsorted(ts, np.datetime64(start), "left"),
                 np.searchsorted(ts, np.datetime64(end), "left"))


def _lookup(keys_sorted: np.ndarray, counts: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Count for each query key (0 if absent); keys_sorted comes from np.unique."""
    if len(keys_sorted) == 0:
        return np.zeros(len(query), dtype=np.int64)
    pos = np.minimum(np.searchsorted(keys_sorted, query), len(keys_sorted) - 1)
    return np.where(keys_sorted[pos] == query, counts[pos], 0)


def week_features(e: pd.DataFrame, flags: pd.DataFrame, t: pd.Timestamp, n: int):
    """Feature matrix (raw counts and scores), labels and pair ids for cut-off t."""
    cand, labels, _, _ = candidates_and_labels(e, t, n)
    cu, cv = cand // n, cand % n
    ts = e["ts"].to_numpy()
    cols = {}

    # activity: node counts over 7/30/90 days
    for w in ACTIVITY_WINDOWS:
        sl = e.iloc[_window(ts, t - pd.Timedelta(days=w), t)]
        u, v, ng = sl["u"].to_numpy(), sl["v"].to_numpy(), sl["neg"].to_numpy()
        cnt = {"out": np.bincount(u, minlength=n), "in": np.bincount(v, minlength=n),
               "neg_out": np.bincount(u[ng], minlength=n), "neg_in": np.bincount(v[ng], minlength=n)}
        for kind, arr in cnt.items():
            cols[f"u_{kind}_{w}d"] = arr[cu]
            cols[f"v_{kind}_{w}d"] = arr[cv]

    # structure over the 90-day history
    past = e.iloc[_window(ts, t - LOOKBACK, t)]
    pu, pv, png = past["u"].to_numpy(), past["v"].to_numpy(), past["neg"].to_numpy()
    k_all, c_all = np.unique(pu.astype(np.int64) * n + pv, return_counts=True)
    k_neg, c_neg = np.unique(pu[png].astype(np.int64) * n + pv[png], return_counts=True)
    rev = cv.astype(np.int64) * n + cu
    cols["past_uv"] = _lookup(k_all, c_all, cand)
    cols["past_vu"] = _lookup(k_all, c_all, rev)
    cols["neg_uv"] = _lookup(k_neg, c_neg, cand)
    cols["neg_vu"] = _lookup(k_neg, c_neg, rev)
    a = sparse.coo_matrix((np.ones(len(pu)), (pu, pv)), shape=(n, n)).tocsr()
    a = ((a + a.T) > 0).astype(np.float32).tocsr()          # undirected, simple
    deg = np.asarray(a.sum(axis=1)).ravel()
    common = a[cu].multiply(a[cv]).tocsr()
    cn = np.asarray(common.sum(axis=1)).ravel()
    aa = common @ (1.0 / np.log(np.maximum(deg, 2.0)))
    cols["common_neighbours"] = cn
    cols["jaccard"] = cn / np.maximum(deg[cu] + deg[cv] - cn, 1.0)
    cols["adamic_adar"] = np.asarray(aa).ravel()
    cols["pref_attachment"] = deg[cu] * deg[cv]

    # patterns: follow-ups completed in the last 7 days, by sender and receiver
    sl = _window(ts, t - PATTERN_WINDOW, t)
    recent = e.iloc[sl]
    recent = recent[recent["neg"]]
    f = flags.loc[recent.index]
    for p in PATTERNS:
        hit = f[p].to_numpy()
        sent = np.bincount(recent["u"].to_numpy()[hit], minlength=n)
        recv = np.bincount(recent["v"].to_numpy()[hit], minlength=n)
        cols[f"u_{p}_sent"], cols[f"u_{p}_recv"] = sent[cu], recv[cu]
        cols[f"v_{p}_sent"], cols[f"v_{p}_recv"] = sent[cv], recv[cv]

    x = pd.DataFrame(cols)[ACTIVITY + STRUCTURE + PATTERN_FEATURES].astype(np.float32)
    return x, labels, cand


def build_dataset(e: pd.DataFrame, train_neg_rate: float, seed: int):
    """Stack weekly features per split. Training negatives are subsampled."""
    n = e.attrs["n_nodes"]
    flags = pattern_flags(e)
    rng = np.random.default_rng(seed)
    parts = defaultdict(list)
    for t in weekly_cutoffs(e["ts"].iloc[0], e["ts"].iloc[-1]):
        s = split_of(t)
        if s is None:
            continue
        x, y, cand = week_features(e, flags, t, n)
        if s == "train" and train_neg_rate < 1:
            keep = y | (rng.random(len(y)) < train_neg_rate)
            x, y, cand = x[keep], y[keep], cand[keep]
        x["week"] = np.int32(len(parts[s]))
        x["y"] = y
        parts[s].append(x)
    data = {s: pd.concat(v, ignore_index=True) for s, v in parts.items()}
    return data, flags


# --------------------------------------------------------------------------- evaluation
def transform(x: pd.DataFrame) -> np.ndarray:
    return np.log1p(np.maximum(x.to_numpy(np.float64), 0.0))


def score(scaler, model, df: pd.DataFrame, features, chunk: int = 300_000) -> np.ndarray:
    """Model scores in chunks, so millions of rows fit in memory."""
    out = np.empty(len(df))
    for i in range(0, len(df), chunk):
        part = df[features].iloc[i:i + chunk]
        out[i:i + chunk] = model.decision_function(scaler.transform(transform(part)))
    return out


def precision_at_k(df: pd.DataFrame, score: np.ndarray, k: int = 100) -> float:
    d = pd.DataFrame({"week": df["week"].to_numpy(), "y": df["y"].to_numpy(),
                      "s": score, "r": np.random.default_rng(0).random(len(df))})
    top = d.sort_values(["week", "s", "r"], ascending=[True, False, False]).groupby("week").head(k)
    return float(top.groupby("week")["y"].mean().mean())


def evaluate(df: pd.DataFrame, score: np.ndarray) -> dict:
    return {"auprc": float(average_precision_score(df["y"], score)),
            "p_at_100": precision_at_k(df, score)}


def fit_model(train, val, features):
    """Pick C by validation AUPRC; return fitted scaler, model, C and the grid scores."""
    scaler = StandardScaler().fit(transform(train[features]))
    xtr = scaler.transform(transform(train[features]))
    grid, best = {}, None
    for c in C_GRID:
        m = LogisticRegression(C=c, max_iter=2000).fit(xtr, train["y"])
        grid[c] = float(average_precision_score(val["y"], score(scaler, m, val, features)))
        if best is None or grid[c] > grid[best[0]]:
            best = (c, m)
    return scaler, best[1], best[0], grid


def week_bootstrap(df: pd.DataFrame, s1: np.ndarray, s2: np.ndarray, reps: int, seed: int):
    """95% interval for AUPRC(s1) - AUPRC(s2), resampling whole test weeks."""
    rng = np.random.default_rng(seed)
    weeks = df["week"].to_numpy()
    idx = [np.flatnonzero(weeks == w) for w in np.unique(weeks)]
    y = df["y"].to_numpy()
    diffs = []
    for _ in range(reps):
        rows = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
        diffs.append(average_precision_score(y[rows], s1[rows]) - average_precision_score(y[rows], s2[rows]))
    return [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]


def plot_pr(test, curves, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .25})
    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    styles = {"activity+structure+patterns": ("#D55E00", "-"), "activity+structure": ("#0072B2", "-"),
              "activity": ("#009E73", "-"), "past negative count": ("#555555", "--"),
              "Adamic-Adar": ("#999999", ":")}
    for name, score in curves.items():
        p, r, _ = precision_recall_curve(test["y"], score)
        c, ls = styles.get(name, ("#000000", "-"))
        ax.plot(r, p, color=c, ls=ls, lw=1.2, label=name)
    ax.axhline(test["y"].mean(), color="#bbbbbb", lw=.8, ls="-.", label="random")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_ylim(0, 1); ax.set_xlim(0, 1)
    ax.legend(frameon=False, fontsize=6.5, loc="upper right")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("edges")
    ap.add_argument("--outdir", type=Path, default=Path("figures"))
    ap.add_argument("--provenance", choices=("title", "body"), help="use only title or body links")
    ap.add_argument("--train-neg-rate", type=float, default=0.1,
                    help="share of training negatives kept (positives are all kept)")
    ap.add_argument("--bootstrap", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    a.outdir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    edges_path = a.edges
    if a.provenance:  # robustness: keep only title or only body links
        raw = pd.read_csv(a.edges)
        raw = raw[raw["provenance"].astype(str).str.contains(a.provenance)]
        edges_path = str(a.outdir / f"_{a.provenance}_edges.csv")
        raw.to_csv(edges_path, index=False)
    df = load_edges(edges_path)
    if a.provenance:
        Path(edges_path).unlink()
    e = encode(df)
    data, flags = build_dataset(e, a.train_neg_rate, a.seed)
    train, val, test = data["train"], data["val"], data["test"]
    print(f"built features in {time.perf_counter() - t0:.0f}s:",
          {k: (len(v), int(v['y'].sum())) for k, v in data.items()})

    results = {"rows": {k: int(len(v)) for k, v in data.items()},
               "positives": {k: int(v["y"].sum()) for k, v in data.items()},
               "test_positive_rate": float(test["y"].mean()),
               "pattern_flag_totals": {p: int(flags[p].sum()) for p in PATTERNS},
               "train_neg_rate": a.train_neg_rate, "models": {}, "baselines": {}}
    scores = {}
    for name, feats in FEATURE_SETS.items():
        scaler, model, c, grid = fit_model(train, val, feats)
        s_val = score(scaler, model, val, feats)
        s_test = score(scaler, model, test, feats)
        scores[name] = s_test
        results["models"][name] = {"C": c, "val_grid_auprc": grid, "val": evaluate(val, s_val),
                                   "test": evaluate(test, s_test), "n_features": len(feats)}
        if name.endswith("patterns"):
            results["models"][name]["coefficients"] = dict(zip(feats, map(float, model.coef_[0])))
        print(name, results["models"][name]["test"], "C =", c)
    for name, col in BASELINES.items():
        tie = np.random.default_rng(a.seed).random(len(test)) * 1e-9  # random tie-break
        s = test[col].to_numpy(np.float64) + tie * (1 + test[col].to_numpy(np.float64))
        scores[name] = s
        results["baselines"][name] = {"test": evaluate(test, s), "val": evaluate(val, val[col].to_numpy(np.float64))}
        print(name, results["baselines"][name]["test"])
    full, no_pat = scores["activity+structure+patterns"], scores["activity+structure"]
    results["bootstrap_patterns_gain_auprc_95ci"] = week_bootstrap(test, full, no_pat, a.bootstrap, a.seed)
    results["bootstrap_structure_gain_auprc_95ci"] = week_bootstrap(
        test, no_pat, scores["activity"], a.bootstrap, a.seed)
    results["runtime_seconds"] = round(time.perf_counter() - t0, 1)
    (a.outdir / "rq3_results.json").write_text(json.dumps(results, indent=2))
    plot_pr(test, {k: scores[k] for k in ("activity+structure+patterns", "activity+structure", "activity",
                                          "past negative count", "Adamic-Adar")},
            a.outdir / "fig_pr_curves.pdf")
    print(json.dumps({k: results[k] for k in ("bootstrap_patterns_gain_auprc_95ci",
                                               "bootstrap_structure_gain_auprc_95ci", "runtime_seconds")}))


if __name__ == "__main__":
    main()
