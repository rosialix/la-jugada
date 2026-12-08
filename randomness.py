"""Randomness tests for Triple A/B history (data/triples.csv).

Answers one question before any forecasting: is there structure in the draws
that a model could exploit, or are they indistinguishable from uniform,
independent draws?

Every p-value is corrected with Benjamini-Hochberg across the whole battery,
because with ~100 tests a handful will look "significant" by chance alone.

Usage:
    python3 randomness.py [--alpha 0.05]
"""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DATA_FILE = Path(__file__).resolve().parent / "data" / "triples.csv"
POSITIONS = ("hundreds", "tens", "units")
MIN_EXPECTED = 5  # pool chi-square bins below this expected count

# Theoretical distributions over the 1,000 equally likely numbers.
_ALL = np.array([[n // 100, n // 10 % 10, n % 10] for n in range(1000)])
SUM_PROBS = np.bincount(_ALL.sum(axis=1), minlength=28) / 1000
SHAPE_PROBS = {"distinct": 0.72, "pair": 0.27, "triple": 0.01}


def load(path=DATA_FILE):
    df = pd.read_csv(path, dtype=str)
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = df["number"].astype(int)
    for i, name in enumerate(POSITIONS):
        df[name] = df["number"].str[i].astype(int)
    df["terminal"] = df["value"] % 100
    df["digit_sum"] = df[list(POSITIONS)].sum(axis=1)
    distinct = df[list(POSITIONS)].nunique(axis=1)
    df["shape"] = distinct.map({3: "distinct", 2: "pair", 1: "triple"})
    df = df.sort_values(["lottery", "series", "date", "draw_time"]).reset_index(drop=True)
    # Draw order within the day (1st, 2nd, 3rd), comparable across lotteries.
    df["slot"] = df.groupby(["lottery", "series", "date"]).cumcount() + 1
    return df


def pooled_chisquare(observed, expected_probs):
    """Goodness of fit, merging adjacent low-expectation bins."""
    observed = np.asarray(observed, dtype=float)
    expected = np.asarray(expected_probs, dtype=float) * observed.sum()
    obs_bins, exp_bins, o_acc, e_acc = [], [], 0.0, 0.0
    for o, e in zip(observed, expected):
        o_acc, e_acc = o_acc + o, e_acc + e
        if e_acc >= MIN_EXPECTED:
            obs_bins.append(o_acc)
            exp_bins.append(e_acc)
            o_acc = e_acc = 0.0
    if e_acc > 0:
        obs_bins[-1] += o_acc
        exp_bins[-1] += e_acc
    stat, p = stats.chisquare(obs_bins, exp_bins)
    return stat, len(obs_bins) - 1, p


def contingency(a, b, levels_a, levels_b):
    table = pd.crosstab(
        pd.Categorical(a, categories=levels_a),
        pd.Categorical(b, categories=levels_b),
        dropna=False,
    ).to_numpy()
    table = table[table.sum(axis=1) > 0][:, table.sum(axis=0) > 0]
    stat, p, dof, _ = stats.chi2_contingency(table, correction=False)
    return stat, dof, p


def series_tests(g):
    """Single-series tests: uniformity, shape, serial dependence, time of day."""
    out = []
    n = len(g)

    for pos in POSITIONS:
        counts = np.bincount(g[pos], minlength=10)
        stat, p = stats.chisquare(counts)
        out.append(("digit uniform", pos, n, stat, 9, p))

    stat, p = stats.chisquare(np.bincount(g["terminal"], minlength=100))
    out.append(("terminal uniform", "00-99", n, stat, 99, p))

    stat, p = stats.chisquare(np.bincount(g["value"], minlength=1000))
    out.append(("number uniform", "000-999", n, stat, 999, p))

    stat, dof, p = pooled_chisquare(np.bincount(g["digit_sum"], minlength=28), SUM_PROBS)
    out.append(("digit sum", "0-27", n, stat, dof, p))

    shape_counts = [int((g["shape"] == k).sum()) for k in SHAPE_PROBS]
    stat, dof, p = pooled_chisquare(shape_counts, list(SHAPE_PROBS.values()))
    out.append(("shape", "distinct/pair/triple", n, stat, dof, p))

    # Serial: does a digit depend on the previous draw's digit (same position)?
    for pos in POSITIONS:
        prev, curr = g[pos].to_numpy()[:-1], g[pos].to_numpy()[1:]
        stat, dof, p = contingency(prev, curr, range(10), range(10))
        out.append(("serial digit", pos, n - 1, stat, dof, p))

    # Exact repeat of terminal / number in consecutive draws vs 1/100, 1/1000.
    term = g["terminal"].to_numpy()
    hits = int((term[1:] == term[:-1]).sum())
    p = stats.binomtest(hits, n - 1, 0.01).pvalue
    out.append(("repeat terminal", f"{hits}/{n - 1}", n - 1, hits, 0, p))

    # Time of day: digit distribution by daily slot.
    for pos in POSITIONS:
        stat, dof, p = contingency(g["slot"], g[pos], sorted(g["slot"].unique()), range(10))
        out.append(("digit by slot", pos, n, stat, dof, p))

    # Gap test on terminals: waiting time between repeats vs geometric(1/100).
    gaps = []
    last_seen = {}
    for i, t in enumerate(term):
        if t in last_seen:
            gaps.append(i - last_seen[t])
        last_seen[t] = i
    gaps = np.array(gaps)
    edges = [1, 11, 26, 51, 101, 201, 401, np.inf]
    observed = [int(((gaps >= lo) & (gaps < hi)).sum()) for lo, hi in zip(edges[:-1], edges[1:])]
    geo = stats.geom(0.01)
    probs = [geo.cdf(hi - 1) - geo.cdf(lo - 1) if np.isfinite(hi) else geo.sf(lo - 1)
             for lo, hi in zip(edges[:-1], edges[1:])]
    # Gaps are censored by the history length; compare shapes on observed total.
    probs = np.array(probs) / np.sum(probs)
    stat, dof, p = pooled_chisquare(observed, probs)
    out.append(("terminal gaps", "geometric", len(gaps), stat, dof, p))
    return out


def paired_tests(a, b, label):
    """Compare two series drawn at the same moments (A vs B, or two lotteries)."""
    out = []
    n = len(a)
    for pos in POSITIONS:
        stat, dof, p = contingency(a[pos], b[pos], range(10), range(10))
        out.append((f"{label} digit indep", pos, n, stat, dof, p))
        hits = int((a[pos].to_numpy() == b[pos].to_numpy()).sum())
        p = stats.binomtest(hits, n, 0.1).pvalue
        out.append((f"{label} digit match", f"{pos} {hits}/{n}", n, hits, 0, p))
    hits = int((a["terminal"].to_numpy() == b["terminal"].to_numpy()).sum())
    out.append((f"{label} terminal match", f"{hits}/{n}", n, hits, 0,
                stats.binomtest(hits, n, 0.01).pvalue))
    hits = int((a["value"].to_numpy() == b["value"].to_numpy()).sum())
    out.append((f"{label} number match", f"{hits}/{n}", n, hits, 0,
                stats.binomtest(hits, n, 0.001).pvalue))
    return out


def run(df):
    rows = []

    for (lottery, series), g in df.groupby(["lottery", "series"]):
        for test, detail, n, stat, dof, p in series_tests(g):
            rows.append((test, lottery, series, detail, n, stat, dof, p))

    # A vs B of the same draw.
    for lottery, g in df.groupby("lottery"):
        wide = g.pivot_table(index="draw_id", columns="series", values="value", aggfunc="first").dropna()
        a = df.loc[(df.lottery == lottery) & (df.series == "A")].set_index("draw_id").loc[wide.index]
        b = df.loc[(df.lottery == lottery) & (df.series == "B")].set_index("draw_id").loc[wide.index]
        for test, detail, n, stat, dof, p in paired_tests(a, b, "A vs B"):
            rows.append((test, lottery, "A-B", detail, n, stat, dof, p))

    # Lottery vs lottery: same date, same daily slot, same series.
    keyed = df.set_index(["date", "slot", "series"])
    for l1, l2 in combinations(sorted(df["lottery"].unique()), 2):
        x, y = keyed[keyed.lottery == l1], keyed[keyed.lottery == l2]
        common = x.index.intersection(y.index)
        for test, detail, n, stat, dof, p in paired_tests(x.loc[common], y.loc[common], "cross"):
            rows.append((test, f"{l1}~{l2}", "same slot", detail, n, stat, dof, p))

    report = pd.DataFrame(rows, columns=["test", "lottery", "series", "detail", "n", "stat", "dof", "p"])
    report["p_bh"] = stats.false_discovery_control(report["p"], method="bh")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Randomness tests for Triple A/B history")
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args(argv)

    report = run(load())
    report["raw<α"] = report["p"] < args.alpha
    report["BH<α"] = report["p_bh"] < args.alpha

    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 500)
    fmt = report.copy()
    fmt["stat"] = fmt["stat"].map(lambda v: f"{v:.1f}")
    fmt["p"] = fmt["p"].map(lambda v: f"{v:.4f}")
    fmt["p_bh"] = fmt["p_bh"].map(lambda v: f"{v:.4f}")
    print(fmt.to_string(index=False))
    print()
    print(f"tests: {len(report)} · raw p<{args.alpha}: {int(report['raw<α'].sum())} "
          f"(expected by chance ≈ {len(report) * args.alpha:.1f}) · "
          f"significant after BH: {int(report['BH<α'].sum())}")


if __name__ == "__main__":
    main()
