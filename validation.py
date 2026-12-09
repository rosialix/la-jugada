"""Walk-forward validation of the Triple A/B forecasting candidates.

The randomness tests (randomness.py) found in-sample structure in Zulia and
Caracas: fewer numbers with repeated digits and biased digit frequencies. This
module checks whether that structure predicts draws the model has NOT seen.

Protocol (no look-ahead):
  * Expanding window, retrained at the start of every calendar month on all
    draws before that month; it then forecasts every draw of that month.
  * The first TRAIN_MONTHS months are training only.
  * Each method outputs a probability for all 1,000 numbers.

Methods:
  uniform   every number 1/1000 (control)
  shape     reweights numbers by how often their shape (distinct / pair /
            triple digits) came out, versus theory
  digits    product of smoothed digit frequencies per position
Both weight each training draw by recency (half-life HALF_LIFE_DAYS), chosen on
draws before 2026-02-02 and confirmed on the draws after.
  combined  digits x shape

Metrics, per method, against the uniform control:
  llr       mean log-likelihood ratio per draw (the most sensitive measure;
            > 0 means the method gave the actual winner more probability than
            chance). x_chance = exp(llr). One-sided t-test.
  topN      share of draws where the winner was in the method's top N numbers,
            versus N/1000. One-sided binomial test.
  term10    same with the top 10 terminals (last two digits), versus 10%.

Usage:
    python3 validation.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from randomness import POSITIONS, load

TRAIN_MONTHS = 12
HALF_LIFE_DAYS = 180.0  # a draw this old weighs half as much as the latest one
DIGIT_SMOOTHING = 20.0  # pseudo-counts per digit: shrinks small samples toward 10%
TOP_NS = (10, 50, 100)
TOP_TERMINALS = 10
METHODS = ("uniform", "shape", "digits", "combined")

ALL_DIGITS = np.array([[n // 100, n // 10 % 10, n % 10] for n in range(1000)])
_DISTINCT = np.array([len(set(row)) for row in ALL_DIGITS])
SHAPE_INDEX = np.select([_DISTINCT == 3, _DISTINCT == 2], [0, 1], 2)  # 0 distinct, 1 pair, 2 triple
SHAPE_THEORY = np.array([0.72, 0.27, 0.01])
TERMINAL_OF = np.arange(1000) % 100

REPORT_FILE = Path(__file__).resolve().parent / "data" / "validation_report.csv"


def fit(train):
    """Return the probability vector over 000-999 for every method."""
    numbers = train["value"].to_numpy()
    # Recent draws count more: the digit and shape biases drift over time.
    age_days = (train["date"].max() - train["date"]).dt.days.to_numpy()
    weights = 0.5 ** (age_days / HALF_LIFE_DAYS)
    digit_probs = []
    for i in range(3):
        counts = np.bincount(ALL_DIGITS[numbers, i], weights=weights, minlength=10) + DIGIT_SMOOTHING
        digit_probs.append(counts / counts.sum())
    digit_p = digit_probs[0][ALL_DIGITS[:, 0]] * digit_probs[1][ALL_DIGITS[:, 1]] * digit_probs[2][ALL_DIGITS[:, 2]]

    shape_counts = np.bincount(SHAPE_INDEX[numbers], weights=weights, minlength=3)
    # Shrink toward theory with a theory-shaped prior of 100 draws.
    shape_share = (shape_counts + 100 * SHAPE_THEORY) / (shape_counts.sum() + 100)
    shape_weight = (shape_share / SHAPE_THEORY)[SHAPE_INDEX]

    models = {
        "uniform": np.full(1000, 1 / 1000),
        "shape": shape_weight / 1000,
        "digits": digit_p,
        "combined": digit_p * shape_weight,
    }
    return {name: p / p.sum() for name, p in models.items()}


def walk_forward(g):
    """Return one row per forecast draw with each method's score."""
    g = g.sort_values(["date", "draw_time"])
    months = g["date"].dt.to_period("M")
    test_months = sorted(months.unique())[TRAIN_MONTHS:]
    rows = []
    for month in test_months:
        train = g[months < month]
        test = g[months == month]
        models = fit(train)
        ranks = {name: np.argsort(-p, kind="stable") for name, p in models.items()}
        terminal_ranks = {
            name: np.argsort(-np.bincount(TERMINAL_OF, weights=p, minlength=100), kind="stable")
            for name, p in models.items()
        }
        for winner in test["value"].to_numpy():
            row = {"month": str(month)}
            for name, p in models.items():
                row[f"{name}_llr"] = np.log(p[winner] * 1000)
                for n in TOP_NS:
                    row[f"{name}_top{n}"] = winner in ranks[name][:n]
                row[f"{name}_term{TOP_TERMINALS}"] = (winner % 100) in terminal_ranks[name][:TOP_TERMINALS]
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(scores, lottery, series):
    out = []
    n = len(scores)
    for name in METHODS:
        if name == "uniform":
            continue
        llr = scores[f"{name}_llr"].to_numpy()
        llr_p = stats.ttest_1samp(llr, 0, alternative="greater").pvalue
        row = {
            "lottery": lottery,
            "series": series,
            "method": name,
            "draws": n,
            "first_month": scores["month"].min(),
            "x_chance": float(np.exp(llr.mean())),
            "llr_p": float(llr_p),
        }
        for k in TOP_NS:
            hits = int(scores[f"{name}_top{k}"].sum())
            row[f"top{k}_%"] = 100 * hits / n
            row[f"top{k}_p"] = stats.binomtest(hits, n, k / 1000, alternative="greater").pvalue
        hits = int(scores[f"{name}_term{TOP_TERMINALS}"].sum())
        row["term10_%"] = 100 * hits / n
        row["term10_p"] = stats.binomtest(hits, n, TOP_TERMINALS / 100, alternative="greater").pvalue
        # Stability: per test year, does the method stay above chance?
        years = scores["month"].str[:4]
        row["x_chance_by_year"] = " ".join(
            f"{y}:{np.exp(scores.loc[years == y, f'{name}_llr'].mean()):.3f}"
            for y in sorted(years.unique())
        )
        out.append(row)
    return out


def main():
    df = load()
    rows = []
    for (lottery, series), g in df.groupby(["lottery", "series"]):
        rows.extend(summarize(walk_forward(g), lottery, series))
    report = pd.DataFrame(rows)
    report["llr_p_bh"] = stats.false_discovery_control(report["llr_p"], method="bh")
    report["verdict"] = np.where(
        (report["llr_p_bh"] < 0.05) & (report["x_chance"] > 1), "beats chance", "not shown"
    )
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(REPORT_FILE, index=False)

    show = report[[
        "lottery", "series", "method", "draws", "x_chance", "llr_p_bh",
        "top10_%", "top50_%", "top100_%", "top100_p", "term10_%", "term10_p",
        "x_chance_by_year", "verdict",
    ]].copy()
    for col in ("x_chance",):
        show[col] = show[col].map(lambda v: f"{v:.3f}")
    for col in ("llr_p_bh", "top100_p", "term10_p"):
        show[col] = show[col].map(lambda v: f"{v:.4f}")
    for col in ("top10_%", "top50_%", "top100_%", "term10_%"):
        show[col] = show[col].map(lambda v: f"{v:.2f}")
    pd.set_option("display.width", 250)
    print("chance: top10 1.00% · top50 5.00% · top100 10.00% · term10 10.00% · x_chance 1.000")
    print(show.to_string(index=False))
    print(f"\nsaved: {REPORT_FILE}")


if __name__ == "__main__":
    main()
