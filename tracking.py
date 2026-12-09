"""Live forecast log: record each forecast BEFORE its draw, score it after.

The backtest replays history, but the model design was chosen after seeing
that history. The only clean test is forecasts written down before the draw.
This module keeps that record in data/forecasts.csv:

  emit     for each lottery's next draw, store the Top N of both series with
           the timestamp. A row is never rewritten once emitted, and a draw
           whose time has already passed is never emitted.
  resolve  fill in the result, hit and rank once the draw is in the history.

Usage:
    python3 tracking.py run       # resolve then emit (used by CI)
    python3 tracking.py summary   # live hit rate per series
"""

import argparse
import csv
import sys
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy import stats

from randomness import load
from validation import REPORT_FILE, fit

TZ = ZoneInfo("America/Caracas")
METHOD = "combined"
TOP_N = 5
SERIES = ("A", "B")
MAX_WAIT_HOURS = 3  # how long to wait for the previous result before emitting anyway
LOTTERIES = ("zulia", "caracas", "tachira")
# Mon-Sat three draws, Sunday only the last one (verified on 2023-12..2026-12).
SCHEDULE = {
    "zulia": ("12:45", "16:45", "19:05"),
    "caracas": ("13:00", "16:30", "19:00"),
    "tachira": ("13:15", "16:45", "22:10"),
}

FORECASTS_FILE = Path(__file__).resolve().parent / "data" / "forecasts.csv"
FIELDS = [
    "forecast_id", "lottery", "series", "date", "draw_time", "status",
    "picks", "trained_until", "emitted_at", "result", "hit", "rank", "resolved_at",
]
SIMULATION_FILE = FORECASTS_FILE.with_name("simulation.csv")
SIMULATION_START = "2026-02-02"
SIMULATION_FIELDS = [
    "forecast_id", "lottery", "series", "date", "draw_time", "status",
    "picks", "result", "hit", "rank",
]


class LateEmissionError(Exception):
    """A forecast was about to be written for a draw that already happened."""


def draw_times(lottery, day):
    times = SCHEDULE[lottery]
    return times[-1:] if day.weekday() == 6 else times


def draw_moment(day, draw_time):
    return datetime.combine(day, time.fromisoformat(draw_time), TZ)


def load_status():
    """(lottery, series) -> validated | watch | chance (from the validation report)."""
    if not REPORT_FILE.exists():
        return {}
    report = pd.read_csv(REPORT_FILE)
    report = report[report["method"] == METHOD]
    status = {}
    for row in report.to_dict("records"):
        by_year = [float(item.split(":")[1]) for item in row["x_chance_by_year"].split()]
        if row["verdict"] == "beats chance" and all(x > 1 for x in by_year):
            status[(row["lottery"], row["series"])] = "validated"
        elif row["verdict"] == "beats chance":
            status[(row["lottery"], row["series"])] = "watch"
        else:
            status[(row["lottery"], row["series"])] = "chance"
    return status


def read_log():
    if not FORECASTS_FILE.exists():
        return {}
    with FORECASTS_FILE.open(newline="", encoding="utf-8") as handle:
        return {row["forecast_id"]: row for row in csv.DictReader(handle)}


def write_log(rows):
    FORECASTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows.values(), key=lambda r: (r["date"], r["draw_time"], r["lottery"], r["series"]))
    tmp = FORECASTS_FILE.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(ordered)
    tmp.replace(FORECASTS_FILE)


def next_draw(lottery, now):
    for offset in range(8):
        day = now.date() + timedelta(days=offset)
        for draw_time in draw_times(lottery, day):
            if draw_moment(day, draw_time) > now:
                return day, draw_time
    return None


def previous_draw(lottery, now):
    for offset in range(8):
        day = now.date() - timedelta(days=offset)
        for draw_time in reversed(draw_times(lottery, day)):
            if draw_moment(day, draw_time) <= now:
                return day, draw_time
    return None


def previous_result_ready(history, lottery, now):
    """True when the lottery's last past draw is in the history, or it is too old to wait for."""
    previous = previous_draw(lottery, now)
    if previous is None:
        return True
    day, draw_time = previous
    if now - draw_moment(day, draw_time) > timedelta(hours=MAX_WAIT_HOURS):
        return True  # e.g. a holiday with no draw: do not block the next forecast
    stored = history[
        (history["lottery"] == lottery)
        & (history["date"].dt.date == day)
        & (history["draw_time"] == draw_time)
    ]
    return not stored.empty


def emit(history, log, now):
    """Emit only each lottery's NEXT draw, so every forecast uses the freshest data.

    Waits until the lottery's previous result is stored (up to MAX_WAIT_HOURS),
    because an emitted forecast is never rewritten.
    """
    status = load_status()
    added = 0
    for lottery in LOTTERIES:
        upcoming = next_draw(lottery, now)
        if upcoming is None or not previous_result_ready(history, lottery, now):
            continue
        day, draw_time = upcoming
        moment = draw_moment(day, draw_time)
        for series in SERIES:
            forecast_id = f"{lottery}_{day.isoformat()}_{draw_time}_{series}"
            if forecast_id in log:
                continue  # emitted rows are immutable
            g = history[(history["lottery"] == lottery) & (history["series"] == series)]
            stamp = g["date"].dt.strftime("%Y-%m-%d") + " " + g["draw_time"]
            g = g[stamp < f"{day.isoformat()} {draw_time}"]
            p = fit(g)[METHOD]
            picks = [f"{n:03d}" for n in np.argsort(-p, kind="stable")[:TOP_N]]
            emitted_at = datetime.now(TZ)
            if emitted_at >= moment:
                raise LateEmissionError(forecast_id)
            last = g.sort_values(["date", "draw_time"]).iloc[-1]
            log[forecast_id] = {
                "forecast_id": forecast_id,
                "lottery": lottery,
                "series": series,
                "date": day.isoformat(),
                "draw_time": draw_time,
                "status": status.get((lottery, series), "unknown"),
                "picks": "|".join(picks),
                "trained_until": f"{last['date']:%Y-%m-%d} {last['draw_time']}",
                "emitted_at": emitted_at.isoformat(timespec="seconds"),
                "result": "", "hit": "", "rank": "", "resolved_at": "",
            }
            added += 1
    return added


def resolve(history, log, now):
    results = {
        f"{r.lottery}_{r.date:%Y-%m-%d}_{r.draw_time}_{r.series}": r.number
        for r in history.itertuples(index=False)
    }
    resolved = 0
    for forecast_id, row in log.items():
        if row["result"] or forecast_id not in results:
            continue
        number = results[forecast_id]
        picks = row["picks"].split("|")
        row["result"] = number
        row["hit"] = "1" if number in picks else "0"
        row["rank"] = str(picks.index(number) + 1) if number in picks else ""
        row["resolved_at"] = now.isoformat(timespec="seconds")
        resolved += 1
    return resolved


def summary(log=None):
    """Live hit rate per series: DataFrame with hits, draws, rate and p-value vs chance."""
    log = read_log() if log is None else log
    df = pd.DataFrame(log.values(), columns=FIELDS)
    df = df[df["result"] != ""]
    rows = []
    for (lottery, series), g in df.groupby(["lottery", "series"]):
        n, k = len(g), int((g["hit"] == "1").sum())
        p = stats.binomtest(k, n, TOP_N / 1000, alternative="greater").pvalue if n else 1.0
        rows.append({"lottery": lottery, "series": series, "status": g["status"].iloc[-1],
                     "hits": k, "draws": n, "rate_%": 100 * k / n if n else 0.0, "p_value": p})
    return pd.DataFrame(rows, columns=["lottery", "series", "status", "hits", "draws", "rate_%", "p_value"])


def simulate(start, history=None):
    """Replay every draw from `start` on: Top N trained only on the draws before it.

    Same model and protocol as emit(), but after the fact, so it is kept in its
    own file and never mixed with the live log: the model design was chosen after
    seeing this history, so a simulated hit rate is an optimistic estimate.
    """
    history = load() if history is None else history
    status = load_status()
    rows = []
    for (lottery, series), g in history.groupby(["lottery", "series"]):
        g = g.sort_values(["date", "draw_time"]).reset_index(drop=True)
        for i in g.index[g["date"] >= pd.Timestamp(start)]:
            draw = g.loc[i]
            p = fit(g.iloc[:i])[METHOD]
            picks = [f"{n:03d}" for n in np.argsort(-p, kind="stable")[:TOP_N]]
            hit = draw["number"] in picks
            rows.append({
                "forecast_id": f"{lottery}_{draw['date']:%Y-%m-%d}_{draw['draw_time']}_{series}",
                "lottery": lottery,
                "series": series,
                "date": f"{draw['date']:%Y-%m-%d}",
                "draw_time": draw["draw_time"],
                "status": status.get((lottery, series), "unknown"),
                "picks": "|".join(picks),
                "result": draw["number"],
                "hit": "1" if hit else "0",
                "rank": str(picks.index(draw["number"]) + 1) if hit else "",
            })
    df = pd.DataFrame(rows, columns=SIMULATION_FIELDS).sort_values(["date", "draw_time", "lottery", "series"])
    SIMULATION_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(SIMULATION_FILE, index=False)
    return df


def run(now=None):
    now = now or datetime.now(TZ)
    history = load()
    log = read_log()
    resolved = resolve(history, log, now)
    emitted = emit(history, log, now)
    write_log(log)
    print(f"resolved: {resolved} · emitted: {emitted} · total logged: {len(log)}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Live forecast log")
    parser.add_argument("command", choices=("run", "summary", "simulate"))
    parser.add_argument("--start", default=SIMULATION_START, help="first simulated day (simulate only)")
    args = parser.parse_args(argv)
    if args.command == "run":
        return run()
    if args.command == "simulate":
        df = simulate(args.start)
        print(f"simulated draws from {args.start}: {len(df)} · saved: {SIMULATION_FILE}")
        print(summary(df.to_dict("index")).to_string(index=False))
        return 0
    print(summary().to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
