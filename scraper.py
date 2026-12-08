"""Download Triple A/B results from lotoven.com into data/triples.csv.

Each weekly history page is a table: one column per date, one row per draw
time. A filled cell holds three <p>: Triple A, Triple B and the zodiac triple
(e.g. "490 Can"). Only A and B are kept.

Usage:
    python3 scraper.py backfill --start 2023-12-04 [--end 2026-12-08] [--lottery caracas]
    python3 scraper.py update [--days 14]   # re-reads the last N days (used by CI)
"""

import argparse
import csv
import re
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import requests
from bs4 import BeautifulSoup

BASE_URL = "https://lotoven.com/loteria/{slug}/historial/{start}/{end}/"
LOTTERIES = {
    "zulia": "triplezulia",
    "tachira": "tripletachira",
    "caracas": "triplecaracas",
}
SERIES = ("A", "B")
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
CARACAS_TZ = ZoneInfo("America/Caracas")
DELAY_SECONDS = 1.5
MAX_ATTEMPTS = 3
RETRY_WAIT_SECONDS = 10

DATA_FILE = Path(__file__).resolve().parent / "data" / "triples.csv"
CSV_FIELDS = ["draw_id", "lottery", "date", "draw_time", "series", "number", "ingested_at"]

TRIPLE_RE = re.compile(r"^\d{3}$")
TIME_RE = re.compile(r"^\d{1,2}:\d{2}$")
DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
NO_RESULTS_TEXT = "No se ha encontrado ningun resultado"


class ParseError(Exception):
    """The page does not have the expected table shape."""


def week_start(value):
    return value - timedelta(days=value.weekday())


def iter_mondays(first, last):
    cursor = week_start(first)
    while cursor <= week_start(last):
        yield cursor
        cursor += timedelta(days=7)


def build_session():
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept-Language": "es-VE,es;q=0.9"})
    return session


def fetch_week(session, slug, monday):
    url = BASE_URL.format(
        slug=slug,
        start=monday.isoformat(),
        end=(monday + timedelta(days=6)).isoformat(),
    )
    last_error = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = session.get(url, timeout=30)
            response.raise_for_status()
            return url, response.text
        except requests.RequestException as error:
            last_error = error
            if attempt < MAX_ATTEMPTS:
                time.sleep(RETRY_WAIT_SECONDS)
    raise last_error


def parse_week(html, lottery, ingested_at):
    """Return (rows, anomalies) for one weekly page."""
    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table", id="historial") or soup.find("table")
    if table is None:
        if NO_RESULTS_TEXT in soup.get_text(" ", strip=True):
            return [], []  # the site has no draws for this week
        raise ParseError("no table")

    trs = table.find_all("tr")
    if not trs:
        raise ParseError("empty table")

    header_dates = []
    for th in trs[0].find_all(["th", "td"])[1:]:
        match = DATE_RE.search(th.get_text(" ", strip=True))
        if not match:
            raise ParseError(f"bad header date: {th.get_text(' ', strip=True)!r}")
        header_dates.append(match.group(0))

    rows, anomalies = [], []
    for tr in trs[1:]:
        cells = tr.find_all("td")
        if not cells:
            continue
        draw_time = cells[0].get_text(" ", strip=True)
        if not TIME_RE.match(draw_time):
            raise ParseError(f"bad draw time: {draw_time!r}")
        draw_time = draw_time.zfill(5)

        for draw_date, cell in zip(header_dates, cells[1:]):
            values = [p.get_text(" ", strip=True) for p in cell.find_all("p")]
            if not any(values):
                continue  # no draw that day/time
            numbers = values[: len(SERIES)]
            if len(numbers) < len(SERIES) or not all(TRIPLE_RE.match(n) for n in numbers):
                anomalies.append(f"{lottery} {draw_date} {draw_time}: {values!r}")
                continue
            draw_id = f"{lottery}_{draw_date}_{draw_time}"
            for series, number in zip(SERIES, numbers):
                rows.append({
                    "draw_id": draw_id,
                    "lottery": lottery,
                    "date": draw_date,
                    "draw_time": draw_time,
                    "series": series,
                    "number": number,
                    "ingested_at": ingested_at,
                })
    return rows, anomalies


def load_existing():
    if not DATA_FILE.exists():
        return {}
    with DATA_FILE.open(newline="", encoding="utf-8") as handle:
        return {(r["draw_id"], r["series"]): r for r in csv.DictReader(handle)}


def save(rows_by_key):
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(
        rows_by_key.values(),
        key=lambda r: (r["lottery"], r["date"], r["draw_time"], r["series"]),
    )
    tmp = DATA_FILE.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(ordered)
    tmp.replace(DATA_FILE)


def backfill(start, end, lotteries):
    session = build_session()
    stored = load_existing()
    ingested_at = datetime.now().isoformat(timespec="seconds")
    mondays = list(iter_mondays(start, end))
    total_new, failures, anomalies = 0, [], []

    for lottery in lotteries:
        slug = LOTTERIES[lottery]
        for index, monday in enumerate(mondays, 1):
            try:
                url, html = fetch_week(session, slug, monday)
                rows, week_anomalies = parse_week(html, lottery, ingested_at)
            except (requests.RequestException, ParseError) as error:
                failures.append(f"{lottery} {monday}: {error}")
                time.sleep(DELAY_SECONDS)
                continue
            anomalies.extend(week_anomalies)
            for row in rows:
                if not (start.isoformat() <= row["date"] <= end.isoformat()):
                    continue
                key = (row["draw_id"], row["series"])
                if key not in stored:
                    total_new += 1
                stored.setdefault(key, row)
            if index % 20 == 0:
                save(stored)
                print(f"{lottery}: {index}/{len(mondays)} weeks", flush=True)
            time.sleep(DELAY_SECONDS)
        save(stored)
        print(f"{lottery}: done ({len(mondays)} weeks)", flush=True)

    print(f"new rows: {total_new} · total rows: {len(stored)}")
    print(f"failed weeks: {len(failures)}")
    for line in failures:
        print(f"  FAIL {line}")
    print(f"anomalous cells: {len(anomalies)}")
    for line in anomalies[:50]:
        print(f"  ANOMALY {line}")
    return 1 if failures else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    bf = sub.add_parser("backfill")
    bf.add_argument("--start", type=date.fromisoformat, required=True)
    bf.add_argument("--end", type=date.fromisoformat, default=date.today())
    bf.add_argument("--lottery", choices=sorted(LOTTERIES), action="append")
    up = sub.add_parser("update")
    up.add_argument("--days", type=int, default=14)
    args = parser.parse_args(argv)

    if args.command == "backfill":
        return backfill(args.start, args.end, args.lottery or list(LOTTERIES))
    if args.command == "update":
        today = datetime.now(CARACAS_TZ).date()
        return backfill(today - timedelta(days=args.days), today, list(LOTTERIES))
    return 2


if __name__ == "__main__":
    sys.exit(main())
