"""La Jugada - Streamlit entry point.

One table: rows are the three daily draw blocks (midday, afternoon, night),
columns are Triple A and B of Zulia, Caracas and Táchira. Each cell shows the
top triples of the combined model, the result once drawn and a green dot on a hit.

When a forecast was logged before its draw (tracking.py), the logged picks are
shown; otherwise they are recomputed from the draws before that draw.

Only series whose model beat chance in the walk-forward validation
(validation.py) get triples; the rest are shown as chance, never as a pick.
"""

import io
from contextlib import redirect_stdout
from datetime import datetime, time, timedelta
from html import escape
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st

import scraper
import tracking
from randomness import load
from validation import REPORT_FILE, fit

APP_TITLE = "La Jugada"
TZ = ZoneInfo("America/Caracas")
METHOD = "combined"
TOP_N = 5
SERIES = ("A", "B")

LOTTERY_LABELS = {
    "zulia": "Zulia",
    "caracas": "Caracas",
    "tachira": "Táchira",
}
# Verified against the full history (2023-12 to 2026-12): Mon-Sat three draws,
# Sunday only the night one. Index = block (0 midday, 1 afternoon, 2 night).
SCHEDULE = {
    "zulia": ("12:45", "16:45", "19:05"),
    "caracas": ("13:00", "16:30", "19:00"),
    "tachira": ("13:15", "16:45", "22:10"),
}
BLOCK_LABELS = ("Mediodía", "Tarde", "Noche")
WEEKDAYS_ES = ("lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo")

NO_EDGE_TEXT = "Sin ventaja"
WATCH_MARK = "⚠"
HIT_MARK = "🟢"
LOGGED_MARK = "📌"
REFRESH_DAYS = 14
MIN_TRAIN_DAYS = 30  # earliest selectable date: needs some history to train on

TABLE_CSS = """
.lj-wrap { overflow-x: auto; }
.lj-table { width: 100%; border-collapse: collapse; font-size: 0.95rem; }
.lj-table th, .lj-table td {
  border: 1px solid rgba(128, 128, 128, 0.35);
  padding: 0.5rem 0.6rem;
  text-align: left;
  vertical-align: top;
}
.lj-table thead th { font-weight: 600; white-space: nowrap; }
.lj-table tbody th { font-weight: 600; white-space: nowrap; }
.lj-table td { font-variant-numeric: tabular-nums; }
.lj-muted { opacity: 0.45; }
.lj-tag { font-size: 0.75rem; opacity: 0.6; font-style: italic; margin-top: 0.2rem; }
.lj-result { font-size: 0.8rem; opacity: 0.7; margin-top: 0.2rem; }
"""


def has_draw(lottery, block, day):
    return day.weekday() != 6 or block == len(BLOCK_LABELS) - 1


def draw_moment(lottery, block, day):
    return datetime.combine(day, time.fromisoformat(SCHEDULE[lottery][block]), TZ)


def table_day(now):
    """Today while any draw is still pending, otherwise tomorrow."""
    today = now.date()
    pending = any(
        has_draw(lottery, block, today) and draw_moment(lottery, block, today) > now
        for lottery in SCHEDULE
        for block in range(len(BLOCK_LABELS))
    )
    return today if pending else today + timedelta(days=1)


@st.cache_data(show_spinner=False)
def load_history(mtime):
    return load()


@st.cache_data(show_spinner=False)
def load_status(mtime):
    """Map (lottery, series) -> 'validated' | 'watch' | 'chance'."""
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


@st.cache_data(show_spinner=False)
def top_triples(mtime, lottery, series, cutoff):
    """Top triples using only draws strictly before `cutoff` ('YYYY-MM-DD HH:MM')."""
    history = load_history(mtime)
    g = history[(history["lottery"] == lottery) & (history["series"] == series)]
    stamp = g["date"].dt.strftime("%Y-%m-%d") + " " + g["draw_time"]
    p = fit(g[stamp < cutoff])[METHOD]
    return [f"{n:03d}" for n in np.argsort(-p, kind="stable")[:TOP_N]]


def actual_result(history, lottery, series, day, draw_time):
    hit = history[
        (history["lottery"] == lottery)
        & (history["series"] == series)
        & (history["date"].dt.date == day)
        & (history["draw_time"] == draw_time)
    ]
    return None if hit.empty else hit["number"].iloc[0]


def render_cell(mtime, history, status, logged, lottery, series, block, day, now):
    if not has_draw(lottery, block, day):
        return '<span class="lj-muted">—</span>'

    draw_time = SCHEDULE[lottery][block]
    result = actual_result(history, lottery, series, day, draw_time)
    level = status.get((lottery, series), "chance")

    logged_row = logged.get(f"{lottery}_{day:%Y-%m-%d}_{draw_time}_{series}")
    if logged_row:
        picks = logged_row["picks"].split("|")
    else:
        picks = top_triples(mtime, lottery, series, f"{day:%Y-%m-%d} {draw_time}")
    parts = [f"{HIT_MARK}{p}" if p == result else p for p in picks]
    picks_html = " - ".join(parts)
    if level == "watch":
        picks_html = f"{WATCH_MARK} {picks_html}"
    if logged_row:
        picks_html = f"{LOGGED_MARK} {picks_html}"
    if level == "chance":
        # No proven edge: still shown, but greyed out and labelled so it is never read as a pick.
        picks_html = (
            f'<span class="lj-muted">{picks_html}</span>'
            f'<div class="lj-tag">{NO_EDGE_TEXT}</div>'
        )

    if result is not None:
        status_html = f'<div class="lj-result">Salió {escape(result)}</div>'
    elif day < now.date():
        status_html = '<div class="lj-result">Sin resultado</div>'
    elif draw_moment(lottery, block, day) <= now:
        status_html = '<div class="lj-result">Sin resultado aún</div>'
    else:
        status_html = ""
    return f"{picks_html}{status_html}"


def build_table_html(mtime, history, status, logged, day, now):
    header = "".join(
        f"<th>{escape(label)} {series}</th>"
        for label in LOTTERY_LABELS.values()
        for series in SERIES
    )
    body = []
    for block, block_label in enumerate(BLOCK_LABELS):
        cells = "".join(
            f"<td>{render_cell(mtime, history, status, logged, lottery, series, block, day, now)}</td>"
            for lottery in LOTTERY_LABELS
            for series in SERIES
        )
        body.append(f'<tr><th scope="row">{escape(block_label)}</th>{cells}</tr>')
    return (
        f"<style>{TABLE_CSS}</style>"
        '<div class="lj-wrap"><table class="lj-table">'
        f'<thead><tr><th scope="col">Sorteo</th>{header}</tr></thead>'
        f"<tbody>{''.join(body)}</tbody></table></div>"
    )


def run_ingestion():
    today = datetime.now(TZ).date()
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        code = scraper.backfill(today - timedelta(days=REFRESH_DAYS), today, list(LOTTERY_LABELS))
        tracking.run()
    st.cache_data.clear()
    return code, buffer.getvalue()


@st.cache_data(show_spinner=False)
def load_logged(mtime):
    return tracking.read_log()


def hit_row(r, with_status=False):
    """One row of a hit-rate table, worded so it reads without explanation."""
    expected = r["draws"] * TOP_N / 1000
    row = {"Serie": f"{LOTTERY_LABELS[r['lottery']]} {r['series']}"}
    if with_status:
        row["Estado"] = {"validated": "Validada", "watch": "En observación"}.get(r["status"], NO_EDGE_TEXT)
    row["Sorteos jugados"] = str(r["draws"])
    row["Aciertos"] = str(r["hits"])
    row["Esperados por azar"] = f"{expected:.1f}"
    row["Frecuencia"] = f"1 cada {r['draws'] / r['hits']:.0f} sorteos" if r["hits"] else "ninguno aún"
    row["Contra el azar"] = f"{r['hits'] / expected:.1f} veces"
    return row


def render_live_record(logged):
    st.markdown("**Aciertos en vivo** (pronósticos registrados antes de cada sorteo)")
    table = tracking.summary(logged)
    table = table[table["status"] != "chance"]
    if table.empty:
        st.caption(
            "Todavía no hay sorteos resueltos con pronóstico registrado. "
            "El registro empezó el 08/12/2026 y se llena solo después de cada sorteo."
        )
        return
    rows = [hit_row(r) for r in table.to_dict("records")]
    st.table(pd.DataFrame(rows).set_index("Serie"))


@st.cache_data(show_spinner=False)
def load_simulation(mtime):
    return pd.read_csv(tracking.SIMULATION_FILE, dtype=str, keep_default_na=False)


def render_simulation():
    if not tracking.SIMULATION_FILE.exists():
        return
    sim = load_simulation(tracking.SIMULATION_FILE.stat().st_mtime)
    if sim.empty:
        return
    first = datetime.strptime(sim["date"].min(), "%Y-%m-%d")
    st.markdown(f"**Simulación desde el {first:%d/%m/%Y}** (pronósticos recalculados después, no en vivo)")
    table = tracking.summary(sim.to_dict("index"))
    rows = [hit_row(r, with_status=True) for r in table.to_dict("records")]
    st.table(pd.DataFrame(rows).set_index("Serie"))
    st.caption(
        f"Acierto = el triple que salió estaba entre los {TOP_N} pronosticados para ese sorteo. "
        f"Eligiendo {TOP_N} triples al azar se acierta 1 de cada {1000 // TOP_N} sorteos. "
        "«Contra el azar»: 1.0 es igual que el azar, 2.0 el doble, menos de 1.0 es peor.  \n"
        "Cada sorteo se pronosticó solo con los resultados anteriores, pero el modelo se diseñó "
        "viendo este mismo historial: tómalo como una estimación optimista. "
        "Se regenera con `python3 tracking.py simulate`."
    )


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    st.title(APP_TITLE)

    if not scraper.DATA_FILE.exists():
        st.error("No hay historial. Corre `python3 scraper.py backfill --start 2023-12-04`.")
        return

    mtime = scraper.DATA_FILE.stat().st_mtime
    history = load_history(mtime)
    status = load_status(REPORT_FILE.stat().st_mtime if REPORT_FILE.exists() else 0.0)
    now = datetime.now(TZ)
    day = table_day(now)

    last = history.sort_values(["date", "draw_time"]).iloc[-1]
    first_day = history["date"].min().date() + timedelta(days=MIN_TRAIN_DAYS)
    picker, _, action = st.columns([2, 3, 1], vertical_alignment="bottom")
    day = picker.date_input(
        "Fecha", value=day, min_value=first_day, max_value=day, format="DD/MM/YYYY",
        help="Para fechas pasadas se muestra el pronóstico que había antes de cada sorteo.",
    )
    st.subheader(f"Pronóstico del {WEEKDAYS_ES[day.weekday()]} {day:%d/%m/%Y}")
    if action.button("Actualizar resultados", help=f"Vuelve a descargar los últimos {REFRESH_DAYS} días de lotoven.com"):
        with st.spinner("Descargando resultados…"):
            code, log = run_ingestion()
        if code == 0:
            st.session_state["ingestion_ok"] = True
            st.rerun()
        st.error("La descarga falló en alguna semana. Detalle:")
        st.code(log, language=None)
    if st.session_state.pop("ingestion_ok", False):
        st.success("Resultados actualizados.")

    logged_mtime = tracking.FORECASTS_FILE.stat().st_mtime if tracking.FORECASTS_FILE.exists() else 0.0
    logged = load_logged(logged_mtime)
    st.markdown(build_table_html(mtime, history, status, logged, day, now), unsafe_allow_html=True)

    schedule = " · ".join(
        f"{label} {', '.join(SCHEDULE[lottery])}" for lottery, label in LOTTERY_LABELS.items()
    )
    st.caption(
        f"Cada celda: los {TOP_N} triples más probables, calculados con los resultados anteriores a ese sorteo. "
        f"{HIT_MARK} = coincidió con el resultado. "
        f"{LOGGED_MARK} = pronóstico registrado antes del sorteo (sin él, se recalcula con los datos previos). "
        f"Números en gris con «{NO_EDGE_TEXT}» = el modelo no le ganó al azar en esa serie: "
        "valen lo mismo que cualquier otro número. "
        f"{WATCH_MARK} = en observación (le ganó al azar, pero no todos los años). "
        "— = no hay sorteo (domingo solo de noche).  \n"
        f"Horarios: {schedule}.  \n"
        f"Último resultado guardado: {last['date']:%d/%m/%Y} {last['draw_time']}."
    )

    render_live_record(logged)
    render_simulation()


if __name__ == "__main__":
    main()
