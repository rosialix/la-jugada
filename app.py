"""La Jugada - Streamlit entry point.

Forecasts Triple A and B for each draw of Triple Zulia, Caracas and Táchira.
Only series whose method beat chance in the walk-forward validation
(validation.py) get a forecast; the rest are shown as chance, never as a pick.
"""

from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st

import scraper
from randomness import load
from validation import ALL_DIGITS, REPORT_FILE, TERMINAL_OF, fit

APP_TITLE = "La Jugada"
TZ = ZoneInfo("America/Caracas")
METHOD = "combined"
TOP_N = 10
PLAY_LIST_N = 100
REFRESH_DAYS = 14

LOTTERY_LABELS = {
    "zulia": "Triple Zulia",
    "caracas": "Triple Caracas",
    "tachira": "Triple Táchira",
}
# Verified against the full history (2023-12 to 2026-12): Mon-Sat three draws,
# Sunday only the last one.
SCHEDULE = {
    "zulia": ("12:45", "16:45", "19:05"),
    "caracas": ("13:00", "16:30", "19:00"),
    "tachira": ("13:15", "16:45", "22:10"),
}
WEEKDAYS_ES = ("lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo")
POSITION_LABELS = ("Centena", "Decena", "Unidad")

STATUS_TEXT = {
    "validated": ("Validado", "Le ganó al azar fuera de muestra y en todos los años probados."),
    "watch": ("En observación", "Le ganó al azar en el total, pero no en todos los años: úsalo con cautela."),
    "chance": ("Sin ventaja", "En la validación se comportó como azar: no se muestra pronóstico."),
    "unknown": ("Sin validar", "No hay reporte de validación. Corre `python3 validation.py`."),
}


def draw_times(lottery, day):
    times = SCHEDULE[lottery]
    return times[-1:] if day.weekday() == 6 else times


def next_draw(lottery, now):
    for offset in range(8):
        day = (now + timedelta(days=offset)).date()
        for value in draw_times(lottery, day):
            when = datetime.combine(day, time.fromisoformat(value), TZ)
            if when > now:
                return when
    return None


def format_when(when):
    return f"{WEEKDAYS_ES[when.weekday()]} {when:%d/%m} a las {when:%H:%M}"


@st.cache_data(show_spinner=False)
def load_history(mtime):
    return load()


@st.cache_data(show_spinner=False)
def load_status(mtime):
    report = pd.read_csv(REPORT_FILE)
    report = report[report["method"] == METHOD]
    status = {}
    for row in report.to_dict("records"):
        by_year = [float(item.split(":")[1]) for item in row["x_chance_by_year"].split()]
        if row["verdict"] == "beats chance" and all(x > 1 for x in by_year):
            level = "validated"
        elif row["verdict"] == "beats chance":
            level = "watch"
        else:
            level = "chance"
        status[(row["lottery"], row["series"])] = {
            "level": level,
            "x_chance": row["x_chance"],
            "top10": row["top10_%"],
            "top100": row["top100_%"],
            "term10": row["term10_%"],
            "draws": row["draws"],
            "by_year": row["x_chance_by_year"],
        }
    return status


@st.cache_data(show_spinner=False)
def forecast(mtime, lottery, series):
    history = load_history(mtime)
    g = history[(history["lottery"] == lottery) & (history["series"] == series)]
    p = fit(g)[METHOD]

    order = np.argsort(-p, kind="stable")
    top = order[:TOP_N]
    numbers = pd.DataFrame({
        "Triple": [f"{n:03d}" for n in top],
        "Probabilidad": p[top] * 100,
        "Veces el azar": p[top] * 1000,
    })

    terminal_p = np.bincount(TERMINAL_OF, weights=p, minlength=100)
    terminal_top = np.argsort(-terminal_p, kind="stable")[:TOP_N]
    terminals = pd.DataFrame({
        "Terminal": [f"{t:02d}" for t in terminal_top],
        "Probabilidad": terminal_p[terminal_top] * 100,
        "Veces el azar": terminal_p[terminal_top] * 100,
    })

    digit_rows = []
    for i, label in enumerate(POSITION_LABELS):
        marginal = np.bincount(ALL_DIGITS[:, i], weights=p, minlength=10)
        best = int(np.argmax(marginal))
        digit_rows.append({"Posición": label, "Dígito": str(best), "Probabilidad": marginal[best] * 100})

    play_list = " ".join(f"{n:03d}" for n in order[:PLAY_LIST_N])
    return numbers, terminals, pd.DataFrame(digit_rows), play_list, len(g)


def file_mtime(path):
    return path.stat().st_mtime if path.exists() else 0.0


def refresh_results():
    today = datetime.now(TZ).date()
    scraper.backfill(today - timedelta(days=REFRESH_DAYS), today, list(LOTTERY_LABELS))
    st.cache_data.clear()


PERCENT = st.column_config.NumberColumn(format="%.3f %%")
TIMES = st.column_config.NumberColumn(format="%.2f×")


def render_series(mtime, status, lottery, series):
    info = status.get((lottery, series), {"level": "unknown"})
    title, explanation = STATUS_TEXT[info["level"]]
    st.subheader(f"Triple {series}")

    if info["level"] == "validated":
        st.success(f"**{title}.** {explanation}")
    elif info["level"] == "watch":
        st.warning(f"**{title}.** {explanation}")
    else:
        st.info(f"**{title}.** {explanation}")

    if info["level"] in ("chance", "unknown"):
        if info["level"] == "chance":
            st.caption(
                f"Validación: {info['x_chance']:.3f} veces el azar en {info['draws']:,} sorteos. "
                "Cualquier triple tiene 0,1 % y cualquier terminal 1 %."
            )
        return

    numbers, terminals, digits, play_list, trained_on = forecast(mtime, lottery, series)

    st.markdown(
        "| Aciertos medidos | Modelo | Azar |\n"
        "|---|---|---|\n"
        f"| Top 100 triples | **{info['top100']:.1f} %** | 10 % |\n"
        f"| Top 10 triples | **{info['top10']:.2f} %** | 1 % |\n"
        f"| Top 10 terminales | **{info['term10']:.1f} %** | 10 % |"
    )
    st.caption(
        f"Aciertos medidos fuera de muestra en {info['draws']:,} sorteos "
        f"(veces el azar por año: {info['by_year']}). Modelo entrenado con {trained_on:,} sorteos."
    )

    st.markdown("**Top 10 triples**")
    st.dataframe(numbers, hide_index=True, width="stretch",
                 column_config={"Probabilidad": PERCENT, "Veces el azar": TIMES})
    st.markdown("**Top 10 terminales**")
    st.dataframe(terminals, hide_index=True, width="stretch",
                 column_config={"Probabilidad": PERCENT, "Veces el azar": TIMES})
    st.markdown("**Dígito más probable por posición** (azar: 10 %)")
    st.dataframe(digits, hide_index=True, width="stretch",
                 column_config={"Probabilidad": st.column_config.NumberColumn(format="%.2f %%")})
    st.caption(
        "Probabilidad y veces el azar de las tablas son la estimación del modelo para cada número. "
        "Lo medido de verdad son los aciertos de arriba."
    )
    with st.expander(f"Lista de los {PLAY_LIST_N} triples más probables"):
        st.code(play_list, language=None, wrap_lines=True)


def render_forecast_tab(mtime, history, status, now):
    lottery = st.radio(
        "Lotería", list(LOTTERY_LABELS), format_func=LOTTERY_LABELS.get,
        horizontal=True, key="forecast_lottery",
    )
    when = next_draw(lottery, now)
    last = history[history["lottery"] == lottery].sort_values(["date", "draw_time"]).iloc[-1]
    st.markdown(f"### Próximo sorteo: {format_when(when)}")
    st.caption(
        f"Último resultado guardado: {last['date']:%d/%m/%Y} {last['draw_time']}. "
        "El modelo no usa la hora (la hora no mostró efecto): el pronóstico es el mismo para "
        "todos los sorteos hasta que entre un resultado nuevo. Feriados no contemplados."
    )
    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        render_series(mtime, status, lottery, "A")
    with col_b:
        render_series(mtime, status, lottery, "B")


def render_schedule_tab(now):
    rows = []
    for lottery, label in LOTTERY_LABELS.items():
        when = next_draw(lottery, now)
        rows.append({
            "Lotería": label,
            "Lunes a sábado": " · ".join(SCHEDULE[lottery]),
            "Domingo": SCHEDULE[lottery][-1],
            "Próximo sorteo": format_when(when),
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Horarios confirmados con el historial completo (dic 2023 – dic 2026). En cada sorteo salen A y B.")


def render_validation_tab(status):
    if not status:
        st.info("No hay reporte de validación. Corre `python3 validation.py`.")
        return
    rows = []
    for (lottery, series), info in sorted(status.items()):
        rows.append({
            "Lotería": LOTTERY_LABELS[lottery],
            "Serie": series,
            "Estado": STATUS_TEXT[info["level"]][0],
            "Veces el azar": info["x_chance"],
            "Top 10 %": info["top10"],
            "Top 100 %": info["top100"],
            "Top 10 terminales %": info["term10"],
            "Por año": info["by_year"],
            "Sorteos probados": info["draws"],
        })
    st.dataframe(
        pd.DataFrame(rows), hide_index=True, width="stretch",
        column_config={"Veces el azar": st.column_config.NumberColumn(format="%.3f")},
    )
    st.caption(
        "Walk-forward: cada mes el modelo se entrena solo con los sorteos anteriores. "
        "Azar: Top 10 = 1 %, Top 100 = 10 %, Top 10 terminales = 10 %. "
        "Ganarle al azar no implica ganancia: depende del pago de cada lotería."
    )


def render_results_tab(history):
    lottery = st.radio(
        "Lotería", list(LOTTERY_LABELS), format_func=LOTTERY_LABELS.get,
        horizontal=True, key="results_lottery",
    )
    g = history[history["lottery"] == lottery]
    wide = (
        g.pivot_table(index=["date", "draw_time"], columns="series", values="number", aggfunc="first")
        .sort_index(ascending=False)
        .head(30)
        .reset_index()
    )
    wide["date"] = wide["date"].dt.strftime("%d/%m/%Y")
    wide.columns = ["Fecha", "Hora", "Triple A", "Triple B"]
    st.dataframe(wide, hide_index=True, width="stretch")


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    st.title(APP_TITLE)

    with st.sidebar:
        st.markdown("**Datos**")
        if st.button("Actualizar resultados", help=f"Descarga los últimos {REFRESH_DAYS} días de lotoven.com"):
            with st.spinner("Descargando resultados…"):
                refresh_results()
            st.rerun()

    if not scraper.DATA_FILE.exists():
        st.error("No hay historial. Corre `python3 scraper.py backfill --start 2023-12-04`.")
        return

    mtime = file_mtime(scraper.DATA_FILE)
    history = load_history(mtime)
    status = load_status(file_mtime(REPORT_FILE)) if REPORT_FILE.exists() else {}
    now = datetime.now(TZ)

    with st.sidebar:
        st.caption(f"{history['draw_id'].nunique():,} sorteos · {history['date'].min():%d/%m/%Y} – {history['date'].max():%d/%m/%Y}")

    tabs = st.tabs(["Pronóstico", "Horarios", "Validación", "Últimos resultados"])
    with tabs[0]:
        render_forecast_tab(mtime, history, status, now)
    with tabs[1]:
        render_schedule_tab(now)
    with tabs[2]:
        render_validation_tab(status)
    with tabs[3]:
        render_results_tab(history)


if __name__ == "__main__":
    main()
