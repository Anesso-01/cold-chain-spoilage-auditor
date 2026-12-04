import html
import os
import random
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

# Full URL of the audits endpoint. Override with: export API_URL=http://host:port/path
API_URL = os.getenv("API_URL", "http://localhost:8000/api/audits")
FETCH_LIMIT = 100
REFRESH_SECONDS = 5

st.set_page_config(
    page_title="Cold-Chain Spoilage Auditor",
    page_icon="🍎",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Schibsted+Grotesk:wght@400;500;600;700;800&display=swap');

:root {
  color-scheme: light;
  --frost: #E9EFF1;
  --paper: #FAFCFC;
  --ink: #12262D;
  --steel: #566B72;
  --rule: #C9D5D9;
  --leaf: #5E9B3A;
  --amber: #C9A227;
  --bruise: #B8322F;
  --plum: #4E1A38;
}

html, body, .stApp, .stApp button, .stApp input, .stApp label,
[data-testid="stMarkdownContainer"], [data-testid="stWidgetLabel"] {
  font-family: 'Schibsted Grotesk', system-ui, -apple-system, 'Segoe UI', sans-serif;
}
.stApp { background: var(--frost); color: var(--ink); }
[data-testid="stHeader"], [data-testid="stToolbar"], #MainMenu, footer { display: none; }
.block-container { max-width: 1240px; padding: 2.25rem 1.5rem 4rem; }

/* Brand */
.ca-title { font-size: 1.65rem; font-weight: 750; letter-spacing: -0.02em; line-height: 1.1; margin: 0; }
.ca-sub { color: var(--steel); margin: 0.35rem 0 1.4rem; font-size: 0.98rem; }
.st-key-auto { margin-top: 0.4rem; }

/* Status line */
.ca-status { display: inline-flex; align-items: center; gap: 0.5rem; font-weight: 600; font-size: 0.92rem;
  padding: 0.42rem 0.85rem; border: 1px solid var(--rule); border-radius: 999px; background: var(--paper); }
.ca-dot { width: 0.6rem; height: 0.6rem; border-radius: 50%; display: inline-block; flex: none; }

/* Buttons and inputs */
.stButton > button {
  border-radius: 999px; border: 1px solid var(--ink); background: transparent; color: var(--ink);
  font-weight: 600; padding: 0.35rem 1.1rem; min-height: 2.5rem;
}
.stButton > button:hover { background: var(--ink); color: var(--paper); border-color: var(--ink); }
.stButton > button:focus-visible, .stToggle label:focus-within {
  outline: 3px solid #2F7F95; outline-offset: 2px;
}
[data-testid="stWidgetLabel"] p { color: var(--steel); font-size: 0.85rem; font-weight: 500; }

/* Hero */
.st-key-hero { background: var(--paper); border: 1px solid var(--rule); border-radius: 18px; padding: 1.6rem; margin-top: 0.6rem; }
.st-key-hero [data-testid="stImage"] img { border-radius: 10px; }
.ca-meta { color: var(--steel); font-size: 0.95rem; margin: 0.75rem 0 0; }
.ca-chip { display: inline-flex; align-items: center; gap: 0.5rem; font-weight: 650; font-size: 0.92rem;
  padding: 0.3rem 0.75rem; border-radius: 999px; background: #fff; border: 1px solid var(--rule); }
.ca-action { font-size: clamp(1.7rem, 2.6vw, 2.5rem); font-weight: 750; letter-spacing: -0.025em; line-height: 1.1;
  margin: 1rem 0 0.9rem; max-width: 26ch; }
.ca-cause { font-size: 1.02rem; line-height: 1.55; max-width: 60ch; color: #24393F; margin: 0 0 1.4rem; }
.ca-noimg { aspect-ratio: 4 / 3; border: 1.5px dashed var(--rule); border-radius: 10px; display: flex; flex-direction: column;
  align-items: center; justify-content: center; text-align: center; gap: 0.35rem; padding: 1.25rem; color: var(--steel); background: #F1F6F7; }
.ca-noimg strong { color: var(--ink); font-size: 1.02rem; }

/* Shelf-life strip */
.ca-shelf-head { display: flex; align-items: baseline; gap: 0.5rem; margin-bottom: 0.7rem; }
.ca-big { font-size: 2.6rem; font-weight: 800; letter-spacing: -0.03em; line-height: 1; font-variant-numeric: tabular-nums; }
.ca-bar { position: relative; height: 0.9rem; border-radius: 999px;
  background: linear-gradient(90deg, #4E1A38 0%, #B8322F 22%, #D9702A 42%, #C9A227 62%, #5E9B3A 100%); }
.ca-marker { position: absolute; top: -0.4rem; width: 4px; height: 1.7rem; margin-left: -2px; background: var(--ink);
  border-radius: 2px; box-shadow: 0 0 0 2px var(--paper); }
.ca-scale { display: flex; justify-content: space-between; color: var(--steel); font-size: 0.82rem; margin-top: 0.45rem; }

/* Facts */
.ca-facts { display: grid; grid-template-columns: repeat(auto-fit, minmax(118px, 1fr)); gap: 1.1rem 1.5rem; margin-top: 1.7rem;
  padding-top: 1.3rem; border-top: 1px solid var(--rule); }
.ca-fact-l { color: var(--steel); font-size: 0.85rem; margin-bottom: 0.25rem; }
.ca-fact-v { font-size: 1.3rem; font-weight: 700; letter-spacing: -0.01em; font-variant-numeric: tabular-nums; display: flex; align-items: center; gap: 0.45rem; }
.ca-split { display: flex; height: 0.5rem; border-radius: 999px; overflow: hidden; margin-top: 0.5rem; background: var(--rule); }
.ca-split i { display: block; height: 100%; }

/* KPI strip */
.ca-kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
  border-top: 1px solid var(--rule); border-bottom: 1px solid var(--rule); margin: 2rem 0 2.25rem; }
.ca-kpi { padding: 1.1rem 1.4rem; }
.ca-kpi + .ca-kpi { border-left: 1px solid var(--rule); }
.ca-kpi-v { font-size: 2.3rem; font-weight: 750; letter-spacing: -0.03em; line-height: 1.05; font-variant-numeric: tabular-nums; }
.ca-kpi-v small { font-size: 1rem; font-weight: 600; color: var(--steel); letter-spacing: 0; margin-left: 0.2rem; }
.ca-kpi-l { color: var(--steel); font-size: 0.92rem; margin-top: 0.3rem; }

/* Sections */
.ca-h2 { font-size: 1.2rem; font-weight: 700; letter-spacing: -0.01em; margin: 0 0 0.25rem; }
.ca-note { color: var(--steel); font-size: 0.93rem; margin: 0 0 1rem; max-width: 70ch; }

/* Severity tape */
.ca-tape { position: relative; padding-left: 4.2rem; }
.ca-tape svg { display: block; width: 100%; height: 150px; border-bottom: 2px solid var(--ink); }
.ca-tape-flag { position: absolute; left: 0; font-size: 0.8rem; color: var(--bruise); font-weight: 600; transform: translateY(-50%); }
.ca-tape-pin { position: absolute; bottom: -0.95rem; width: 0; height: 0; margin-left: -6px;
  border-left: 6px solid transparent; border-right: 6px solid transparent; border-bottom: 8px solid var(--ink); }
.ca-tape-axis { display: flex; justify-content: space-between; color: var(--steel); font-size: 0.82rem; margin: 1.3rem 0 0 4.2rem; }

/* Empty and error states */
.ca-panel { background: var(--paper); border: 1px solid var(--rule); border-radius: 18px; padding: 1.6rem 1.8rem; margin: 1rem 0; max-width: 780px; }
.ca-panel h3 { margin: 0 0 0.5rem; font-size: 1.35rem; letter-spacing: -0.015em; }
.ca-panel p { margin: 0.3rem 0; line-height: 1.55; }
.ca-panel code { background: #E3ECEE; padding: 0.1rem 0.4rem; border-radius: 5px; font-size: 0.9em; }

@media (max-width: 700px) {
  .block-container { padding: 1.25rem 1rem 3rem; }
  .st-key-hero { padding: 1rem; }
  .ca-kpi + .ca-kpi { border-left: 0; }
  .ca-kpi:nth-child(n+2) { border-top: 1px solid var(--rule); }
  .ca-tape { padding-left: 0; }
  .ca-tape-flag { display: none; }
  .ca-tape-axis { margin-left: 0; }
}
</style>
"""


# ---------- helpers ----------

RAMP = [
    (0, (94, 155, 58)),
    (3.5, (201, 162, 39)),
    (6, (217, 112, 42)),
    (8, (184, 50, 47)),
    (10, (78, 26, 56)),
]


def ramp(score) -> str:
    """Severity 0-10 -> ripeness colour (leaf green ... bruise plum)."""
    s = max(0.0, min(10.0, float(score)))
    for (a, ca), (b, cb) in zip(RAMP, RAMP[1:]):
        if s <= b:
            t = (s - a) / (b - a)
            r, g, bl = (round(x + (y - x) * t) for x, y in zip(ca, cb))
            return f"#{r:02x}{g:02x}{bl:02x}"
    return "#4e1a38"


def severity_label(score) -> str:
    score = float(score)
    return "Critical" if score >= 8 else "Elevated" if score >= 5 else "Low"


def risk_color(level: str) -> str:
    return {"high": "#B8322F", "medium": "#C9A227", "low": "#5E9B3A"}.get(str(level).lower(), "#566B72")


def esc(value) -> str:
    return html.escape(str(value if value is not None else ""))


def num(row, key, default=0.0) -> float:
    try:
        v = float(row.get(key, default))
        return default if pd.isna(v) else v
    except (TypeError, ValueError):
        return default


def fmt_time(ts, with_year=False) -> str:
    if pd.isna(ts):
        return "unknown time"
    return ts.strftime("%d %b %Y, %H:%M" if with_year else "%d %b %H:%M")


def wide(fn, *args, **kwargs):
    """Call a Streamlit element with full-width sizing across Streamlit versions."""
    try:
        return fn(*args, width="stretch", **kwargs)
    except Exception:
        return fn(*args, use_container_width=True, **kwargs)


# ---------- data ----------

@st.cache_data(ttl=3, show_spinner=False)
def fetch_audits(url: str, limit: int):
    try:
        resp = requests.get(url, params={"limit": limit}, timeout=5)
        resp.raise_for_status()
        return resp.json(), None
    except requests.exceptions.ConnectionError:
        return None, "connection refused or host unreachable"
    except requests.exceptions.Timeout:
        return None, "the request timed out after 5 seconds"
    except (requests.exceptions.RequestException, ValueError) as err:
        return None, str(err)[:160]


def sample_audits(n: int = 40) -> list[dict]:
    """Deterministic demo data so the layout can be reviewed without the backend."""
    rng = random.Random(11)
    zones = ["A1 Loading dock", "B2 Truck 14", "B3 Truck 09", "C1 Ripening room"]
    now = datetime.now().replace(second=0, microsecond=0)
    rows = []
    for i in range(n):
        fresh = rng.randint(10, 30)
        rotten = rng.randint(1, 9) if i else 8
        ratio = rotten / (fresh + rotten)
        temp = round(rng.uniform(3.5, 11.5) if i else 10.6, 1)
        eth = round(rng.uniform(3, 26) if i else 21.4, 1)
        sev = max(1, min(10, round(2 + ratio * 18 + (temp - 4) * 0.35)))
        days = max(0.5, round(7 - sev * 0.7 + rng.uniform(-0.4, 0.4), 1))
        action = (
            "Reroute immediately to a local discount or processing channel" if sev >= 8
            else "Move to the front of the sales line and re-inspect in 6 hours" if sev >= 5
            else "Keep in cold storage and re-check at the next dock scan"
        )
        rows.append({
            "id": n - i,
            "timestamp": (now - timedelta(minutes=17 * i + rng.randint(0, 9))).isoformat(),
            "zone_id": zones[i % len(zones)] if i else zones[1],
            "image_path": "",
            "fresh_count": fresh,
            "rotten_count": rotten,
            "defect_ratio": round(ratio, 3),
            "temp_c": temp,
            "ethylene_ppm": eth,
            "severity_score": sev,
            "days_remaining": days,
            "contagion_risk": "High" if eth > 15 else "Medium" if eth > 8 else "Low",
            "recommended_action": action,
            "root_cause_analysis": (
                f"The camera flagged {rotten} spoiled items ({ratio:.0%} of the batch) while the cargo "
                f"sat at {temp} °C with {eth} ppm ethylene. Warm air and ethylene speed up ripening "
                f"and spread decay to nearby produce."
            ),
        })
    return rows


# ---------- pieces ----------

def render_header():
    left, right = st.columns([5, 2], vertical_alignment="center")
    with left:
        st.markdown(
            '<h1 class="ca-title">Cold-chain spoilage auditor</h1>'
            '<p class="ca-sub">Edge camera, truck sensors and AI triage for perishable loads.</p>',
            unsafe_allow_html=True,
        )
    with right:
        c1, c2 = st.columns([3, 2], vertical_alignment="center")
        with c1:
            st.toggle("Auto-refresh", value=True, key="auto", help=f"Reload every {REFRESH_SECONDS} seconds")
        with c2:
            if st.button("Refresh now", key="refresh"):
                fetch_audits.clear()
                st.rerun()


def status_pill(color: str, text: str) -> str:
    return f'<span class="ca-status"><span class="ca-dot" style="background:{color}"></span>{esc(text)}</span>'


def render_offline(err: str):
    st.markdown(
        '<div class="ca-panel"><h3>The backend isn\'t answering</h3>'
        f"<p>Requests to <code>{esc(API_URL)}</code> failed: {esc(err)}</p>"
        "<p>Start the API with <code>uvicorn backend.main:app --reload</code>, or point "
        "<code>API_URL</code> at the right address, then retry.</p></div>",
        unsafe_allow_html=True,
    )
    b1, b2, _ = st.columns([1, 2, 5])
    with b1:
        if st.button("Retry", key="retry"):
            fetch_audits.clear()
            st.rerun()
    with b2:
        if st.button("Preview with sample data", key="sample_on"):
            st.session_state["sample"] = True
            st.rerun()


def render_empty():
    st.markdown(
        '<div class="ca-panel"><h3>No spoilage alerts yet</h3>'
        "<p>The system is online. The first audit appears as soon as the camera sees spoiled produce.</p>"
        "<p>Hold a piece of produce up to the camera, or start the edge monitor with "
        "<code>python edge_vision/detector.py</code>.</p></div>",
        unsafe_allow_html=True,
    )


def render_hero(row, is_latest: bool):
    sev = num(row, "severity_score")
    color = ramp(sev)
    days = num(row, "days_remaining")
    fresh, rotten = int(num(row, "fresh_count")), int(num(row, "rotten_count"))
    total = max(fresh + rotten, 1)
    temp, eth = num(row, "temp_c"), num(row, "ethylene_ppm")
    risk = str(row.get("contagion_risk", "Unknown"))

    with st.container(key="hero"):
        left, right = st.columns([1, 1.3], gap="large")

        with left:
            img = Path(str(row.get("image_path") or ""))
            if img.is_file():
                wide(st.image, str(img))
            else:
                st.markdown(
                    '<div class="ca-noimg"><strong>Snapshot not available</strong>'
                    "<span>This dashboard can't read the saved image from disk. "
                    "Run it on the same machine as the backend, or share the snapshots folder.</span></div>",
                    unsafe_allow_html=True,
                )
            st.markdown(
                f'<p class="ca-meta">Captured {esc(fmt_time(row.get("ts"), True))} in zone {esc(row.get("zone_id"))}</p>',
                unsafe_allow_html=True,
            )

        with right:
            which = "Latest incident" if is_latest else "Selected incident"
            st.markdown(
                f'<span class="ca-chip"><span class="ca-dot" style="background:{color}"></span>'
                f"{severity_label(sev)}, severity {sev:.0f} of 10</span>"
                f'<span class="ca-meta" style="margin-left:0.75rem">{which} #{esc(row.get("id"))}</span>'
                f'<h2 class="ca-action">{esc(row.get("recommended_action"))}</h2>'
                f'<p class="ca-cause">{esc(row.get("root_cause_analysis"))}</p>',
                unsafe_allow_html=True,
            )

            pos = max(0.0, min(days / 7, 1.0)) * 100
            st.markdown(
                '<div class="ca-shelf">'
                f'<div class="ca-shelf-head"><span class="ca-big">{days:.1f}</span>'
                "<span>days of shelf life left</span></div>"
                f'<div class="ca-bar"><i class="ca-marker" style="left:{pos:.1f}%"></i></div>'
                '<div class="ca-scale"><span>Spoiled today</span><span>7 days or more</span></div></div>'
                '<div class="ca-facts">'
                f'<div><div class="ca-fact-l">Fresh and rotten</div>'
                f'<div class="ca-fact-v">{fresh} and {rotten}</div>'
                f'<div class="ca-split"><i style="width:{fresh / total * 100:.1f}%;background:var(--leaf)"></i>'
                f'<i style="width:{rotten / total * 100:.1f}%;background:var(--bruise)"></i></div></div>'
                f'<div><div class="ca-fact-l">Risk of spreading</div>'
                f'<div class="ca-fact-v"><span class="ca-dot" style="background:{risk_color(risk)}"></span>{esc(risk)}</div></div>'
                f'<div><div class="ca-fact-l">Ethylene gas</div><div class="ca-fact-v">{eth:g} ppm</div></div>'
                f'<div><div class="ca-fact-l">Truck temperature</div><div class="ca-fact-v">{temp:g} °C</div></div>'
                "</div>",
                unsafe_allow_html=True,
            )


def render_kpis(df: pd.DataFrame):
    crit = int((df["severity_score"] >= 8).sum())
    latest_t = df.iloc[0]["temp_c"]
    delta = ""
    if len(df) > 1 and pd.notna(latest_t) and pd.notna(df.iloc[1]["temp_c"]):
        d = latest_t - df.iloc[1]["temp_c"]
        delta = f'<div class="ca-kpi-l">{"Up" if d >= 0 else "Down"} {abs(d):.1f} °C since the last audit</div>'
    crit_color = "var(--bruise)" if crit else "var(--ink)"
    st.markdown(
        '<div class="ca-kpis">'
        f'<div class="ca-kpi"><div class="ca-kpi-v">{len(df)}</div><div class="ca-kpi-l">Spoilage alerts</div></div>'
        f'<div class="ca-kpi"><div class="ca-kpi-v" style="color:{crit_color}">{crit}</div><div class="ca-kpi-l">Critical alerts, severity 8 or higher</div></div>'
        f'<div class="ca-kpi"><div class="ca-kpi-v">{df["days_remaining"].mean():.1f}<small>days</small></div><div class="ca-kpi-l">Average shelf life left</div></div>'
        f'<div class="ca-kpi"><div class="ca-kpi-v">{latest_t:g}<small>°C</small></div><div class="ca-kpi-l">Latest truck temperature</div>{delta}</div>'
        "</div>",
        unsafe_allow_html=True,
    )


def render_tape(df: pd.DataFrame, selected_pos):
    chron = df.iloc[::-1].tail(60).reset_index(drop=True)  # oldest left, newest right
    n = len(chron)
    w = 1000 / n
    bars = []
    for i, r in chron.iterrows():
        sev = num(r, "severity_score")
        h = max(5.0, sev / 10 * 150)
        bars.append(
            f'<rect x="{i * w + w * 0.14:.2f}" y="{150 - h:.1f}" width="{w * 0.72:.2f}" height="{h:.1f}" '
            f'fill="{ramp(sev)}"><title>#{esc(r.get("id"))}, zone {esc(r.get("zone_id"))}, severity {sev:.0f}, '
            f"{esc(fmt_time(r['ts']))}</title></rect>"
        )
    guide = '<line x1="0" x2="1000" y1="30" y2="30" stroke="#B8322F" stroke-width="1" stroke-dasharray="5 5" vector-effect="non-scaling-stroke"/>'
    pin = ""
    if selected_pos is not None:
        idx = n - 1 - selected_pos
        if 0 <= idx < n:
            pin = f'<i class="ca-tape-pin" style="left:{(idx + 0.5) / n * 100:.2f}%"></i>'
            bars.append(
                f'<rect x="{idx * w + w * 0.05:.2f}" y="0" width="{w * 0.9:.2f}" height="150" fill="none" '
                'stroke="#12262D" stroke-width="2" vector-effect="non-scaling-stroke"/>'
            )
    st.markdown(
        '<h2 class="ca-h2">Severity over time</h2>'
        '<p class="ca-note">One bar per audit, newest on the right. Taller and darker means worse. '
        "The dashed line marks the critical level.</p>"
        '<div class="ca-tape">'
        '<span class="ca-tape-flag" style="top:30px">Critical, 8</span>'
        f'<svg viewBox="0 0 1000 150" preserveAspectRatio="none" role="img" '
        f'aria-label="Severity of the last {n} audits">{guide}{"".join(bars)}</svg>{pin}</div>'
        f'<div class="ca-tape-axis"><span>{esc(fmt_time(chron.iloc[0]["ts"]))}</span>'
        f'<span>{esc(fmt_time(chron.iloc[-1]["ts"]))}</span></div>',
        unsafe_allow_html=True,
    )


def selected_row_position():
    state = st.session_state.get("audit_log")
    try:
        rows = state["selection"]["rows"]
        return rows[0] if rows else None
    except (KeyError, TypeError, IndexError):
        return None


def render_log(df: pd.DataFrame):
    st.markdown(
        '<h2 class="ca-h2" style="margin-top:2.25rem">Audit log</h2>'
        '<p class="ca-note">Select a row to inspect that incident above. Clear the selection to return to the latest.</p>',
        unsafe_allow_html=True,
    )
    pct = df["defect_ratio"] * (100 if df["defect_ratio"].max() <= 1 else 1)
    view = pd.DataFrame({
        "Time": df["ts"],
        "Zone": df["zone_id"],
        "Severity": df["severity_score"],
        "Days left": df["days_remaining"],
        "Defects": pct,
        "Fresh": df["fresh_count"],
        "Rotten": df["rotten_count"],
        "Truck °C": df["temp_c"],
        "Spread risk": df["contagion_risk"],
        "Recommended action": df["recommended_action"],
        "ID": df["id"],
    })
    def sev_style(v):
        if pd.isna(v):
            return ""
        return f"background-color: {ramp(v)}; color: #fff; font-weight: 700; text-align: center"

    styled = view.style.map(sev_style, subset=["Severity"])
    wide(
        st.dataframe,
        styled,
        key="audit_log",
        on_select="rerun",
        selection_mode="single-row",
        hide_index=True,
        column_config={
            "Time": st.column_config.DatetimeColumn(format="DD MMM, HH:mm"),
            "Severity": st.column_config.NumberColumn(format="%d", width="small"),
            "Defects": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d%%"),
            "Days left": st.column_config.NumberColumn(format="%.1f"),
            "Truck °C": st.column_config.NumberColumn(format="%.1f"),
            "Recommended action": st.column_config.TextColumn(width="large"),
        },
    )


# ---------- page ----------

def dashboard():
    sample = st.session_state.get("sample", False)

    if sample:
        audits, err = st.session_state.setdefault("sample_rows", sample_audits()), None
    else:
        audits, err = fetch_audits(API_URL, FETCH_LIMIT)

    top_l, top_zone, top_sev = st.columns([2.2, 2.2, 1.6], vertical_alignment="bottom")

    with top_l:
        if err:
            st.markdown(status_pill("#B8322F", "Backend offline"), unsafe_allow_html=True)
        elif sample:
            pill_col, btn_col = st.columns([3, 2], vertical_alignment="center")
            with pill_col:
                st.markdown(status_pill("#C9A227", "Showing sample data"), unsafe_allow_html=True)
            with btn_col:
                if st.button("Use live data", key="sample_off"):
                    st.session_state["sample"] = False
                    st.rerun()
        else:
            st.markdown(status_pill("#5E9B3A", f"Live, updated {datetime.now():%H:%M:%S}"), unsafe_allow_html=True)

    if err:
        render_offline(err)
        return
    if not audits:
        render_empty()
        return

    df = pd.DataFrame(audits)
    for col, default in [("severity_score", 0), ("days_remaining", 0), ("temp_c", float("nan")),
                         ("defect_ratio", 0), ("fresh_count", 0), ("rotten_count", 0), ("ethylene_ppm", 0)]:
        df[col] = pd.to_numeric(df.get(col, default), errors="coerce")
    df["ts"] = pd.to_datetime(df.get("timestamp"), errors="coerce")
    if df["ts"].notna().all():
        df = df.sort_values("ts", ascending=False, kind="stable")
    df = df.reset_index(drop=True)

    zones = sorted(df["zone_id"].dropna().astype(str).unique())
    with top_zone:
        picked = st.multiselect("Zones", zones, default=zones, key="zones")
    with top_sev:
        min_sev = st.slider("Minimum severity", 0, 10, 0, key="min_sev")

    df = df[df["zone_id"].astype(str).isin(picked) & (df["severity_score"] >= min_sev)].reset_index(drop=True)
    if df.empty:
        st.markdown(
            '<div class="ca-panel"><h3>No audits match these filters</h3>'
            "<p>Add more zones or lower the minimum severity to see results.</p></div>",
            unsafe_allow_html=True,
        )
        return

    pos = selected_row_position()
    if pos is not None and pos >= len(df):
        pos = None
    render_hero(df.iloc[pos if pos is not None else 0], is_latest=pos in (None, 0))
    render_kpis(df)
    render_tape(df, pos)
    render_log(df)


st.markdown(CSS, unsafe_allow_html=True)
if st.query_params.get("sample") == "1":
    st.session_state["sample"] = True
render_header()
run_every = REFRESH_SECONDS if st.session_state.get("auto", True) else None
st.fragment(run_every=run_every)(dashboard)()
