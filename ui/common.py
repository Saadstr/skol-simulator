"""Shared dashboard state: cached data/models/simulations, sidebar controls, styling."""
from __future__ import annotations

import datetime as dt
import threading
from collections import OrderedDict

import numpy as np
import pandas as pd
import streamlit as st

from src.config import APP_NAME, ELIMINATED_RED, GOLD, MODEL_DIR, MUTED, PANEL, PURPLE, SIM_COUNTS, TAGLINE, VIKINGS
from src.data_loader import DataUnavailableError, current_standings, load_data
from src.models import MODEL_NAMES, ModelBundle
from src.pipeline import SeasonContext, build_context
from src.reports import team_table
from src.simulation import SimSummary, run_simulation

DEFAULT_SEED = 1961


def _info_kwargs() -> dict:
    """Metric kwargs for a neutral, informational delta (no colour, no arrow where supported)."""
    import inspect

    kw = {"delta_color": "off"}
    if "delta_arrow" in inspect.signature(st.metric).parameters:
        kw["delta_arrow"] = "off"
    return kw


INFO = _info_kwargs()
CSS = f"""
<style>
  .block-container {{ padding-top: 2.2rem; max-width: 1400px; }}
  h1, h2, h3 {{ letter-spacing: -0.01em; }}
  h1 {{ border-bottom: 2px solid {GOLD}; padding-bottom: .35rem; display: inline-block; }}
  div[data-testid="stMetric"] {{ background: {PANEL}; border: 1px solid #2A2238; border-radius: 6px;
      padding: .6rem .8rem; }}
  div[data-testid="stMetricValue"] {{ font-size: 1.55rem; }}
  div[data-testid="stMetricLabel"] p {{ color: {MUTED}; font-size: .8rem; text-transform: uppercase;
      letter-spacing: .04em; }}
  .skol-note {{ color: {MUTED}; font-size: .85rem; }}
  .skol-tag {{ display:inline-block; padding: .1rem .5rem; border-radius: 3px; background: {PURPLE};
      color: {GOLD}; font-size: .75rem; font-weight: 600; letter-spacing: .03em; }}
  .skol-elim {{ display:inline-block; padding:.1rem .5rem; border-radius:3px; background:#3A1418;
      color:{ELIMINATED_RED}; border:1px solid {ELIMINATED_RED}; font-size:.75rem; font-weight:700;
      letter-spacing:.05em; }}
  .skol-elim-value {{ color:{ELIMINATED_RED}; }}
  .skol-banner {{ border-left: 4px solid {GOLD}; background: {PANEL}; padding: .8rem 1rem; border-radius: 4px; }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------------- cached resources

@st.cache_resource(show_spinner="Loading NFL data from nflverse...", ttl=dt.timedelta(hours=6))
def get_data(refresh_token: int = 0):
    return load_data(force_refresh=refresh_token > 0)


@st.cache_resource(show_spinner="Loading models (the first run trains them, about a minute)...")
def get_models(data_version: str, _data) -> ModelBundle:
    path = MODEL_DIR / "model_bundle.joblib"
    if path.exists():
        try:
            return ModelBundle.load(path)
        except Exception:  # incompatible library versions: retrain below
            pass
    from src.training import train_all

    return train_all(_data)


@st.cache_resource(show_spinner="Building features and matchup probabilities...")
def get_context(data_version: str, model_stamp: str, _data, _models) -> SeasonContext:
    return build_context(_data, _models)


_SIM_CACHE: "OrderedDict[tuple, SimSummary]" = OrderedDict()
_SIM_LOCK = threading.Lock()


def cached_simulation(ctx: SeasonContext, model: str, n: int, seed: int, forced: dict | None = None,
                      label: str = "Simulating seasons") -> SimSummary:
    """Process-wide cache of simulation summaries (keyed by data, model, size, seed, scenario)."""
    forced = forced or {}
    key = (ctx.data.data_version, model, n, seed, tuple(sorted(forced.items())))
    with _SIM_LOCK:
        if key in _SIM_CACHE:
            _SIM_CACHE.move_to_end(key)
            return _SIM_CACHE[key]
    bar = st.progress(0.0, text=f"{label}: 0 / {n:,}")

    def progress(done, total):
        bar.progress(done / total, text=f"{label}: {done:,} / {total:,}")

    summary = run_simulation(ctx.inputs(model), n, seed=seed, forced=forced, progress=progress)
    bar.empty()
    with _SIM_LOCK:
        _SIM_CACHE[key] = summary
        while len(_SIM_CACHE) > 16:
            _SIM_CACHE.popitem(last=False)
    return summary


# ----------------------------------------------------------------------------- page bootstrap

class AppState:
    """Everything a page needs, resolved from the sidebar controls."""

    def __init__(self, data, models, ctx, model, n_sims, seed):
        self.data = data
        self.models = models
        self.ctx = ctx
        self.model = model
        self.n_sims = n_sims
        self.seed = seed

    @property
    def league(self):
        return self.ctx.league

    def summary(self) -> SimSummary:
        return cached_simulation(self.ctx, self.model, self.n_sims, self.seed)

    def table(self) -> pd.DataFrame:
        s = self.summary()
        t = team_table(s, self.league)
        cur = current_standings(self.data).set_index("team")
        t = t.join(cur[["w", "l", "t", "pf", "pa", "diff", "pct"]], on="team")
        t["record"] = [fmt_record(w, l, ti) for w, l, ti in zip(t["w"], t["l"], t["t"])]
        t["eliminated"] = self.ctx.eliminated()
        return t

    def team_index(self, abbr: str) -> int:
        return self.league.index[abbr]

    @property
    def games_remaining(self) -> int:
        return int((~self.ctx.sched.completed).sum())

    @property
    def current_week(self) -> int | None:
        s = self.ctx.sched
        rem = s.week[~s.completed]
        return int(rem.min()) if len(rem) else None


def fmt_record(w, l, t=0) -> str:
    return f"{int(w)}-{int(l)}" + (f"-{int(t)}" if t else "")


def pct(x: float, digits: int = 1) -> str:
    # a simulated 100% is not a guarantee, so it is shown as ">99.9%"; likewise a simulated 0% for
    # a team that is still alive is shown as "≈0%" (a true 0% is reserved for eliminated teams)
    if x <= 0:
        return "≈0%"
    if x < 0.001:
        return "<0.1%"
    if x > 0.999:
        return ">99.9%"
    return f"{100 * x:.{digits}f}%"


def prob_table(df: pd.DataFrame, bars: list[str] = (), plain: list[str] = (), height: int | None = None,
               digits: int = 1, eliminated=None) -> None:
    """Show a table whose probability columns (0-1) render as percentages; ``bars`` get bar cells.

    ``eliminated`` (booleans aligned with the rows) marks teams that can no longer win the
    Super Bowl: their zero probabilities are shown in red and a Status column is added.
    """
    out = df.copy().reset_index(drop=True)
    cfg = {}
    prob_cols = list(bars) + list(plain)
    for c in prob_cols:
        out[c] = 100 * out[c].astype(float)
        if c in bars:
            cfg[c] = st.column_config.ProgressColumn(c, min_value=0, max_value=100, format=f"%.{digits}f%%")
        else:
            cfg[c] = st.column_config.NumberColumn(c, format=f"%.{digits}f%%")
    kw = {"height": height} if height else {}
    data = out
    if eliminated is not None:
        elim = np.asarray(eliminated, dtype=bool)
        pos = 1 if len(out.columns) > 1 else 0
        out.insert(pos, "Status", np.where(elim, "Eliminated", ""))
        name_cols = [c for c in ("Team", "Opponent") if c in out.columns]

        def paint(frame: pd.DataFrame) -> pd.DataFrame:
            css = pd.DataFrame("", index=frame.index, columns=frame.columns)
            css.loc[elim, "Status"] = f"color: {ELIMINATED_RED}; font-weight: 700"
            for c in name_cols:
                css.loc[elim, c] = f"color: {ELIMINATED_RED}"
            for c in prob_cols:
                css.loc[elim & (frame[c] <= 0), c] = f"color: {ELIMINATED_RED}"
            return css

        data = out.style.apply(paint, axis=None)
    st.dataframe(data, column_config=cfg, hide_index=True, width="stretch", **kw)


def eliminated_badge() -> str:
    return "<span class='skol-elim'>ELIMINATED</span>"


def sidebar_and_state() -> AppState:
    """Render the shared sidebar and return the resolved state (stops the page on fatal errors)."""
    if "refresh_token" not in st.session_state:
        st.session_state.refresh_token = 0
    with st.sidebar:
        st.markdown(f"### {APP_NAME}")
        st.caption(TAGLINE)
    try:
        data = get_data(st.session_state.refresh_token)
    except DataUnavailableError as exc:
        st.error(str(exc))
        st.stop()
    models = get_models(data.data_version, data)
    ctx = get_context(data.data_version, models.evaluation.get("generated_at", ""), data, models)

    with st.sidebar:
        options = list(MODEL_NAMES)
        pooled = models.evaluation.get("pooled", {})

        def label(m):
            ll = pooled.get(m, {}).get("log_loss")
            star = " (default)" if m == models.default else ""
            return f"{MODEL_NAMES[m]}{star}" + (f" · log loss {ll:.4f}" if ll else "")

        model = st.selectbox("Prediction model", options, index=options.index(models.default), format_func=label,
                             key="model")
        n_sims = st.select_slider("Simulations", options=SIM_COUNTS, value=10_000, format_func=lambda n: f"{n:,}",
                                  key="n_sims")
        if n_sims >= 1_000_000:
            st.caption("1,000,000 seasons takes a few minutes on a laptop.")
        seed = int(st.number_input("Random seed", min_value=0, max_value=2**31 - 1, value=DEFAULT_SEED, step=1,
                                   key="seed", help="Same seed + same settings = identical results."))
        st.divider()
        updated = dt.datetime.fromisoformat(data.last_updated)
        st.markdown(
            f"<span class='skol-note'>Season {data.current_season} · data updated "
            f"{updated:%b %d, %Y %H:%M} UTC<br>Models trained through {models.trained_through}</span>",
            unsafe_allow_html=True,
        )
        if st.button("Refresh NFL data", width="stretch"):
            st.session_state.refresh_token += 1
            get_data.clear()
            st.rerun()
    for w in data.warnings:
        st.warning(w)
    return AppState(data, models, ctx, model, n_sims, seed)


def simulated_disclaimer(summary: SimSummary) -> None:
    st.markdown(
        f"<span class='skol-note'>Simulated probabilities from {summary.n:,} seasons "
        f"({MODEL_NAMES.get(summary.model_name, summary.model_name)}, seed {summary.seed}, "
        f"{summary.seconds:.1f}s). They are estimates, not guarantees; ± values are Monte Carlo "
        f"standard errors.</span>",
        unsafe_allow_html=True,
    )


def team_options(league, first: str = VIKINGS) -> list[str]:
    teams = list(league.teams)
    return [first] + sorted(t for t in teams if t != first)


def team_label(league, abbr: str) -> str:
    return f"{abbr} · {league.names[league.index[abbr]]}"


def np_int(x) -> int:
    return int(np.asarray(x).item())
