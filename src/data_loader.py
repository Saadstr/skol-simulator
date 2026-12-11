"""Download, normalize and cache nflverse data.

Every dataset comes from nflverse via ``nflreadpy``. Historical seasons are cached
once; the current season is refreshed when the cache is older than
``CACHE_TTL_HOURS``. If a download fails the most recent valid cache is used and
the bundle carries a warning. Nothing is ever synthesized: if there is no cache
and no network, :class:`DataUnavailableError` is raised.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
from dataclasses import dataclass, field

import pandas as pd

from .config import ABBR_MAP, CACHE_DIR, CACHE_TTL_HOURS, HISTORY_START

log = logging.getLogger(__name__)

QB_COLUMNS = [
    "player_id", "player_display_name", "position", "season", "week", "season_type",
    "game_id", "team", "opponent_team", "attempts", "completions", "sacks_suffered",
    "passing_yards", "passing_tds", "passing_interceptions", "passing_epa", "passing_cpoe",
]
TEAM_STAT_COLUMNS = [
    "season", "week", "team", "season_type", "game_id", "opponent_team",
    "attempts", "completions", "carries", "sacks_suffered", "passing_yards", "rushing_yards",
    "passing_epa", "rushing_epa", "passing_cpoe", "passing_interceptions", "fumbles_lost_total",
    "def_interceptions", "fumble_recovery_opp",
]


class DataUnavailableError(RuntimeError):
    """Raised when neither the network nor the local cache can supply data."""


@dataclass
class DataBundle:
    schedules: pd.DataFrame  # every game 1999..current season (REG + POST), normalized abbreviations
    team_stats: pd.DataFrame  # one row per team-game with box-score/EPA totals
    qb_stats: pd.DataFrame  # one row per passer-game
    teams: pd.DataFrame  # the 32 current franchises with conference/division
    current_season: int
    last_updated: str  # ISO timestamp (UTC) of the last successful download
    from_cache: bool = False
    warnings: list[str] = field(default_factory=list)

    @property
    def season_games(self) -> pd.DataFrame:
        s = self.schedules
        return s[(s["season"] == self.current_season)].copy()

    @property
    def data_version(self) -> str:
        """Short key that changes whenever the completed-game set changes."""
        s = self.season_games
        done = s["home_score"].notna()
        return f"{self.current_season}-{int(done.sum())}-{self.last_updated}"


# ----------------------------------------------------------------------------- helpers

def detect_current_season(today: dt.date | None = None) -> int:
    """Season whose games are being played (or were most recently played).

    Uses nflreadpy's own logic when available; otherwise the NFL season starts on
    the Thursday after Labor Day (first Monday of September).
    """
    if today is None:
        try:
            import nflreadpy as nfl

            return int(nfl.get_current_season())
        except Exception:  # pragma: no cover - fallback path
            today = dt.date.today()
    year = today.year
    sept1 = dt.date(year, 9, 1)
    labor_day = sept1 + dt.timedelta(days=(7 - sept1.weekday()) % 7)
    kickoff = labor_day + dt.timedelta(days=3)
    return year if today >= kickoff else year - 1


def _normalize_abbr(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = df[c].replace(ABBR_MAP)
    return df


def _to_pandas(frame) -> pd.DataFrame:
    return frame.to_pandas() if hasattr(frame, "to_pandas") else pd.DataFrame(frame)


def _fetch_schedules(seasons: list[int]) -> pd.DataFrame:
    import nflreadpy as nfl

    df = _to_pandas(nfl.load_schedules(seasons))
    df = df[df["game_type"].isin(["REG", "WC", "DIV", "CON", "SB"])].copy()
    df = _normalize_abbr(df, ["home_team", "away_team"])
    return df


def _fetch_team_stats(seasons: list[int]) -> pd.DataFrame:
    import nflreadpy as nfl

    df = _to_pandas(nfl.load_team_stats(seasons, summary_level="week"))
    keep = [c for c in TEAM_STAT_COLUMNS if c in df.columns]
    return _normalize_abbr(df[keep].copy(), ["team", "opponent_team"])


def _fetch_qb_stats(seasons: list[int]) -> pd.DataFrame:
    import nflreadpy as nfl

    df = _to_pandas(nfl.load_player_stats(seasons, summary_level="week"))
    keep = [c for c in QB_COLUMNS if c in df.columns]
    df = df[keep]
    df = df[(df["attempts"].fillna(0) + df["sacks_suffered"].fillna(0)) > 0].copy()
    return _normalize_abbr(df, ["team", "opponent_team"])


def _fetch_teams(current_season_teams: set[str]) -> pd.DataFrame:
    import nflreadpy as nfl

    df = _to_pandas(nfl.load_teams())
    df = df[df["team_abbr"].isin(current_season_teams)]
    df = df.drop_duplicates("team_abbr")
    cols = ["team_abbr", "team_name", "team_nick", "team_conf", "team_division", "team_color", "team_color2"]
    return df[[c for c in cols if c in df.columns]].sort_values("team_abbr").reset_index(drop=True)


DATASETS = {
    "schedules": _fetch_schedules,
    "team_stats": _fetch_team_stats,
    "qb_stats": _fetch_qb_stats,
}


def _meta_path():
    return CACHE_DIR / "metadata.json"


def _read_meta() -> dict:
    p = _meta_path()
    if p.exists():
        try:
            return json.loads(p.read_text())
        except json.JSONDecodeError:
            return {}
    return {}


def _write_meta(meta: dict) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _meta_path().write_text(json.dumps(meta, indent=2))


def _cache_file(name: str, part: str):
    return CACHE_DIR / f"{name}_{part}.parquet"


def _cache_complete() -> bool:
    return all(_cache_file(n, p).exists() for n in DATASETS for p in ("hist", "current")) and _cache_file(
        "teams", "current"
    ).exists()


def _load_from_cache(meta: dict, warnings: list[str]) -> DataBundle:
    frames = {}
    for name in DATASETS:
        hist = pd.read_parquet(_cache_file(name, "hist"))
        cur = pd.read_parquet(_cache_file(name, "current"))
        frames[name] = pd.concat([hist, cur], ignore_index=True)
    teams = pd.read_parquet(_cache_file("teams", "current"))
    return DataBundle(
        schedules=_finalize_schedules(frames["schedules"]),
        team_stats=frames["team_stats"],
        qb_stats=frames["qb_stats"],
        teams=teams,
        current_season=int(meta["current_season"]),
        last_updated=meta["last_success"],
        from_cache=True,
        warnings=warnings,
    )


def _finalize_schedules(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["gameday"] = pd.to_datetime(df["gameday"])
    df = df.sort_values(["gameday", "gametime", "game_id"], na_position="last").reset_index(drop=True)
    return df


def load_data(force_refresh: bool = False, now: dt.datetime | None = None) -> DataBundle:
    """Return all data needed by the app, using the cache when it is fresh."""
    now = now or dt.datetime.now(dt.timezone.utc)
    meta = _read_meta()
    current = detect_current_season()

    if not force_refresh and _cache_complete() and meta.get("current_season") == current:
        age = now - dt.datetime.fromisoformat(meta["last_success"])
        if age < dt.timedelta(hours=CACHE_TTL_HOURS):
            return _load_from_cache(meta, [])

    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        hist_seasons = list(range(HISTORY_START, current))
        need_hist = meta.get("hist_through") != current - 1 or not all(
            _cache_file(n, "hist").exists() for n in DATASETS
        )
        for name, fetch in DATASETS.items():
            if need_hist:
                fetch(hist_seasons).to_parquet(_cache_file(name, "hist"), index=False)
            fetch([current]).to_parquet(_cache_file(name, "current"), index=False)
        cur_sched = pd.read_parquet(_cache_file("schedules", "current"))
        team_set = set(cur_sched["home_team"]) | set(cur_sched["away_team"])
        if len(team_set) != 32:
            raise DataUnavailableError(f"Expected 32 teams in the {current} schedule, found {len(team_set)}")
        _fetch_teams(team_set).to_parquet(_cache_file("teams", "current"), index=False)
        meta = {
            "current_season": current,
            "hist_through": current - 1,
            "last_success": now.isoformat(timespec="seconds"),
        }
        _write_meta(meta)
        return _load_from_cache(meta, [])
    except Exception as exc:  # network or parsing failure
        log.warning("Data refresh failed: %s", exc)
        if _cache_complete() and meta.get("last_success"):
            msg = (
                f"Could not refresh NFL data ({type(exc).__name__}: {exc}). "
                f"Showing the last valid cached dataset from {meta['last_success']} UTC."
            )
            return _load_from_cache(meta, [msg])
        raise DataUnavailableError(
            "NFL data could not be downloaded and no cached dataset exists. "
            "Check your internet connection and try again."
        ) from exc


# ----------------------------------------------------------------------------- derived views

def completed_mask(df: pd.DataFrame) -> pd.Series:
    return df["home_score"].notna() & df["away_score"].notna()


def current_standings(bundle: DataBundle) -> pd.DataFrame:
    """Actual standings from completed regular-season games of the current season."""
    g = bundle.season_games
    g = g[(g["game_type"] == "REG") & completed_mask(g)]
    rows = []
    for side, opp in (("home", "away"), ("away", "home")):
        t = pd.DataFrame(
            {
                "team": g[f"{side}_team"],
                "pf": g[f"{side}_score"],
                "pa": g[f"{opp}_score"],
                "home": side == "home",
            }
        )
        rows.append(t)
    tg = pd.concat(rows, ignore_index=True)
    tg["w"] = (tg["pf"] > tg["pa"]).astype(int)
    tg["l"] = (tg["pf"] < tg["pa"]).astype(int)
    tg["t"] = (tg["pf"] == tg["pa"]).astype(int)
    tg["hw"] = tg["w"] * tg["home"]
    tg["hl"] = tg["l"] * tg["home"]
    agg = tg.groupby("team").agg(
        w=("w", "sum"), l=("l", "sum"), t=("t", "sum"), pf=("pf", "sum"), pa=("pa", "sum"),
        home_w=("hw", "sum"), home_l=("hl", "sum"),
    )
    out = bundle.teams.set_index("team_abbr")[["team_name", "team_conf", "team_division"]].join(agg).fillna(0)
    for c in ["w", "l", "t", "pf", "pa", "home_w", "home_l"]:
        out[c] = out[c].astype(int)
    out["away_w"] = out["w"] - out["home_w"]
    out["away_l"] = out["l"] - out["home_l"]
    games = out["w"] + out["l"] + out["t"]
    out["pct"] = ((out["w"] + 0.5 * out["t"]) / games.where(games > 0)).fillna(0.0)
    out["diff"] = out["pf"] - out["pa"]
    return out.reset_index().rename(columns={"index": "team", "team_abbr": "team"})
