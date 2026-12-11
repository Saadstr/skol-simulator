"""Project-wide constants and paths."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
ARTIFACT_DIR = DATA_DIR / "artifacts"
MODEL_DIR = ROOT / "models"

APP_NAME = "SKOL Simulator"
TAGLINE = "Quantifying Minnesota sports trauma since 1961."

# Data windows
HISTORY_START = 1999  # first nflverse season; used to warm up Elo/rolling features
TRAIN_START = 2010  # first season used to fit and evaluate models
ELO_TUNE_SEASONS = (2002, 2009)  # Elo hyperparameters are tuned only on these seasons
XGB_TUNE_VALID_SEASONS = (2012, 2013, 2014, 2015)  # time-aware CV folds for tuning
BACKTEST_START = 2016  # first out-of-sample backtest season

CACHE_TTL_HOURS = 6

# Franchise facts
VIKINGS = "MIN"

# First season of each current franchise (its full lineage, under today's abbreviation).
FRANCHISE_FIRST_SEASON = {
    "ARI": 1920, "ATL": 1966, "BAL": 1996, "BUF": 1960, "CAR": 1995, "CHI": 1920, "CIN": 1968, "CLE": 1946,
    "DAL": 1960, "DEN": 1960, "DET": 1930, "GB": 1921, "HOU": 2002, "IND": 1953, "JAX": 1995, "KC": 1960,
    "LA": 1937, "LAC": 1960, "LV": 1960, "MIA": 1966, "MIN": 1961, "NE": 1960, "NO": 1967, "NYG": 1925,
    "NYJ": 1960, "PHI": 1933, "PIT": 1933, "SEA": 1976, "SF": 1946, "TB": 1976, "TEN": 1960, "WAS": 1932,
}
# Seasons a franchise did not play (the Browns were suspended 1996-1998).
FRANCHISE_INACTIVE = {"CLE": (1996, 1997, 1998)}

# nflverse game data starts in 1999, so Super Bowls I-XXXIII (seasons 1966-1998) come from
# this historical table; titles from 1999 onward are read from the data. Keyed by season,
# with the champion under its current abbreviation (Baltimore Colts -> IND, Oakland/LA Raiders -> LV).
SUPER_BOWL_CHAMPIONS_BEFORE_DATA = {
    1966: "GB", 1967: "GB", 1968: "NYJ", 1969: "KC", 1970: "IND", 1971: "DAL", 1972: "MIA", 1973: "MIA",
    1974: "PIT", 1975: "PIT", 1976: "LV", 1977: "DAL", 1978: "PIT", 1979: "PIT", 1980: "LV", 1981: "SF",
    1982: "WAS", 1983: "LV", 1984: "SF", 1985: "CHI", 1986: "NYG", 1987: "WAS", 1988: "SF", 1989: "SF",
    1990: "NYG", 1991: "WAS", 1992: "DAL", 1993: "DAL", 1994: "SF", 1995: "DAL", 1996: "GB", 1997: "DEN",
    1998: "DEN",
}

# Relocated / renamed franchises mapped to their current nflverse abbreviation so
# rating histories are continuous.
ABBR_MAP = {"OAK": "LV", "SD": "LAC", "STL": "LA", "LAR": "LA"}

# Dashboard palette
PURPLE = "#4F2683"
PURPLE_LIGHT = "#7B52C1"
GOLD = "#FFC62F"
ELIMINATED_RED = "#F2555A"  # teams that can no longer win the Super Bowl
BG = "#0E0B16"
PANEL = "#17121F"
TEXT = "#ECE8F4"
MUTED = "#9C93AE"

SIM_COUNTS = [1_000, 10_000, 100_000, 1_000_000]

ROUND_NAMES = ["Missed playoffs", "Wild Card", "Divisional", "Conference", "Super Bowl", "Champion"]
