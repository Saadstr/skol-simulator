"""Turn a SimSummary into tables used by the dashboard, scripts and tests."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .simulation import BRACKET_LEN, SimInputs, SimSummary
from .standings import League


def team_table(summary: SimSummary, league: League) -> pd.DataFrame:
    n = summary.n
    reach = summary.reach
    seed_p = summary.seed_counts / n
    rec = summary.record_counts.reshape(32, -1)
    flat = rec.argmax(axis=1)
    w_mode, t_mode = np.unravel_index(flat, summary.record_counts.shape[1:])
    games = (summary.wins_sum + summary.losses_sum + summary.ties_sum) / n
    df = pd.DataFrame(
        {
            "team": league.teams,
            "name": league.names,
            "conf": ["AFC" if c == 0 else "NFC" for c in league.conf],
            "exp_wins": summary.wins_sum / n,
            "exp_losses": summary.losses_sum / n,
            "exp_ties": summary.ties_sum / n,
            "playoffs": reach[:, 1],
            "miss_playoffs": 1 - reach[:, 1],
            "division": seed_p[:, 1:5].sum(1),
            "wildcard": seed_p[:, 5:8].sum(1),
            "bye": seed_p[:, 1],
            "divisional": reach[:, 2],
            "conference": reach[:, 3],
            "super_bowl": reach[:, 4],
            "champion": reach[:, 5],
            "modal_record": [
                f"{w}-{int(round(g - w - t))}" + (f"-{t}" if t else "") for w, t, g in zip(w_mode, t_mode, games)
            ],
            "modal_record_prob": rec.max(axis=1) / n,
        }
    )
    df["division_name"] = [league.div_names[d] for d in league.div]
    for k in range(1, 8):
        df[f"seed_{k}"] = seed_p[:, k]
    df["playoffs_se"] = summary.se(df["playoffs"].to_numpy())
    df["champion_se"] = summary.se(df["champion"].to_numpy())
    return df


def likely_opponents(summary: SimSummary, league: League, team: int, top: int = 5) -> pd.DataFrame:
    counts = summary.opp_counts[team]
    made = summary.reach[team, 1] * summary.n
    order = np.argsort(-counts)[:top]
    rows = [
        {"Opponent": league.teams[o], "Meetings per 100 seasons": 100 * counts[o] / summary.n,
         "Share of playoff runs": counts[o] / made if made else 0.0,
         "Super Bowl meetings %": 100 * summary.sb_opp_counts[team, o] / summary.n}
        for o in order if counts[o] > 0
    ]
    return pd.DataFrame(rows)


def decode_bracket(key: np.ndarray) -> dict:
    assert len(key) == BRACKET_LEN
    seeds = key[:14].reshape(2, 7)
    return {
        "seeds": seeds,
        "wc_win": key[14:20].reshape(2, 3),
        "div_win": key[20:24].reshape(2, 2),
        "conf_win": key[24:26],
        "champion": int(key[26]),
    }


def bracket_games(br: dict) -> dict:
    """Rebuild matchups (with reseeding) from a decoded bracket."""
    seeds = br["seeds"]
    out = {"wc": [], "div": [], "conf": [], "sb": None}
    for c in (0, 1):
        s = list(seeds[c])
        wc = [(s[1], s[6]), (s[2], s[5]), (s[3], s[4])]
        out["wc"].append(wc)
        wseeds = sorted(s.index(w) for w in br["wc_win"][c])
        div = [(s[0], s[wseeds[2]]), (s[wseeds[0]], s[wseeds[1]])]
        out["div"].append(div)
        dseeds = sorted(s.index(w) for w in br["div_win"][c])
        out["conf"].append((s[dseeds[0]], s[dseeds[1]]))
    out["sb"] = (int(br["conf_win"][0]), int(br["conf_win"][1]))
    return out


def most_likely_outcomes_bracket(summary: SimSummary, inputs: SimInputs) -> dict:
    """Bracket built from individually most likely pieces (NOT a simulated season):
    each seed goes to the team most likely to hold it, and each game goes to the
    model favourite."""
    league = inputs.league
    seeds = np.zeros((2, 7), dtype=np.int64)
    for c in (0, 1):
        used: set[int] = set()
        teams = np.flatnonzero(league.conf == c)
        for k in range(1, 8):
            cand = [t for t in teams if t not in used]
            pick = max(cand, key=lambda t: summary.seed_counts[t, k])
            seeds[c, k - 1] = pick
            used.add(pick)
    P = inputs.p_home_site

    def fav(h, a):
        return h if P[h, a] >= 0.5 else a

    wc_win = np.zeros((2, 3), dtype=np.int64)
    div_win = np.zeros((2, 2), dtype=np.int64)
    conf_win = np.zeros(2, dtype=np.int64)
    for c in (0, 1):
        s = list(seeds[c])
        for j, (h, a) in enumerate([(s[1], s[6]), (s[2], s[5]), (s[3], s[4])]):
            wc_win[c, j] = fav(h, a)
        ws = sorted(s.index(w) for w in wc_win[c])
        for j, (h, a) in enumerate([(s[0], s[ws[2]]), (s[ws[0]], s[ws[1]])]):
            div_win[c, j] = fav(h, a)
        ds = sorted(s.index(w) for w in div_win[c])
        conf_win[c] = fav(s[ds[0]], s[ds[1]])
    a, b = conf_win
    champ = a if inputs.p_neutral[a, b] >= 0.5 else b
    return {"seeds": seeds, "wc_win": wc_win, "div_win": div_win, "conf_win": conf_win, "champion": int(champ)}
