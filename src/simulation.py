"""Monte Carlo season simulation.

Pipeline per batch of ``B`` seasons:
  1. completed games keep their real scores
  2. every remaining game is sampled: tie / home win / away win from the tie model and
     the selected game model, then a score consistent with that outcome (for
     points-based tiebreakers)
  3. forced (what-if) outcomes replace the sampled outcome in every season
  4. standings -> division winners -> seeds via official tiebreakers
  5. wild card, divisional (reseeded), conference, Super Bowl
  6. results are folded into running counters (:class:`SimSummary`)

Game probabilities are "cold": every remaining game uses team strength as of today
and ratings are not updated inside a simulated season.

Reproducibility: batch ``i`` draws from ``SeedSequence(seed).spawn(n_batches)[i]``, so a
given (seed, n_sims, batch_size) always produces identical results.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.special import ndtr, ndtri

from .models import ScoreModel, TieModel
from .playoffs import PlayoffResult, no_forced, simulate_playoffs
from .standings import N_TEAMS, BatchStandings, League, Schedule, compute_standings
from .tiebreakers import seed_batch

OUTCOME_CODES = {"home": 0, "away": 1, "tie": 2}
DEFAULT_BATCH = 5_000
MAX_W = 22  # array bound for wins/ties counters (17-game season + headroom)


@dataclass
class SimInputs:
    league: League
    sched: Schedule
    p_home: np.ndarray  # [G] P(home wins | no tie)
    p_tie: np.ndarray  # [G]
    p_home_site: np.ndarray  # [32, 32] postseason, row team hosts
    p_neutral: np.ndarray  # [32, 32]
    score: ScoreModel
    forced_post: np.ndarray = field(default_factory=no_forced)
    model_name: str = ""


@dataclass
class BatchResult:
    hp: np.ndarray
    ap: np.ndarray
    standings: BatchStandings
    playoffs: PlayoffResult
    slow: np.ndarray


def forced_array(sched: Schedule, forced: dict[str, str] | None) -> np.ndarray:
    """Map {game_id: 'home'|'away'|'tie'} to a [G] code array (-1 = simulate)."""
    arr = np.full(sched.n_games, -1, dtype=np.int64)
    if not forced:
        return arr
    pos = {g: i for i, g in enumerate(sched.game_id)}
    for gid, outcome in forced.items():
        if gid not in pos:
            raise KeyError(f"Unknown game {gid}")
        i = pos[gid]
        if sched.completed[i]:
            raise ValueError(f"Game {gid} has already been played")
        arr[i] = OUTCOME_CODES[outcome]
    return arr


def sample_scores(inputs: SimInputs, n: int, rng: np.random.Generator, forced_codes: np.ndarray):
    """[n, G] home and away points for every regular-season game."""
    s = inputs.sched
    G = s.n_games
    hp = np.broadcast_to(s.home_pts, (n, G)).copy()
    ap = np.broadcast_to(s.away_pts, (n, G)).copy()
    rem = np.where(~s.completed)[0]
    if len(rem) == 0:
        return hp, ap
    p = inputs.p_home[rem]
    q = inputs.p_tie[rem]
    u = rng.random((n, len(rem)))
    v = rng.random((n, len(rem)))
    z = rng.standard_normal((n, len(rem)))

    outcome = np.where(u < q, 2, np.where(u < q + (1 - q) * p, 0, 1))
    fc = forced_codes[rem]
    outcome = np.where(fc >= 0, fc[None, :], outcome)

    sd = inputs.score.margin_sd
    mu = sd * ndtri(np.clip(p, 1e-6, 1 - 1e-6))
    f0 = ndtr(-mu / sd)  # P(margin < 0)
    u_home = f0 + v * (1 - f0)
    u_away = v * f0
    uu = np.clip(np.where(outcome == 0, u_home, u_away), 1e-12, 1 - 1e-12)
    m = mu + sd * ndtri(uu)
    margin = np.where(outcome == 0, np.maximum(1, np.rint(m)), np.minimum(-1, np.rint(m)))
    margin = np.where(outcome == 2, 0, margin)

    total = np.maximum(np.abs(margin), np.rint(inputs.score.total_mean + inputs.score.total_sd * z))
    total = total + ((total + margin) % 2)  # make (total + margin) even so scores are integers
    h = (total + margin) // 2
    a = h - margin
    hp[:, rem] = h.astype(np.int64)
    ap[:, rem] = a.astype(np.int64)
    return hp, ap


def simulate_batch(inputs: SimInputs, n: int, rng: np.random.Generator,
                   forced_codes: np.ndarray | None = None) -> BatchResult:
    if forced_codes is None:
        forced_codes = np.full(inputs.sched.n_games, -1, dtype=np.int64)
    hp, ap = sample_scores(inputs, n, rng, forced_codes)
    st = compute_standings(inputs.league, inputs.sched, hp, ap)
    seeds, slow = seed_batch(inputs.league, st, rng)
    po = simulate_playoffs(seeds, inputs.p_home_site, inputs.p_neutral, rng, inputs.forced_post)
    return BatchResult(hp, ap, st, po, slow)


# ----------------------------------------------------------------------------- aggregation

BRACKET_LEN = 14 + 6 + 4 + 2 + 1


def bracket_keys(po: PlayoffResult) -> np.ndarray:
    B = po.seeds.shape[0]
    return np.concatenate(
        [po.seeds.reshape(B, -1), po.wc_win.reshape(B, -1), po.div_win.reshape(B, -1),
         po.conf_win.reshape(B, -1), po.champion[:, None]],
        axis=1,
    ).astype(np.uint8)


@dataclass
class SimSummary:
    n: int
    wins_sum: np.ndarray
    losses_sum: np.ndarray
    ties_sum: np.ndarray
    record_counts: np.ndarray  # [32, MAX_W+1, MAX_W+1] by (wins, ties)
    seed_counts: np.ndarray  # [32, 8]: 0 = missed, 1..7 = seed
    round_counts: np.ndarray  # [32, 6]: furthest round reached
    opp_counts: np.ndarray  # [32, 32] postseason meetings
    sb_opp_counts: np.ndarray  # [32, 32] Super Bowl meetings
    champ_by_wins: np.ndarray  # [32, MAX_W+1]
    playoff_by_wins: np.ndarray  # [32, MAX_W+1]
    bracket_counts: dict
    slow_fraction_sum: float
    seconds: float = 0.0
    samples: list = field(default_factory=list)
    model_name: str = ""
    seed: int | None = None

    @classmethod
    def empty(cls) -> "SimSummary":
        z = np.zeros
        return cls(
            n=0, wins_sum=z(N_TEAMS), losses_sum=z(N_TEAMS), ties_sum=z(N_TEAMS),
            record_counts=z((N_TEAMS, MAX_W + 1, MAX_W + 1), dtype=np.int64),
            seed_counts=z((N_TEAMS, 8), dtype=np.int64), round_counts=z((N_TEAMS, 6), dtype=np.int64),
            opp_counts=z((N_TEAMS, N_TEAMS), dtype=np.int64), sb_opp_counts=z((N_TEAMS, N_TEAMS), dtype=np.int64),
            champ_by_wins=z((N_TEAMS, MAX_W + 1), dtype=np.int64),
            playoff_by_wins=z((N_TEAMS, MAX_W + 1), dtype=np.int64),
            bracket_counts={}, slow_fraction_sum=0.0,
        )

    def add(self, br: BatchResult) -> None:
        st, po = br.standings, br.playoffs
        B = st.batch
        self.n += B
        self.wins_sum += st.W.sum(0)
        self.losses_sum += st.L.sum(0)
        self.ties_sum += st.T.sum(0)
        team = np.broadcast_to(np.arange(N_TEAMS), (B, N_TEAMS))
        W = np.minimum(st.W, MAX_W)
        T = np.minimum(st.T, MAX_W)
        np.add.at(self.record_counts, (team.ravel(), W.ravel(), T.ravel()), 1)

        seed_no = np.zeros((B, N_TEAMS), dtype=np.int64)
        rows = np.arange(B)[:, None, None]
        seed_no[rows, po.seeds] = np.arange(1, 8)[None, None, :]
        np.add.at(self.seed_counts, (team.ravel(), seed_no.ravel()), 1)

        mr = po.max_round()
        np.add.at(self.round_counts, (team.ravel(), mr.ravel()), 1)

        pairs = [po.wc_games.reshape(B, -1, 2), po.div_games.reshape(B, -1, 2), po.conf_games[:, :, None, :].reshape(B, -1, 2),
                 po.sb_teams[:, None, :]]
        allp = np.concatenate(pairs, axis=1).reshape(-1, 2)
        np.add.at(self.opp_counts, (allp[:, 0], allp[:, 1]), 1)
        np.add.at(self.opp_counts, (allp[:, 1], allp[:, 0]), 1)
        np.add.at(self.sb_opp_counts, (po.sb_teams[:, 0], po.sb_teams[:, 1]), 1)
        np.add.at(self.sb_opp_counts, (po.sb_teams[:, 1], po.sb_teams[:, 0]), 1)

        champ_mask = mr == 5
        np.add.at(self.champ_by_wins, (team[champ_mask], W[champ_mask]), 1)
        made = mr >= 1
        np.add.at(self.playoff_by_wins, (team[made], W[made]), 1)

        keys, counts = np.unique(bracket_keys(po), axis=0, return_counts=True)
        for k, c in zip(keys, counts):
            kb = k.tobytes()
            self.bracket_counts[kb] = self.bracket_counts.get(kb, 0) + int(c)
        self.slow_fraction_sum += float(br.slow.any(axis=1).sum())

    def merge(self, other: "SimSummary") -> None:
        self.n += other.n
        for name in ("wins_sum", "losses_sum", "ties_sum", "record_counts", "seed_counts", "round_counts",
                     "opp_counts", "sb_opp_counts", "champ_by_wins", "playoff_by_wins"):
            getattr(self, name).__iadd__(getattr(other, name))
        for k, c in other.bracket_counts.items():
            self.bracket_counts[k] = self.bracket_counts.get(k, 0) + c
        self.slow_fraction_sum += other.slow_fraction_sum

    # ------------------------------------------------------------------ derived
    def prob(self, counts: np.ndarray) -> np.ndarray:
        return counts / max(self.n, 1)

    def se(self, p: np.ndarray) -> np.ndarray:
        """Monte Carlo standard error of a simulated probability."""
        return np.sqrt(np.clip(p * (1 - p), 0, None) / max(self.n, 1))

    @property
    def reach(self) -> np.ndarray:
        """[32, 6] P(furthest round >= r)."""
        c = self.round_counts[:, ::-1].cumsum(axis=1)[:, ::-1]
        return c / max(self.n, 1)

    def most_common_bracket(self) -> tuple[np.ndarray, int]:
        k, c = max(self.bracket_counts.items(), key=lambda kv: kv[1])
        return np.frombuffer(k, dtype=np.uint8).astype(np.int64), c


def batch_plan(n_sims: int, batch_size: int) -> list[int]:
    sizes = [batch_size] * (n_sims // batch_size)
    if n_sims % batch_size:
        sizes.append(n_sims % batch_size)
    return sizes


_WORKER_STATE: dict = {}


def _to_payload(inputs: SimInputs) -> dict:
    """Plain dicts/arrays only, so worker processes never unpickle (possibly reloaded) classes."""
    from dataclasses import asdict

    return asdict(inputs)


def _from_payload(d: dict) -> SimInputs:
    d = dict(d)
    d["league"] = League(**d["league"])
    d["sched"] = Schedule(**d["sched"])
    d["score"] = ScoreModel(**d["score"])
    return SimInputs(**d)


def _worker_init(payload: dict, codes: np.ndarray) -> None:
    _WORKER_STATE["inputs"] = _from_payload(payload)
    _WORKER_STATE["codes"] = codes


def _worker_batch(size: int, child: np.random.SeedSequence) -> SimSummary:
    br = simulate_batch(_WORKER_STATE["inputs"], size, np.random.default_rng(child), _WORKER_STATE["codes"])
    part = SimSummary.empty()
    part.add(br)
    return part


class _NeutralMain:
    """Hide the parent's ``__main__`` while worker processes start.

    With the spawn start method each worker re-imports the parent's main module. Under
    ``streamlit run`` that is the dashboard script, which would execute the whole app in
    every worker. Workers only need functions from importable ``src`` modules.
    """

    def __enter__(self):
        import sys
        import types

        self._main = sys.modules.get("__main__")
        sys.modules["__main__"] = types.ModuleType("__main__")
        return self

    def __exit__(self, *exc):
        import sys

        sys.modules["__main__"] = self._main
        return False


def default_workers(n_sims: int) -> int:
    import os

    if n_sims < 50_000:
        return 1
    return max(1, min(8, (os.cpu_count() or 2) - 1))


def run_simulation(inputs: SimInputs, n_sims: int, seed: int | None = None, forced: dict[str, str] | None = None,
                   batch_size: int = DEFAULT_BATCH, progress=None, keep_samples: int = 50,
                   workers: int | None = None) -> SimSummary:
    """Run ``n_sims`` seasons in batches. ``progress(done, total)`` is called after each batch.

    Large runs are spread across processes. Batch ``i`` always uses seed child ``i``, so
    results do not depend on the number of workers.
    """
    t0 = time.perf_counter()
    codes = forced_array(inputs.sched, forced)
    sizes = batch_plan(n_sims, batch_size)
    children = np.random.SeedSequence(seed).spawn(len(sizes))
    summary = SimSummary.empty()
    summary.model_name = inputs.model_name
    summary.seed = seed
    workers = default_workers(n_sims) if workers is None else workers

    # the first batch runs here so sample seasons can be kept for inspection
    br = simulate_batch(inputs, sizes[0], np.random.default_rng(children[0]), codes)
    summary.add(br)
    for i in range(min(keep_samples, sizes[0])):
        summary.samples.append(extract_season(inputs, br, i))
    done = sizes[0]
    if progress:
        progress(done, n_sims)

    rest = list(zip(sizes[1:], children[1:]))
    if workers > 1 and len(rest) > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init,
                                 initargs=(_to_payload(inputs), codes)) as ex:
            with _NeutralMain():  # workers are spawned while tasks are submitted
                futures = {ex.submit(_worker_batch, size, child): size for size, child in rest}
            for fut in as_completed(futures):
                summary.merge(fut.result())
                done += futures[fut]
                if progress:
                    progress(done, n_sims)
    else:
        for size, child in rest:
            summary.add(simulate_batch(inputs, size, np.random.default_rng(child), codes))
            done += size
            if progress:
                progress(done, n_sims)
    summary.seconds = time.perf_counter() - t0
    return summary


def extract_season(inputs: SimInputs, br: BatchResult, i: int) -> dict:
    """Everything needed to show one simulated season."""
    po = br.playoffs
    return {
        "hp": br.hp[i].astype(np.int16),
        "ap": br.ap[i].astype(np.int16),
        "W": br.standings.W[i].copy(),
        "L": br.standings.L[i].copy(),
        "T": br.standings.T[i].copy(),
        "seeds": po.seeds[i].copy(),
        "wc_games": po.wc_games[i].copy(),
        "wc_win": po.wc_win[i].copy(),
        "div_games": po.div_games[i].copy(),
        "div_win": po.div_win[i].copy(),
        "conf_games": po.conf_games[i].copy(),
        "conf_win": po.conf_win[i].copy(),
        "champion": int(po.champion[i]),
    }
