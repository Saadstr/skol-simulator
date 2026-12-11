# SKOL Simulator

*Quantifying Minnesota sports trauma since 1961.*

> Being a Vikings fan is a probability problem with emotional consequences. SKOL Simulator uses machine learning and Monte Carlo simulations to quantify those consequences.

SKOL Simulator is an NFL prediction platform. It predicts every remaining game with one of three
models (Elo, logistic regression, XGBoost) or their ensemble. It then plays out the rest of the season
up to 1,000,000 times, applying the official NFL tiebreaking procedures, the 14-team playoff format, and
divisional-round reseeding. The results are playoff, seeding and Super Bowl probabilities for all 32
teams. You can lock the outcome of any remaining game and see how every team's chances change. A
dedicated **Cope Mode** keeps simulating until Minnesota (or any team you pick) finally wins it all,
without touching a single probability. Teams that can no longer win the Super Bowl are marked
**Eliminated** in red throughout.

![Overview](assets/screenshots/overview.jpg)

![Projected bracket](assets/screenshots/bracket.jpg)

---

## Contents
- [Installation](#installation)
- [Usage](#usage)
- [Data sources](#data-sources)
- [Model methodology](#model-methodology)
- [Monte Carlo methodology](#monte-carlo-methodology)
- [Model evaluation results](#model-evaluation-results)
- [Simulation benchmarks](#simulation-benchmarks)
- [Testing and validation](#testing-and-validation)
- [Deployment](#deployment)
- [Known limitations](#known-limitations)
- [Future improvements](#future-improvements)
- [Disclaimer](#disclaimer)

## Installation

Requires Python 3.11 or newer.

```bash
pip install -r requirements.txt
streamlit run app.py
```

On first launch the app downloads nflverse data (about 25 seconds) into `data/cache/`. If no trained
models exist it trains them (about a minute) into `models/`. Later launches reuse both. To train
ahead of time:

```bash
python -m scripts.train          # tune, backtest, fit and save all models
python -m pytest -q              # run the test suite
python -m scripts.benchmark      # time 1k / 10k / 100k / 1M simulations
python -m scripts.update         # the daily pipeline: refresh, retrain, simulate, write artifacts
```

## Usage

The top menu has five main pages and a **Data** menu with the detailed pages. Model choice,
simulation count and random seed live under *Data > Settings* and apply everywhere; the defaults are
the model with the best out-of-sample log loss, 10,000 simulated seasons and seed 1961 (the same seed
and settings always reproduce the same results).

| Page | What it shows |
|---|---|
| **Overview** | Playoff, division and Super Bowl odds for every team in the AFC or NFC, plus the Super Bowl favorites. Teams that can no longer win the Super Bowl are shown in red with an *Eliminated* tag. |
| **Teams** | Any team (default: Minnesota): projected record, playoff/division/Super Bowl odds, remaining schedule with win chances, seed chances and the distribution of final win totals. |
| **What If** | Pick winners (or a tie) for any remaining games, or use *Win out / Lose out*, then compare the team's odds and seed before and after, and see the other teams most affected. Results are conditional probabilities. |
| **Bracket** | The most common complete simulated playoff bracket and its champion. |
| **Cope Mode** | Pick any team (default: Minnesota). *Simulate Until the Vikings Win* (or the Lions, Bears...), Cope Index, Championship Drought Counter, Emotional Damage Counter and a reality check. Disabled with an explanation for eliminated teams. |
| *Data > Projections* | Every probability for every team with 95% Monte Carlo error bars, filters, seed-by-seed conference pictures, division races and a 32×32 matchup heatmap. |
| *Data > Standings* | Actual standings by division. |
| *Data > Simulated Seasons* | The most common bracket (with how rare it is), a separately labelled favorite-in-every-game bracket, an inspector for individual simulated seasons, likely playoff opponents and title odds by final win total. |
| *Data > Elo Ratings* | Elo history for up to six teams and current ratings with starting QBs. |
| *Data > Model Performance* | Backtest log loss, Brier, ROC-AUC and accuracy, calibration and ROC curves, season-by-season results, feature importance, methodology and limitations. |
| *Data > Settings* | Model, simulation count, seed, data freshness and a refresh button. |

## Data sources

All data is free and public, from [nflverse](https://github.com/nflverse) via
[`nflreadpy`](https://github.com/nflverse/nflreadpy). No paid APIs, keys or LLM services are used.

| Dataset | Used for |
|---|---|
| Schedules and results, 1999 to the current season (regular season and playoffs) | standings, remaining games, Elo, rest days, site, listed starting QBs, historical playoff results |
| Weekly team stats (passing/rushing EPA, attempts, sacks, turnovers) | offensive and defensive efficiency, turnover margin |
| Weekly player stats (passers) | starting-quarterback rating |
| Team list | conferences and divisions |
| Closing moneylines (in the schedules) | **evaluation benchmark only**, never used for predictions |
| Super Bowl champions I-XXXIII and franchise founding seasons (`src/config.py`) | the drought counter only; these are fixed historical facts from before nflverse coverage starts in 1999 |

The current season is detected automatically (`nflreadpy.get_current_season()`, falling back to the
Thursday after Labor Day). Historical seasons are cached once. The current season is re-downloaded
when the cache is more than 6 hours old. If a download fails, the app shows a warning and uses the
last valid cached dataset. It never invents data: with no network and no cache, it stops with an
error. Relocated franchises (OAK→LV, SD→LAC, STL→LA) are mapped to their current abbreviations so
rating histories are continuous.

## Model methodology

Every model outputs **P(home team wins | the game is not tied)**. Ties are a separate model (below).

**Model A: Elo.** All franchises start at 1500 in 1999 and are updated after every completed game.
The home team gets a home-field bonus (not at neutral sites). A margin-of-victory multiplier
`ln(|MOV|+1) · 2.2 / (0.001·Δelo_winner + 2.2)` includes the autocorrelation correction, and ratings
regress toward 1500 between seasons. K, the home edge and the regression fraction were grid-searched
on **2002-2009 only**, giving K = 25, home edge = 60, regression = 50%. The evaluation seasons never
influenced them.

**Model B: logistic regression** (standardized features, L2). **Model C: XGBoost** (shallow boosted
trees). Both were tuned with season-based time-series cross-validation that trains on earlier seasons
and validates on each of 2012-2015, so no fold ever trains on the future. The chosen settings were
C = 1.0 for logistic regression and depth 1, 400 trees with learning rate 0.02 for XGBoost.

Features (home minus away unless noted):

| Feature | Definition |
|---|---|
| Elo difference | pregame ratings |
| Home field, rest difference, division game, playoff game | from the schedule |
| Points scored / allowed / differential | exponentially weighted, half-life 8 games, across seasons |
| Offensive EPA/play, defensive EPA/play allowed | EWM of EPA sums divided by EWM of plays |
| Passing EPA/dropback | team passing efficiency |
| Turnover margin | EWM takeaways minus giveaways |
| Last-5 win rate, season-to-date point differential per game | recent form |
| Starting QB rating | the listed starter's decayed (0.94/game), shrunk (150 pseudo-dropbacks at −0.05) EPA/dropback; for future games without a listed starter, the team's most recent starter |
| XGBoost extras | the raw home/away Elo, EPA and QB levels, games played, week |

**Leakage prevention.** A team's features are its state *after its last completed game strictly
before the game date* (`merge_asof(..., allow_exact_matches=False)`). Training rows and future games
use the same code path. Tests scramble a game's result, box score and QB stats along with every later
game, and assert that the game's features do not change. They also flip every outcome of a test
season and assert that the backtest predictions for that season do not change.

**Default model selection.** The default is the model with the lowest pooled out-of-sample **log loss**,
not the highest accuracy. That is currently logistic regression. The equal-weight ensemble was
evaluated and did not beat it, so it is selectable but not the default.

## Monte Carlo methodology

For every simulated season:

1. Completed games keep their real scores.
2. Every remaining game gets a tie / home win / away win outcome. The tie model gives
   `P(tie) = r · 4p(1−p) / E[4p(1−p)]`, where `r` is the observed regular-season tie rate since the
   2017 overtime change (9 ties in 2,577 games, 0.35%). Evenly matched games are slightly more likely
   to tie, while the league-wide rate is preserved. Then `P(home win) = (1 − P(tie)) · p`.
3. Forced (what-if) outcomes replace the sampled outcome in every season.
4. Scores are sampled to match the outcome, for the points-based tiebreakers. The margin is
   Normal(σ·Φ⁻¹(p), σ = 13.1), truncated to the winner's side; σ is estimated from recent seasons.
   The total is Normal(45.1, 13.8).
5. Standings, division/conference records, head-to-head, common games, strength of victory/schedule,
   points ranks and net points are computed for the whole batch at once with NumPy.
6. Divisions are ranked and conferences seeded with the **official NFL procedures**: the two-club and
   three-or-more-club division and wild-card procedures, the head-to-head sweep rule, the four-game
   minimum for common games, "one club per division" in wild-card ties, and restarting at step 1 when
   a step removes clubs. When no win-percentage tie affects a decision, the result is a plain
   vectorized sort. Otherwise the full procedure runs. A test checks that both paths agree.
7. Playoffs use the 7-team format: the #1 seed gets a bye, wild card games are 2v7, 3v6 and 4v5, and
   the #1 seed hosts the lowest remaining seed in the divisional round (reseeding). The higher seed
   hosts through the conference championships, and the Super Bowl is neutral. Postseason games cannot
   tie. Completed real playoff games are forced, so mid-playoff runs start from reality.

Simulations run in batches of 5,000. Large runs are spread over worker processes. Batch *i* always
uses child *i* of `SeedSequence(seed)`, so results are identical for any number of workers. Every
probability comes with a Monte Carlo standard error, `√(p(1−p)/n)`. Game probabilities and the
32×32 matchup matrices are computed once per model and cached, and so are simulation results (per
model, size, seed and scenario).

Team strength is held **fixed at today's value** for the remaining games ("cold" simulation), which is
standard for this kind of model but understates uncertainty a little (see limitations).

## Model evaluation results

Out-of-sample backtest, pooled over **2016-2025** (2,751 games). For each season, models are trained
only on 2010 through the previous season.

| Model | Log loss | Brier | ROC-AUC | Accuracy |
|---|---|---|---|---|
| Elo | 0.6361 | 0.2228 | 0.688 | 63.8% |
| **Logistic regression (default)** | **0.6264** | **0.2186** | **0.700** | **65.2%** |
| XGBoost | 0.6285 | 0.2193 | 0.697 | 64.9% |
| Ensemble (mean of all three) | 0.6268 | 0.2187 | 0.700 | 65.0% |
| *Betting market (reference only)* | *0.6086* | *0.2106* | *0.723* | *66.6%* |

Always picking the home team scores a log loss of about 0.69. The closing betting line is
better than every model here, which is expected because markets know about injuries, weather and
news. Lines are used only as a yardstick, since they don't exist for games weeks away.

**2026 season so far** (193 games, models trained through 2025): logistic regression 0.606, market
0.611, XGBoost 0.619, Elo 0.622. That is one partial season, so treat it as noise-level evidence,
not proof of beating the market. Calibration curves, ROC curves, season-by-season results and
feature importance are on the *Model Performance* page and in `models/evaluation.json`.

## Simulation benchmarks

Measured with `python -m scripts.benchmark` on a consumer laptop (11th-gen Intel Core, 8 logical
CPUs, Windows 11, Python 3.14). The live 2026 season had 78 regular-season games
remaining (week 14), and every run includes the full tiebreaker procedure and playoffs.

| Simulations | Mode | Time | Seasons / second |
|---|---|---|---|
| 1,000 | single process | 0.24 s | 4,251 |
| 10,000 | single process | 2.1 s | 4,732 |
| 100,000 | single process | 22.3 s | 4,485 |
| **100,000** | **7 processes** | **8.7 s** | **11,536** |
| 1,000,000 | 7 processes | 51.3 s | 19,498 |

About 99.7% of simulated seasons have at least one win-percentage tie that affects seeding, so
almost every season goes through the exact tiebreaker code rather than a shortcut. Correctness was
not traded for speed. Runs of 50,000 or more use worker processes automatically (CPU count − 1, up
to 8). Results are bit-for-bit identical to a single-process run with the same seed. Within the app,
100,000 simulations take about 9 seconds including worker start-up, and results are cached per
model, size, seed and scenario.

## Testing and validation

`python -m pytest -q` runs 40 tests: synthetic test leagues plus real nflverse data.

* **Standings and tiebreakers:** win/loss/tie math, division and conference percentages, head-to-head,
  strength of victory and schedule; two-club head-to-head; division record after a split series; the
  three-club division procedure; the wild-card sweep rule beating conference record; restarting at
  two-club head-to-head after a club is eliminated (built so that skipping the restart would give a
  different answer); one-club-per-division in wild-card ties; reproducible coin tosses; and the
  vectorized fast path matching the full procedure.
* **Historical cross-check:** for each season from **2020 to 2025**, our standings and tiebreakers are
  run on the real regular-season results. The resulting seeds must reproduce the real postseason: the
  same three wild card matchups per conference with the higher seed hosting (2v7, 3v6, 4v5), and the
  same #1 seed (the team that played in the divisional round without a wild card game). All 6 seasons
  match, with no coin tosses.
* **Simulation invariants:** exactly 14 playoff teams, 8 division winners (one per division), 8
  divisional-round teams, 4 conference finalists, 2 Super Bowl teams from different conferences, and
  exactly one champion in every season. Title probabilities sum to 100% and Super Bowl appearances to
  200%. Every probability is between 0 and 1. Forced outcomes (including forced ties) hold in every
  season, completed games are never changed, and simulated tie rates match the model. Results are
  identical for the same seed and for different worker counts.
* **Elimination:** the exact check matches a brute-force search over every outcome (including ties)
  of the last ten games in four test seasons, and catches teams a simpler rule misses. A test-built
  eliminated team has 0% playoff and title probability. Cope Mode
  stops at the configured limit for such a team. On live data, every provably eliminated team has
  0% in the simulation.
* **Cope Mode termination:** it stops at the *first* title (checked by replaying the batches) and
  reports `failures = sims − 1`.
* **Leakage:** see [Model methodology](#model-methodology).

nflseedR is an R package, so it isn't called directly. Instead, the historical test checks our seeding
against the real playoff matchups the NFL produced, which is the ground truth nflseedR is validated
against.

## Deployment

**Local:** `pip install -r requirements.txt && streamlit run app.py`

**Docker:**
```bash
docker build -t skol-simulator .
docker run -p 8501:8501 skol-simulator
```
The image downloads data and trains the models at build time when the network is available, so the
first page load is fast. If that fails it trains on first start instead.

**Railway:** connect the repository. `railway.json` builds the Dockerfile, the container listens on
Railway's `$PORT`, and the health check is `/_stcore/health`. A `Procfile` is included for
buildpack-style platforms.

**Streamlit Community Cloud:** point a new app at `app.py` and pick Python 3.11+. Theme settings come
from `.streamlit/config.toml`. The first visit downloads data and trains models (about 1-2 minutes),
and both are then cached for the life of the container. Community Cloud has limited CPU, so 1,000,000
simulations will be slow there.

**Automated updates:** `.github/workflows/daily-update.yml` runs daily at 11:00 UTC (and on demand).
It refreshes the nflverse data and fails if the refresh fails rather than publishing stale numbers.
It then recomputes Elo and features, retrains and re-evaluates the models, runs 100,000 simulations
with the default model, checks the probability invariants and runs the test suite. A job summary
lists the top contenders. The model bundle and predictions are uploaded as workflow artifacts, and
only the small files (`data/artifacts/projections.csv`, `projections.json`, `models/evaluation.json`)
are committed. On failure it posts a summary and opens or updates a `daily-update-failure` issue.
`.github/workflows/tests.yml` runs the tests on every push and pull request. No secrets are needed
(only the built-in `GITHUB_TOKEN`), and raw data and model binaries are git-ignored.

## Project structure

```
skol-simulator/
├── app.py                     Streamlit entry point (st.navigation)
├── pages/                     five main pages and six Data pages
├── ui/                        shared state, settings and caching (common.py) and Plotly charts (charts.py)
├── src/
│   ├── config.py              constants, paths, palette
│   ├── data_loader.py         nflverse download, caching, fallback, current standings
│   ├── feature_engineering.py leakage-free team states, QB ratings, feature assembly
│   ├── elo.py                 Elo ratings and tuning
│   ├── models.py              logistic regression, XGBoost, Elo wrapper, tie and score models
│   ├── evaluation.py          tuning, chronological backtest, metrics
│   ├── training.py            end-to-end training pipeline
│   ├── standings.py           league structure, vectorized standings
│   ├── elimination.py         exact mathematical elimination check
│   ├── tiebreakers.py         official NFL tiebreaking procedures and seeding
│   ├── playoffs.py            vectorized postseason with reseeding
│   ├── simulation.py          batched Monte Carlo engine and aggregation
│   ├── scenarios.py           forced outcomes and comparisons
│   ├── reports.py             tables and bracket reconstruction
│   ├── cope.py                Cope Mode logic
│   └── pipeline.py            glue between data, models and simulator
├── scripts/                   train.py, update.py, benchmark.py
├── tests/                     40 unit and integration tests
├── data/                      cache/ (git-ignored) and artifacts/ (daily projections)
├── models/                    evaluation.json (+ git-ignored model bundle)
├── assets/screenshots/
├── .github/workflows/         tests.yml, daily-update.yml
├── .streamlit/config.toml     dark purple and gold theme
├── Dockerfile, Procfile, railway.json, requirements.txt, LICENSE
```

## Known limitations

* **Cold simulation.** Team strength is fixed at today's value for every remaining game. It is not
  updated within a simulated season after simulated wins and losses, which makes outcomes slightly
  overconfident far ahead.
* **Injuries and roster news** only enter through the listed starting QB and recent performance.
  For future weeks without a listed starter, the most recent starter is assumed.
* **Net-touchdown tiebreaker:** touchdowns are not simulated, so a tie that survives every
  points-based step goes to the (seeded) coin toss. Simulated scores are a statistical model
  (truncated normal margin, normal total), not drive-level football.
* **Tiebreaker interpretation:** when a step removes clubs from a tie of three or more, the
  remaining clubs restart at step 1 (two-club procedure if two remain). This follows the rulebook
  notes and matches all six historical seasons tested, but exotic multi-team ties are not
  exhaustively verified against nflseedR.
* **Elimination** is mathematical, not simulated. A team is tagged *Eliminated* only when no
  combination of remaining results (wins, losses or ties) gets it into the playoffs even with every
  tiebreaker going its way (solved exactly with two small integer programs per team), or when it
  has been knocked out of the playoffs. Teams that are out only on tiebreakers are not tagged, and a
  team that never made it in the simulations but still has a path shows "≈0%" with no tag.
* **Drought counter** counts completed seasons since a team's last Super Bowl title or, with none,
  since the franchise began (as the spec defines it for Minnesota). Super Bowls before 1999 come
  from a small historical table, since nflverse data starts in 1999.
* **Week 18 rest:** nothing models teams resting starters after clinching.
* **Ties** are rare events. The tie model rests on 9 ties since 2017.
* The models were evaluated through the 2025 season. The 2026 numbers are a small, in-progress sample.

## Future improvements

* "Hot" simulation that updates Elo inside each simulated season.
* Injury-adjusted QB and roster values (e.g., from depth charts and injury reports in nflverse).
* A direct cross-check against nflseedR output for random scenarios via an R bridge.
* Simulated touchdowns for the net-touchdown tiebreaker.
* Strength-of-schedule-aware draft order projections.
* Stacking the models with a learned blender (the equal-weight ensemble did not beat logistic
  regression).

## Disclaimer

SKOL Simulator is for **educational and entertainment purposes only**. All probabilities are model
estimates from simulations, not guarantees. They are not betting advice. Cope Mode is a joke about
being a sports fan: the Cope Index and Emotional Damage Counter are humorous statistics, not
psychological measurements, and finding a simulated Vikings championship does not increase the
probability of one occurring in real life. Unfortunately. Not affiliated with the NFL or the
Minnesota Vikings. NFL data © its owners, provided by nflverse under their licenses.
