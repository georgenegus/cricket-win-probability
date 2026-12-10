# TheInsideEdge: Cricket Win Probability and Match Simulation

Ball-by-ball win probability, first-innings score projection and Monte Carlo match simulation
for six limited-overs formats (men's and women's T20, one-day and The Hundred), plus a three-way
(win / draw / loss) ball-by-ball model for men's Test matches. The models are trained on about
19,000 limited-overs matches and 6.9 million deliveries, plus 897 Tests and 1.7 million
deliveries, all from [Cricsheet](https://cricsheet.org). They are served through a Flask web app
that also prices live fixtures and paper-trades against Betfair Exchange prices.

![Match Explorer: ball-by-ball chase win probability for England v India, 4 July 2026](docs/img/app_explorer.png)

---

## Results

Every figure below is **out-of-fold**: each prediction comes from a model that never saw that
match. Folds are grouped by match, and every rating feature uses only matches played earlier.

| Format | Chase states scored | Win-probability Brier | Brier skill vs base rate | First-innings MAE |
|--------|--------------------:|----------------------:|-------------------------:|------------------:|
| Men's T20 | 1,134,246 | 0.128 | 0.49 | 16.8 runs |
| Men's one-day | 978,769 | 0.135 | 0.46 | 31.1 runs |
| Men's Hundred | 15,010 | 0.139 | 0.44 | 20.4 runs |
| Women's T20 | 333,408 | 0.106 | 0.57 | 15.1 runs |
| Women's one-day | 218,700 | 0.132 | 0.47 | 31.0 runs |
| Women's Hundred | 15,043 | 0.143 | 0.43 | 16.1 runs |

- **Brier skill** is 1 − (model Brier ÷ Brier of always predicting the chasing side's historical
  win rate). Zero means no better than the base rate.
- **Skill is front-loaded by easy states.** Late in a chase the result is often nearly settled.
  For men's T20 the Brier score is 0.163 in the powerplay, 0.122 in the middle overs and 0.080 at
  the death. The powerplay figure is the fairer test of the model.
- **The Hundred** has only about 160 matches per gender. Each Hundred model borrows T20 data of
  the same gender at train time (it is never scored). For the men's model this took the Brier score
  from 0.178 to 0.141, beating a reused T20 model (0.143).
- **First-innings MAE** is the error in the projected final total, averaged over states sampled
  across the innings. For men's T20 it falls from 24.4 runs in the powerplay to 7.3 at the death.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/calibration_dark.png">
  <img alt="Calibration of second-innings win probability for all six formats: predicted against actual chase win rate in ten buckets. T20 and one-day formats sit on the diagonal; the two Hundred formats wander by up to 19 points in the 20–40% buckets, where samples are small." src="docs/img/calibration_light.png">
</picture>

The predicted probabilities are well calibrated wherever there is enough data. The Hundred
panels are noisy because each covers only about 15,000 chase states.

The table shows the locked baselines. Scheduled refits of the men's T20 and women's one-day models
passed their gates and went live on 5 and 7 December. They score 0.127 and 0.127 on their larger,
current match sets, so the figures are not directly comparable with the locked ones.

### Test matches

Tests needed their own model: there are three outcomes, up to four innings in a variable order,
and the limiting resource is time rather than balls. The model predicts batting side wins / draw /
bowling side wins on every ball of all four innings, starting from a pre-match probability (team
Elo plus the recent draw rate). Every figure is out of fold, with nested calibration, on 897 men's
Tests from 2001 to 2026 (1,727,429 balls).

| Innings | Log-loss | Brier (3-way) | RPS | Log-loss of pre-match prior held constant |
|---|---:|---:|---:|---:|
| 1 | 0.900 | 0.535 | 0.183 | 0.929 |
| 2 | 0.798 | 0.474 | 0.159 | 0.926 |
| 3 | 0.646 | 0.378 | 0.127 | 0.918 |
| 4 | 0.556 | 0.326 | 0.112 | 0.938 |
| **All balls** | **0.762** | **0.451** | **0.153** | |

- **The in-play model gains on the prior in every innings,** from 4% in the first innings to 50%
  in the fourth (match-paired t from +4.0 to +21.7).
- **Time is estimated, not known.** Cricsheet records no days or sessions, so time remaining is
  inferred from overs bowled. Half of all draws in the corpus finished under 400 overs because of
  lost time, which this estimate cannot see. The app now logs ESPN's real day and session for live
  Tests so a later model can use them.
- **The draw is the weak class.** Draw rates have fallen from 26% (2005–09) to 8% (2025–26). The
  model is over-confident around a 65% draw chance and under-confident in near-certain draws.
- **Against Betfair** (2021–26), the pre-match model is level with the closing line on 197 Tests
  (log-loss 0.869 against 0.860, t +0.35). In play the market pulls ahead from the second innings,
  most clearly in the third. There is no evidence of a betting edge, and no Test bets are placed.
- The 2019+ holdout informed several design decisions, so the only untouched test is Tests played
  after the model was frozen on 24 November 2026.

The app has a Test Matches tab with ball-by-ball replay, a manual predictor and read-only live
tracking.

---

## How it works

```
Cricsheet ball-by-ball YAML
        │
        ▼
Feature engines (chronological, cached per format)
  • team Elo: dynamic K-factor, margin of victory, time decay
  • player Elo for batters and bowlers, aggregated into squad strength
  • phase Elo (powerplay / middle / death) and venue scoring rates with Bayesian shrinkage
        │
        ▼
Three XGBoost models per format
  • second-innings win-probability classifier (5 match-grouped folds + a final model)
  • first-innings total regressor
  • per-ball delivery-outcome model (extras gate, then runs or wicket)
        │
        ▼
Monte Carlo simulator: 10,000 simulated matches → score distributions,
match odds, over/under lines, top batter and bowler markets
        │
        ▼
Flask app: live ESPNcricinfo scores, pre-match pricing, Betfair odds scanner, paper-bet ledger
```

Women's cricket is modelled as separate formats, not as a gender flag. Men's and women's matches
never share a rating pool, a par score or a training set.

Tests follow the same shape with their own modules: a Test team Elo with draws and innings
margins, venue and player ratings, and a single three-class XGBoost model with per-class
calibration. They are kept apart from the six limited-overs formats, so Test work cannot change
those formats' models, caches or baselines.

### Guarding against leakage

Leakage is the easiest way for a sports model to look better than it is, so the pipeline is built
around preventing it:

- Every rating is recorded **before** the match it describes updates it.
- Cross-validation folds are grouped by match, so no two balls of the same match are split
  between training and test.
- Validation uses only the fold model that did not train on that match. A separate model trained
  on all data is used only for unseen matches.
- Three regression gates check every model against locked baselines after each change:
  `tests/regression_test.py` (win probability and first innings), `tests/sim_baseline_metrics.py`
  (the simulator) and `tests/tst_regression_test.py` (Tests). Scheduled retrains are promoted only
  if they pass.
- A calibration leak was found while building the Test model. The usual recipe fits each fold's
  calibrator on predictions from models that trained on that fold, so a match's own result can
  reach its "held-out" prediction. Tests use nested calibration instead. For the six
  limited-overs formats the leak was measured and does not flatter the locked scores.

---

## The Monte Carlo simulator

The simulator plays out matches one delivery at a time with the delivery-outcome model. It is
checked on 100 matches per format at 3,000 simulations each.

| Format | Innings-total MAE (gate) | Mean bias (gate) | 90% interval coverage (gate 70–95%) |
|--------|-------------------------:|-----------------:|--------------------------------:|
| Men's T20 | 27.5 (≤ 28.5) | −1.2 (± 8.0) | 86% |
| Men's one-day | 46.4 (≤ 52.8) | +12.7 (± 14.8) | 86% |
| Men's Hundred | 23.1 (≤ 24.5) | −3.4 (± 5.8) | 90% |
| Women's T20 | 22.9 (≤ 29.9) | +3.5 (± 8.4) | 89% |
| Women's one-day | 41.4 (≤ 50.0) | +11.2 (± 14.0) | 92% |
| Women's Hundred | 13.2 (≤ 17.4) | **−5.4 (± 4.9) ✗** | 91% |

Women's Hundred is the one open failure: it under-predicts innings totals by more than the gate
allows.

Simulated innings totals are hard to beat by much. For men's T20, predicting the historical median
every time gives an MAE of 29.2 runs; the simulator's 27.5 is a modest improvement. The original
target of 25.0 was dropped after the
[analysis](markdowns/win_predictor/t20_mae_gate_plan.md) showed that the best leakage-safe model on
the available data reaches only 26.3.

Pre-match, the simulator's win probability is only slightly better than the base rate. For men's
T20 its Brier score is 0.229 against 0.249 over 98 matches, a difference that is not statistically
significant.

![Monte Carlo panel: simulated score distribution, match markets and player props](docs/img/app_monte_carlo.png)

---

## Betting: from paper losses to a market-first approach

No real money has been used at any point. Every bet below is a paper bet against real Betfair
Exchange prices.

### Period 1: the model against the market (July–November 2026)

The first pre-match scanner logged bets wherever its win probability beat the Betfair price with
the margin removed, staked at quarter-Kelly. Its first 122 settled bets, to 28 August:

| | |
|---|---|
| Settled bets | 122 (45 won) |
| Return on stake | −28.7% |
| Flat-stake return | −28.5% (standard error 9.3 points) |
| Expected wins, model's probabilities | 75.8 |
| Expected wins, market's probabilities | 52.5 |
| Brier score on these bets, model vs market | 0.276 vs 0.206 |

The period closed on 15 November at 125 settled bets and −28.1%.

**The market was right and the model was not.** The loss is about three standard errors below
zero, so it is not bad luck. The model gave its selections a 62% chance on average; the market
gave them 43%, and they won 37% of the time. Bets with larger apparent edges did not win more
often.

The lesson is adverse selection. Filtering for disagreement with a liquid market selects the
matches where the model is most wrong. Many of the largest "edges" were associate-nation fixtures
(Hong Kong v Thailand, Jersey v UAE, Portugal v Israel), where ratings rest on few, isolated
matches. The period also had two bookkeeping flaws: stakes were sized from a fixed £1,000 rather
than the live bankroll, and returns ignored Betfair's 5% commission.

### What five seasons of exchange prices showed

The next step was to measure the model against the market directly. The Betfair historical
archive (July 2021 to November 2026, 232,234 market files) was indexed and linked to Cricsheet,
covering about 98% of eligible matches. Each match got a model prediction made only from earlier
matches, so the question could be tested on thousands of matches instead of waiting for paper
results.

- **Pre-match, the model adds nothing to the closing price.** On 7,125 linked matches the model's
  Brier score is 0.232 against the market's 0.208, and it is worse in every format. Blending the
  two does not beat the market alone on matches from 2025 (gain +0.0001, 95% interval −0.0001 to
  +0.0003).
- **The team-news rule breaks even at best.** Replayed on 1,268 eligible fixtures, the live
  pre-match rule returns +0.3% at flat stakes (−6.0% to +6.8%), and −3.0% on 2025–26 alone.
- **In play, the model does add something.** In men's T20 chases, a blend of the live exchange
  price and the ball-by-ball model beat the market. On 2025–26 matches, with the blend fitted on
  earlier seasons, a rule of at most three bets a match returned +16% (+8% to +24%) over 1,057
  bets after commission and a two-tick spread. The live blend's weight on the model is small
  (0.22, against 0.95 on the market), so the model adjusts the market price rather than
  replacing it.
  For women's T20 the fitted model weight was zero.

### Period 2: the first team-news bets (17–29 November 2026)

Period 2 introduced the rules below. It covered 17 eligible fixtures and placed 2 bets, one won
and one lost, for +£3.04 on £36.70 staked. Of the other 15 fixtures, 8 claimed an edge above the
10% cap, 6 had too many unrated players and 1 had no XI before the start. Two bets say nothing
about the model either way. The period was closed when live pricing was found not to be feeding
the model the inputs it was trained on (see [What didn't work](#what-didnt-work)).

### Period 3: how the bettors work now

Two paper books run continuously on a small cloud VM. It records Betfair and model prices every
minute and settles bets automatically.

**Pre-match, at team news** (rules from 17 November 2026; period 3 from 29 November):

- Only high-information fixtures: T20Is and ODIs between two Test nations, and the main franchise
  leagues (IPL, BBL, PSL, SA20, CPL, MLC, The Hundred and their women's equivalents).
- One decision per fixture, made the moment both XIs are announced, usually at the toss. The
  model is priced with those XIs, rated as in its training data: all eleven players on their
  latest rating, pulled toward the team's rating when they have played few matches.
- No confirmed XI means no bet. So do three or more players on a side with no batting or bowling
  rating at all.
- An edge window of 3–10%. Larger claimed edges are treated as model error, the lesson of
  Period 1.
- Quarter-Kelly of the book's current settled bankroll, with winnings net of 5% commission.
- Separate men's and women's books, each starting at £1,000, so each set of models has its own
  record.
- Every decision is logged, bet or not, with the model's probability with and without the XIs and
  the fair market price. The model can then be judged on every eligible fixture, not only on the
  ones it bet.

**In play, the market-plus-model blend** (from 19 November 2026, one book that carries on across
periods): men's T20 chases only, and since 10 December not India's Syed Mushtaq Ali Trophy
(recorded, not bet). Live ESPN ball-by-ball data goes through the same feature path as
training. A bet is placed when expected value at the best back price is at least 5% after
commission, at quarter-Kelly with a £100 cap and at most three bets a match, ten minutes apart.
Guards skip a ball when the market has moved since ESPN's last delivery, when the market is
suspended, or when rain has revised the target. Its record so far spans two fixes: until 28
November, incomplete ESPN rows were read as rain revisions and stopped betting early in several
chases, and on 29 November its player-rating inputs were corrected.

**Neither book has shown an edge.**

| Book (to 10 December 2026) | Fixtures | Bets | Return |
|---|---:|---:|---:|
| Pre-match, period 2 (closed) | 17 decided | 2 | +£3.04 (+8.3% on £36.70) |
| Pre-match, period 3 (from 29 November) | 9 decided | 0 | none yet |
| In-play blend, as it actually ran | 41 scored chases | 42 (2 void) | −£304.78 (−28.7% on £1,062.69 settled) |
| In-play blend, restated without the Mushtaq Ali | 23 scored chases | 30 (2 void) | +£27.24 (+3.3% on £814.17 settled) |

**The restated in-play record.** In the Syed Mushtaq Ali Trophy the book lost all 12 of its bets
(−£334.92), and over 18 matches the model's Brier score was 0.223 against the market's 0.149. On
10 December betting on it stopped, those 12 bets were removed from the ledger, and later stakes
were recalculated by the bettor's own rule as if they had never been placed. The choice was made
after seeing the results, so the restated line is not evidence of an edge, and the original is
kept beside it. Nine earlier Mushtaq Ali bets, priced on years-old ratings, had already been
removed on 20 November; with 8 won, 1 lost and £87.31 profit between them.

**Pre-match.** Period 3 has placed no bets in its first 11 days: 8 of its 9 decisions claimed an
edge above the 10% cap and the other had no XI. In the 6 capped fixtures that produced a result,
the side the model preferred lost every time. In lopsided matches the model stays much closer to
evens than the market does (South Africa v Bangladesh, three times: model 59–60%, market 83–86%).

**In play.** Without the Mushtaq Ali, the blend's Brier score over 23 chases is 0.099 against the
market's 0.102 (difference −0.0032, 95% interval −0.0072 to +0.0008). Over all 41 it is 0.1256
against 0.1224 (+0.0032, −0.0023 to +0.0089). Neither gap is significant. The 29 November rating
correction was checked as a cause of the losses by re-pricing 23 later chases with the previous
code, and it made no measurable difference.

ESPN's ball feed ran a median 35 seconds behind the exchange on the 22 events timed so far. The
in-play book is reviewed at about 50 matches (does the blend beat the market live?) and again at
about 400 bets (is the return positive at real prices?). Real stakes would need both, and a
separate decision.

---

## What didn't work

- **An early "go for launch" call on the simulator was withdrawn.** It rested on 30 matches; a
  100-match rerun showed two of four gates failing.
  ([write-up](markdowns/betting/model_evaluation_summary.md))
- **A feedback loop biased the one-day simulator.** The simulator fed its own running score back
  into the model as a feature, inflating totals. Damping it cut the bias from +18.2 to +12.7 runs.
  ([write-up](markdowns/win_predictor/mc_runrate_feedback_plan.md))
- **Two Hundred player-Elo changes were reverted.** Experience-graded K-factors and
  opponent-quality weighting, carried over from T20 and one-day work, were tried and reverted:
  The Hundred's 162-match corpus could not support them.
  ([write-up](markdowns/win_predictor/hnd_player_elo_revamp_plan.md))
- **Associate-nation players topped the player-Elo rankings,** above Kohli and Buttler. Each
  competition's ratings are centred on its own average, so dominating weak opposition looks the
  same as dominating the IPL. That is a structural defect that no rescaling can fix; a
  cross-competition bridge is in progress.
  ([write-up](markdowns/win_predictor/competition_tier_calibration_analysis.md))
- **Two feature caches were silently stale for a long time.** A cache with no manifest entry was trusted
  without a check. Found and fixed, and the baselines were re-locked.
- **The pre-match model never beat the market.** Five seasons of exchange prices showed that the
  closing line is better than the model in every format, and that the team-news strategy breaks
  even at best. The useful signal is in play, and only as a small adjustment to the market price.
- **Live pricing did not feed the model what it had learned from.** Until 29 November 2026, live
  prices picked each player's "latest" rating by sorting match IDs as text, which often returned
  an old one, and rated announced XIs differently from the training data. Replayed on past
  eligible matches, pre-match prices sat 1.7 to 5.3 points (average, by format) from those given
  trained-style ratings, and 0.3 to 1.7 points after the fix, with no measurable change in
  pre-match accuracy. On 500 past men's T20 chases the in-play model's Brier score moved from
  0.1341 to 0.1325, a borderline gain (95% interval for the change −0.0033 to +0.0000). The
  out-of-fold results above come from the training pipeline, not this live path. The Hundred's
  starting player ratings use the same text ordering and are still to be fixed.
- **Seeding Test debutants from their one-day ratings did not help.** It was tested on all 897
  Tests and dropped (match-paired t −0.95).
- **Two Test model designs could not be told apart.** A single three-class model beat two binary
  heads on random folds (t +2.17) but trailed slightly on later Tests (t −1.03). The three-class
  model was kept under a rule set before the run, and the other is saved as a fallback.

More write-ups are indexed in [docs/README.md](docs/README.md).

---

## How this was built

AI coding assistants wrote the vast majority of the implementation, whilst I set the direction
for the project. I also designed the validation gates and decided whether to ship or revert a
change.

---

## Running it

The match data and trained models are not in the repository: they are rebuilt from Cricsheet.
[docs/setup.md](docs/setup.md) has the full steps, including memory requirements.

```bash
py -m pip install -r requirements.txt
py scripts/import_and_retrain.py --full   # download all matches and train
py app.py                                  # http://127.0.0.1:5000
py tests/regression_test.py                # check against the locked baselines
py tests/tst_regression_test.py            # Test model gate (about 2.5 GB free memory)
```

## Repository layout

| Path | Contents |
|------|----------|
| `src/data_processing/` | Cricsheet import, parsing, per-format settings, game-state building |
| `src/features/` | Team, player, phase and venue rating engines |
| `src/models/` | Win-probability, first-innings and delivery-outcome models |
| `src/simulation/` | Monte Carlo match and innings simulator |
| `src/betting/` | Pre-match predictor, live scorecards, Betfair client, team-news scanner, odds recorder, in-play blend bettor, betting periods and ledger |
| `src/analysis/` | Historical odds alignment, batter win-probability added, research helpers |
| `src/*/tst_*.py` | Test match loader, rating engines, state builder and models |
| `app.py`, `src/web/`, `static/` | Flask API and single-page web UI |
| `tests/` | Regression gates, validation and experiment scripts |
| `scripts/` | Scheduled import and gated retrain, cloud deployment, research and fitting scripts |
| `docs/`, `markdowns/` | System guide, setup guide and selected build plans |

Built with Python 3.14, pandas, XGBoost, scikit-learn, Flask and Chart.js. Match data from
[Cricsheet](https://cricsheet.org), released under the Open Data Commons Attribution License.
