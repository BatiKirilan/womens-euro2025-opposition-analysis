# womens-euro2025-opposition-analysis

Automated opposition reports for all 16 teams at the Women's Euro 2025, and a pass
decision-quality model built on StatsBomb 360 freeze frames.

**Interactive dashboard (EN/TR/IT):** https://batikirilan.github.io/womens-euro2025-opposition-analysis/

![A missed option: chosen pass vs the best option in the freeze frame](reports/figures/decision_moment.png)

## What it does

**1. Opposition report, one per team.** Pick an opponent and get what an analyst would hand
to the coaching staff before the match:

- *Where to hurt them* and *what to stop*: game-plan points generated from where the team
  ranks among the 16 (ball losses in their own third, completion under pressure, xG
  conceded from crosses, set pieces and counters, line height, main attacking channel,
  pressing intensity...).
- How they reach the final third (left / centre / right) and where they lose the ball in
  their own half.
- Where they concede chances, split into open play, set pieces and counter-attacks.
- A 25-metric team profile against the rest of the tournament.
- Key players: xG + xA, ball progressors, best and worst decision-makers.

**2. Pass decision quality.** At the moment of every open-play pass the 360 frame shows where
the visible players stand. Every visible teammate is an option, and each option is scored:

```
EV(option) = P(arrives) × V(ball there) − (1 − P(arrives)) × V_opponent(ball there)
```

- `P(arrives)` comes from a gradient-boosted completion model on 360 features: pressure on
  the passer, defenders near the passing lane, distance to the receiver's marker,
  defenders goal-side of the receiver.
- `V` is a possession-value surface: the chance that the possession ends in a goal, given
  where the team has the ball (trained on 437,000 events).
- The pass actually played is matched to the nearest teammate. Its **decision score** is
  `(EV chosen − mean EV) / (best EV − mean EV)`: 1 = best option, 0 = an average one.
- Raw scores favour centre-backs (options at the back differ little in value), so every
  pass is compared with passes from the same pitch zone under the same pressure. The
  correlation between a player's score and their average pitch position drops from −0.53
  to 0.09 after this adjustment.

![Top decision-makers](reports/figures/decision_ranking.png)

## Model checks

**Every report, team profile and player score describes Women's Euro 2025 matches only.**
Two earlier tournaments with 360 data (2023 Women's World Cup, Women's Euro 2022) are used
in the background, to train the models and as the reference for "expected" decisions. This
lets the completion model be tested on a tournament it has never seen.

| Check | Result |
|---|---|
| Completion model on an unseen tournament (all 20,127 Euro 2025 passes) | AUC **0.929** (distance-only baseline 0.775), Brier 0.082 |
| Training data | 61,589 passes with 360 frames from the 2023 Women's World Cup and Euro 2022 |
| Euro 2025 only, 5-fold cross-validation by match | AUC 0.925: the result does not depend on the older tournaments |
| Calibration | predicted and actual completion within 6 points in every decile; slightly pessimistic for risky passes (see the Method tab) |
| Player score reliability | split-half r = 0.39 (17 players with 120+ scored passes) |

Player scores from a single tournament are noisy: treat them as a way to pick clips for
video review, not a verdict.

## Pipeline

```
StatsBomb open data (JSON)
  -> oppo.data       download, flatten events and 360 frames -> Parquet, DuckDB views
  -> oppo.value      possession value surface
  -> oppo.decisions  360 features (vectorised joins), completion model, option EVs, scores
  -> oppo.team       team profiles and tournament ranks
  -> oppo.report     game-plan rules, player tables -> docs/data.json
  -> docs/           static dashboard (vanilla JS + SVG), EN/TR/IT
```

5.4 million player positions from 126 matches; the full build runs in about ten seconds
after the download.

```bash
uv venv && uv pip install -e ".[dev]" matplotlib
oppo download   # ~1 GB of JSON from the StatsBomb open-data repository
oppo build      # trains the models and writes docs/data.json
python scripts/make_figures.py
pytest
```

## Limits

- 360 frames only show players inside the broadcast camera view; options off screen are
  missing.
- Options are passes to a teammate's feet. Carries, shots and passes into space are not
  scored as alternatives.
- Failed passes are recorded where the ball was lost, not where it was aimed, which makes
  the completion model slightly optimistic for tightly marked receivers.
- One upstream 360 file (Women's Euro 2022, match 3845506) is corrupt and is skipped.

## Data

[StatsBomb Open Data](https://github.com/statsbomb/open-data): Women's Euro 2025, Women's
World Cup 2023 and Women's Euro 2022, events and 360 freeze frames. Used under the
StatsBomb open data licence.
