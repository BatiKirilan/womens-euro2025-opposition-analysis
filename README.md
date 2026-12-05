# Women's Euro 2025: opposition analysis

Automated pre-match opposition reports for all 16 teams, plus a model that scores every
pass decision using StatsBomb 360 freeze frames.

### [▶ Open the interactive dashboard](https://batikirilan.github.io/womens-euro2025-opposition-analysis/) · English, Türkçe, Italiano

<table>
  <tr>
    <td width="50%"><img src="reports/figures/decision_moment.png" alt="Chosen pass versus the best option in a freeze frame"></td>
    <td width="50%"><img src="reports/figures/decision_ranking.png" alt="Best pass decision-makers at the tournament"></td>
  </tr>
</table>

## What's inside

**Opposition report.** Pick an opponent and get what an analyst hands the coaching staff:
where to hurt them and what to stop (generated from their rank among the 16 teams), how
they reach the final third, where they lose the ball, where they concede chances, a
25-metric profile and their key players.

**Pass decision quality.** At every open-play pass, each visible teammate is an option:

```
value of an option = P(pass arrives) × value of the ball there − P(lost) × value for the opponent
```

`P(pass arrives)` comes from a model on 360 features (pressure on the passer, defenders in
the lane, the receiver's marker). The decision score compares the pass played with the best
option, against passes from the same zone under the same pressure.

## Results

| Check | Result |
|---|---|
| Pass model on an unseen tournament (20,127 Euro 2025 passes) | AUC **0.929**, distance-only baseline 0.775 |
| Same model trained on Euro 2025 only (5-fold by match) | AUC 0.925 |
| Player score reliability (split-half) | r = 0.39: one tournament is a small sample, use it to pick clips for video review |

Reports and scores cover Euro 2025 only. The 2023 Women's World Cup and Euro 2022 are used
in the background to train the models.

## Run it

```bash
uv venv && uv pip install -e ".[dev]" matplotlib
oppo download && oppo build   # StatsBomb data -> Parquet/DuckDB -> models -> docs/data.json
pytest
```

Code: `src/oppo` (data pipeline, possession value, decision model, team profiles, report
rules). Dashboard: `docs/` (vanilla JS + SVG).

**Limits:** 360 frames only show players in the camera view; options are passes to feet
(no carries or passes into space); failed passes are logged where the ball was lost.

Data: [StatsBomb Open Data](https://github.com/statsbomb/open-data).
