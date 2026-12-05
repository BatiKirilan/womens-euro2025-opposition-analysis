"""Possession value: how likely is a goal if this team has the ball here?

Target for every on-ball action = probability that the *current possession* ends in a goal,
1 - prod(1 - xG) over the team's later shots in that possession. A gradient-boosted
regressor on location features turns that into a smooth surface V(x, y).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

GOAL = np.array([120.0, 40.0])
ON_BALL = {"Pass", "Carry", "Ball Receipt*", "Dribble", "Shot"}


def location_features(x, y) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    dx, dy = GOAL[0] - x, np.abs(GOAL[1] - y)
    dist = np.hypot(dx, dy)
    # Angle subtended by the goal mouth (posts at y=36 and y=44).
    a1 = np.arctan2(44 - y, np.maximum(dx, 0.1))
    a2 = np.arctan2(36 - y, np.maximum(dx, 0.1))
    return np.column_stack([x, y, dy, dist, np.abs(a1 - a2)])


def possession_targets(events: pd.DataFrame) -> pd.DataFrame:
    """On-ball actions of the team in possession with their goal-probability target."""
    ev = events.sort_values(["match_id", "index"])
    shots = ev[(ev["type"] == "Shot") & (ev["team"] == ev["possession_team"])]
    rows = ev[ev["type"].isin(ON_BALL) & (ev["team"] == ev["possession_team"])
              & ev["x"].notna()
              # Kick-offs sit exactly on the centre spot and would leak a dip into V there.
              & ~((ev["x"] == 60) & (ev["y"] == 40))][["match_id", "possession", "index", "x", "y"]]
    # For each action: P(goal) from shots at or after it in the same possession.
    s = shots[["match_id", "possession", "index", "shot_xg"]]
    s = s.rename(columns={"index": "shot_index"})
    m = rows.merge(s, on=["match_id", "possession"], how="left")
    # Shots that came before this action don't count (but the action keeps its row).
    xg = m["shot_xg"].where(m["shot_index"] >= m["index"], 0).fillna(0)
    m["log_miss"] = np.log1p(-xg.clip(0, 0.99))
    g = m.groupby(["match_id", "possession", "index", "x", "y"], as_index=False)["log_miss"].sum()
    g["target"] = 1 - np.exp(g["log_miss"])
    return g.drop(columns="log_miss")


class PossessionValue:
    def __init__(self, random_state: int = 0):
        self.model = HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200,
            random_state=random_state,
        )

    def fit(self, events: pd.DataFrame) -> PossessionValue:
        t = possession_targets(events)
        self.model.fit(location_features(t["x"], t["y"]), t["target"])
        self.n_train_ = len(t)
        return self

    def __call__(self, x, y) -> np.ndarray:
        return np.clip(self.model.predict(location_features(x, y)), 0, 1)

    def grid(self, nx: int = 24, ny: int = 16) -> np.ndarray:
        """V on a coarse grid (rows = y, cols = x), for plotting and the dashboard."""
        xs = (np.arange(nx) + 0.5) * 120 / nx
        ys = (np.arange(ny) + 0.5) * 80 / ny
        gx, gy = np.meshgrid(xs, ys)
        return self(gx.ravel(), gy.ravel()).reshape(ny, nx)
