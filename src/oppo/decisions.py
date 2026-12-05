"""Pass decision quality from 360 freeze frames.

For every open-play pass we look at the freeze frame at the moment of the pass:

1. Every visible teammate is a passing option.
2. A completion model, trained on real passes, gives P(complete) for a ball played to each
   option from the passer's position, given where the opponents stand (pressure on the
   passer, defenders near the lane, the receiver's marker).
3. The option's expected value is
       EV = P * V(target) - (1 - P) * V_opp(target mirrored)
   with V the possession value surface: completing gives our team the ball there, a
   turnover gives the opponent the ball around the same spot.
4. The option actually chosen is the teammate nearest the pass end location.
5. Decision score of a pass = (EV chosen - mean EV of the options) / (best EV - mean EV):
   1 = picked the best option, 0 = an average option, below 0 = worse than average.
   Raw scores depend on where the pass is played (options near the box differ far more
   than options at the back), so each pass is compared with the average score of all
   passes from the same pitch zone and pressure state: the decision score over expected.

Limits: options are passes to feet (no carries, shots or passes into space), and a 360
frame only shows the players inside the broadcast camera view.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .value import PossessionValue

FEATURES = [
    "sx", "sy", "tx", "ty", "dx", "dy", "length",
    "opp_near_passer_3", "opp_near_passer_6",
    "marker_dist", "opp_near_target_5",
    "lane_min_dist", "lane_opp_2", "lane_opp_4",
    "opp_goalside_of_target",
]
MIN_TEAMMATES = 4          # frames with fewer visible teammates are skipped
MATCH_RADIUS = 8.0         # chosen option must be this close to the pass end location


def _segment_dist(px, py, ax, ay, bx, by):
    """Distance from points (px, py) to segments a->b, plus the projection fraction."""
    vx, vy = bx - ax, by - ay
    L2 = np.maximum(vx * vx + vy * vy, 1e-9)
    t = np.clip(((px - ax) * vx + (py - ay) * vy) / L2, 0, 1)
    cx, cy = ax + t * vx, ay + t * vy
    return np.hypot(px - cx, py - cy), t


def features(targets: pd.DataFrame, opponents: pd.DataFrame) -> pd.DataFrame:
    """Vectorised features for many candidate passes at once.

    targets:   one row per candidate pass: event_id, opt, sx, sy, tx, ty
    opponents: one row per visible opponent: event_id, ox, oy
    Returns targets with the FEATURES columns added (same row order).
    """
    t = targets.reset_index(drop=True).copy()
    t["_row"] = np.arange(len(t))
    t["dx"], t["dy"] = t["tx"] - t["sx"], t["ty"] - t["sy"]
    t["length"] = np.hypot(t["dx"], t["dy"])

    pair = t[["_row", "event_id", "sx", "sy", "tx", "ty"]].merge(opponents, on="event_id")
    d_target = np.hypot(pair["ox"] - pair["tx"], pair["oy"] - pair["ty"])
    lane, frac = _segment_dist(pair["ox"].to_numpy(), pair["oy"].to_numpy(),
                               pair["sx"].to_numpy(), pair["sy"].to_numpy(),
                               pair["tx"].to_numpy(), pair["ty"].to_numpy())
    # Ignore the passer's and the receiver's own markers when looking at the lane.
    lane = np.where((frac > 0.05) & (frac < 0.95), lane, 30.0)
    d_passer = np.hypot(pair["ox"] - pair["sx"], pair["oy"] - pair["sy"])
    pair = pair.assign(
        marker_dist=d_target, opp_near_target_5=d_target < 5,
        lane_min_dist=lane, lane_opp_2=lane < 2, lane_opp_4=lane < 4,
        opp_goalside_of_target=(pair["ox"] > pair["tx"]) & ((pair["oy"] - pair["ty"]).abs() < 10),
        opp_near_passer_3=d_passer < 3, opp_near_passer_6=d_passer < 6,
    )
    agg = pair.groupby("_row").agg(
        marker_dist=("marker_dist", "min"), opp_near_target_5=("opp_near_target_5", "sum"),
        lane_min_dist=("lane_min_dist", "min"), lane_opp_2=("lane_opp_2", "sum"),
        lane_opp_4=("lane_opp_4", "sum"),
        opp_goalside_of_target=("opp_goalside_of_target", "sum"),
        opp_near_passer_3=("opp_near_passer_3", "sum"),
        opp_near_passer_6=("opp_near_passer_6", "sum"),
    )
    t = t.join(agg, on="_row")
    for c in ["marker_dist", "lane_min_dist"]:
        t[c] = t[c].fillna(30.0).clip(upper=30.0)
    for c in ["opp_near_target_5", "lane_opp_2", "lane_opp_4", "opp_goalside_of_target",
              "opp_near_passer_3", "opp_near_passer_6"]:
        t[c] = t[c].fillna(0).astype(int)
    return t.drop(columns="_row")


def option_features(sx: float, sy: float, tx, ty, ox, oy) -> pd.DataFrame:
    """Features for passes from one passer to several targets (single-frame helper)."""
    tx = np.atleast_1d(np.asarray(tx, float))
    targets = pd.DataFrame({"event_id": "e", "opt": np.arange(len(tx)), "sx": float(sx),
                            "sy": float(sy), "tx": tx, "ty": np.atleast_1d(np.asarray(ty, float))})
    opponents = pd.DataFrame({"event_id": "e", "ox": np.asarray(ox, float),
                              "oy": np.asarray(oy, float)})
    return features(targets, opponents)[FEATURES]


def open_play_passes(events: pd.DataFrame) -> pd.DataFrame:
    """Open-play passes with start and end locations (set pieces excluded)."""
    p = events[(events["type"] == "Pass") & events["pass_type"].isna()
               & events["x"].notna() & events["end_x"].notna()]
    return p.assign(completed=p["pass_outcome"].isna())


def _opponents(frames: pd.DataFrame) -> pd.DataFrame:
    o = frames[~frames["teammate"]]
    return pd.DataFrame({"event_id": o["event_id"].to_numpy(), "ox": o["x"].to_numpy(),
                         "oy": o["y"].to_numpy()})


def training_rows(events: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    """Real passes (with a 360 frame) as (features, completed) rows for the completion model."""
    p = open_play_passes(events)
    p = p[p["event_id"].isin(set(frames["event_id"]))]
    targets = pd.DataFrame({"event_id": p["event_id"].to_numpy(), "opt": 0,
                            "sx": p["x"].to_numpy(), "sy": p["y"].to_numpy(),
                            "tx": p["end_x"].to_numpy(), "ty": p["end_y"].to_numpy(),
                            "completed": p["completed"].to_numpy(),
                            "match_id": p["match_id"].to_numpy()})
    return features(targets, _opponents(frames))


class CompletionModel:
    def __init__(self, random_state: int = 0):
        self.model = HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100,
            l2_regularization=1.0, random_state=random_state,
        )

    def fit(self, rows: pd.DataFrame) -> CompletionModel:
        self.model.fit(rows[FEATURES], rows["completed"])
        return self

    def predict(self, f: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(f[FEATURES])[:, 1]


def evaluate_options(events: pd.DataFrame, frames: pd.DataFrame,
                     completion: CompletionModel, value: PossessionValue) -> pd.DataFrame:
    """Score every visible option for every open-play pass; one row per option."""
    p = open_play_passes(events)
    cols = ["event_id", "match_id", "team", "player", "player_id", "minute", "x", "y",
            "end_x", "end_y", "completed", "under_pressure"]
    mates = frames[frames["teammate"] & ~frames["actor"]][["event_id", "x", "y"]]
    mates = mates.rename(columns={"x": "tx", "y": "ty"})
    n = mates.groupby("event_id")["tx"].transform("size")
    mates = mates[n >= MIN_TEAMMATES]
    o = p[cols].merge(mates, on="event_id")
    o["opt"] = o.groupby("event_id").cumcount()
    o = o.rename(columns={"x": "sx", "y": "sy"})
    o = features(o, _opponents(frames))
    o["p_complete"] = completion.predict(o)
    o["value_if_complete"] = value(o["tx"], o["ty"])
    loss = value(120 - o["tx"], 80 - o["ty"])
    o["ev"] = o["p_complete"] * o["value_if_complete"] - (1 - o["p_complete"]) * loss
    d_end = np.hypot(o["tx"] - o["end_x"], o["ty"] - o["end_y"])
    nearest = d_end.groupby(o["event_id"]).idxmin()
    o["chosen"] = o.index.isin(nearest) & (d_end <= MATCH_RADIUS)
    return o.rename(columns={"sx": "x", "sy": "y"})[
        ["event_id", "match_id", "team", "player", "player_id", "minute", "x", "y",
         "tx", "ty", "p_complete", "value_if_complete", "ev", "chosen", "completed",
         "under_pressure"]]


def pitch_zone(x, y) -> pd.Series:
    """Thirds by length x (wide left | centre | wide right) by width."""
    third = pd.cut(pd.Series(x, dtype=float), [-1, 40, 80, 121], labels=["def", "mid", "att"])
    lane = pd.cut(pd.Series(y, dtype=float), [-1, 18, 62, 81], labels=["L", "C", "R"])
    return third.astype(str) + "-" + lane.astype(str)


def score_decisions(options: pd.DataFrame) -> pd.DataFrame:
    """One row per pass: the chosen option against the options the passer had."""
    o = options.copy()
    g = o.groupby("event_id")["ev"]
    o["best_ev"] = g.transform("max")
    o["mean_ev"] = g.transform("mean")
    o["n_options"] = g.transform("size")
    o["rank"] = g.rank(ascending=False, method="first")
    c = o[o["chosen"]].copy()
    c["picked_best"] = c["rank"] == 1
    c["top3"] = c["rank"] <= 3
    c["ev_gap"] = c["ev"] - c["best_ev"]
    spread = (c["best_ev"] - c["mean_ev"]).clip(lower=1e-4)
    c["score"] = ((c["ev"] - c["mean_ev"]) / spread).clip(-3, 1)
    c["zone"] = pitch_zone(c["x"].to_numpy(), c["y"].to_numpy()).to_numpy()
    expected = c.groupby(["zone", "under_pressure"])["score"].transform("mean")
    c["score_oe"] = c["score"] - expected
    return c.drop(columns=["chosen", "tx", "ty"]).rename(
        columns={"ev": "chosen_ev", "p_complete": "chosen_p", "value_if_complete": "chosen_value"}
    ).reset_index(drop=True)


def player_table(decisions: pd.DataFrame, min_passes: int = 80) -> pd.DataFrame:
    """Per-player decision quality, best first (score_oe: + is better than expected)."""
    t = decisions.groupby(["team", "player"]).agg(
        passes=("event_id", "size"),
        score_oe=("score_oe", "mean"),
        score=("score", "mean"),
        picked_best=("picked_best", "mean"),
        top3=("top3", "mean"),
        completion=("completed", "mean"),
        under_pressure=("under_pressure", "mean"),
        avg_x=("x", "mean"),
    ).reset_index()
    t = t[t["passes"] >= min_passes]
    return t.sort_values("score_oe", ascending=False).reset_index(drop=True)
