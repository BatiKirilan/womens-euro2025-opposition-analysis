"""Turn team profiles and decision scores into opposition reports.

`game_plan` writes the "how to beat them" points as rule ids plus numbers, so the dashboard
can phrase them in any language. `build_dashboard_data` collects everything the static
dashboard in docs/ needs into one JSON file.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import team as T

N_TOP = 4  # a rank this good (or this bad) among the teams counts as a trait


def _r(x, nd=2):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return round(float(x), nd)


def game_plan(profile: pd.Series, rank: pd.Series, n_teams: int) -> dict[str, list[dict]]:
    """Rule-based opposition points. rank: 1 = highest value of that metric."""
    low = n_teams - N_TOP + 1
    exploit, beware = [], []

    def add(lst, rule, metric, **extra):
        lst.append({"rule": rule, "metric": metric, "value": _r(profile[metric], 3),
                    "rank": int(rank[metric]), **extra})

    # Where they can be hurt.
    if rank["own_third_losses"] <= N_TOP:
        add(exploit, "press_high", "own_third_losses")
    if rank["pressured_completion"] >= low:
        add(exploit, "pressure_passer", "pressured_completion")
    if rank["goal_kick_short"] <= N_TOP and rank["own_third_losses"] <= n_teams // 2:
        add(exploit, "press_goal_kicks", "goal_kick_short")
    if rank["cross_xg_against"] <= N_TOP:
        add(exploit, "attack_crosses", "cross_xg_against")
    if rank["sp_xg_against"] <= N_TOP:
        add(exploit, "win_set_pieces", "sp_xg_against")
    if rank["counter_xg_against"] <= N_TOP:
        add(exploit, "counter_them", "counter_xg_against")
    if rank["def_height"] <= N_TOP:
        add(exploit, "ball_in_behind", "def_height")
    if rank["ppda"] <= N_TOP:  # many opponent passes per action = passive
        add(exploit, "keep_the_ball", "ppda")

    # What to stop.
    lanes = {k: profile[f"final_third_{k}"] for k in ("left", "centre", "right")}
    total = sum(lanes.values()) or 1
    main = max(lanes, key=lanes.get)
    if lanes[main] / total >= 0.38:
        beware.append({"rule": "main_route", "metric": f"final_third_{main}", "lane": main,
                       "value": _r(lanes[main] / total, 3), "rank": None})
    if rank["crosses"] <= N_TOP:
        add(beware, "crossing_team", "crosses")
    if rank["sp_xg_for"] <= N_TOP:
        add(beware, "set_piece_threat", "sp_xg_for")
    if rank["counter_xg_for"] <= N_TOP:
        add(beware, "counter_threat", "counter_xg_for")
    if rank["high_recoveries"] <= N_TOP:
        add(beware, "high_press", "high_recoveries")
    if rank["possession"] <= N_TOP:
        add(beware, "they_keep_ball", "possession")
    if rank["through_balls"] <= N_TOP:
        add(beware, "runs_in_behind", "through_balls")
    if rank["possession"] >= low:
        add(beware, "low_block", "possession")
    return {"exploit": exploit, "beware": beware}


def _progressive(p: pd.DataFrame) -> pd.Series:
    d0 = np.hypot(120 - p["x"], 40 - p["y"])
    d1 = np.hypot(120 - p["end_x"], 40 - p["end_y"])
    return (d1 <= 0.75 * d0) & (p["end_x"] >= 60)


def player_stats(ev: pd.DataFrame, decisions: pd.DataFrame) -> pd.DataFrame:
    shots = ev[ev["type"] == "Shot"]
    xg = shots.groupby(["team", "player"])["shot_xg"].sum()
    goals = shots[shots["shot_outcome"] == "Goal"].groupby(["team", "player"]).size()
    # xA: xG of the shot each key pass set up (same match and possession, the next shot).
    kp = ev[(ev["type"] == "Pass") & ev["pass_shot_assist"]]
    s = shots[["match_id", "possession", "index", "shot_xg"]].sort_values("index")
    kp = pd.merge_asof(kp.sort_values("index"), s.rename(columns={"index": "s_index"}),
                       left_on="index", right_on="s_index", by=["match_id", "possession"],
                       direction="forward", suffixes=("", "_shot"))
    xa = kp.groupby(["team", "player"])["shot_xg_shot"].sum()
    op = ev[(ev["type"] == "Pass") & ev["pass_type"].isna() & ev["pass_outcome"].isna()]
    prog = op[_progressive(op)].groupby(["team", "player"]).size()
    car = ev[(ev["type"] == "Carry") & ev["end_x"].notna()]
    prog_c = car[_progressive(car) & (np.hypot(car["end_x"] - car["x"], car["end_y"] - car["y"])
                                      >= 5)].groupby(["team", "player"]).size()
    pos = ev[ev["position"].notna()].groupby(["team", "player"])["position"].agg(
        lambda s: s.value_counts().index[0])
    t = pd.DataFrame({"xg": xg, "goals": goals, "xa": xa, "prog_passes": prog,
                      "prog_carries": prog_c}).fillna(0)
    dq = decisions.groupby(["team", "player"]).agg(dq_passes=("score_oe", "size"),
                                                   dq=("score_oe", "mean"))
    t = t.join(dq, how="outer").join(pos.rename("position"))
    t[["xg", "goals", "xa", "prog_passes", "prog_carries", "dq_passes"]] = t[
        ["xg", "goals", "xa", "prog_passes", "prog_carries", "dq_passes"]].fillna(0)
    return t.reset_index()


def decision_examples(options: pd.DataFrame, decisions: pd.DataFrame, frames: pd.DataFrame,
                      players: list[str], per_player: int = 3) -> list[dict]:
    """A few freeze frames per player: their best calls and the biggest missed options."""
    out = []
    d = decisions[decisions["player"].isin(players) & (decisions["n_options"] >= 5)]
    for player, g in d.groupby("player"):
        good = g[g["picked_best"] & (g["best_ev"] - g["mean_ev"] > 0.004)].nlargest(
            per_player, "chosen_ev")
        bad = g.nsmallest(per_player, "ev_gap")
        for kind, rows in (("good", good), ("missed", bad)):
            for _, r in rows.iterrows():
                o = options[options["event_id"] == r["event_id"]]
                f = frames[frames["event_id"] == r["event_id"]]
                out.append({
                    "player": player, "team": r["team"], "kind": kind,
                    "match_id": int(r["match_id"]), "minute": int(r["minute"]),
                    "passer": [_r(r["x"], 1), _r(r["y"], 1)],
                    "options": [[_r(a, 1), _r(b, 1), _r(p, 3), _r(e * 100, 2), bool(c)]
                                for a, b, p, e, c in zip(o["tx"], o["ty"], o["p_complete"],
                                                         o["ev"], o["chosen"], strict=True)],
                    "opponents": [[_r(a, 1), _r(b, 1)] for a, b in zip(
                        f.loc[~f["teammate"], "x"], f.loc[~f["teammate"], "y"], strict=True)],
                })
    return out


SHOT_KIND = {"open": 0, "set": 1, "counter": 2, "pen": 3}
LOSS_KIND = {"pass": 0, "dispossessed": 1, "miscontrol": 2}


def _shot_rows(sh: pd.DataFrame, opponent: pd.Series) -> list[list]:
    """[x, y, xG, goal, kind, player, minute, opponent, header] per shot."""
    kind = np.where(sh["shot_type"] == "Penalty", SHOT_KIND["pen"],
                    np.where(sh["set_piece"], SHOT_KIND["set"],
                             np.where(sh["counter"], SHOT_KIND["counter"], SHOT_KIND["open"])))
    return [[_r(x, 1), _r(y, 1), _r(xg, 3), int(g), int(k), pl, int(mi), o, int(b == "Head")]
            for x, y, xg, g, k, pl, mi, o, b in zip(
                sh["x"], sh["y"], sh["shot_xg"], sh["goal"], kind, sh["player"], sh["minute"],
                opponent, sh["shot_body_part"], strict=True)]


def _loss_rows(lo: pd.DataFrame, opp: dict) -> list[list]:
    """[x, y, player, minute, kind, opponent] per ball loss."""
    kind = lo["type"].map({"Dispossessed": LOSS_KIND["dispossessed"],
                           "Miscontrol": LOSS_KIND["miscontrol"]}).fillna(LOSS_KIND["pass"])
    return [[_r(x, 1), _r(y, 1), pl, int(mi), int(k), opp[(m, t)]]
            for x, y, pl, mi, k, m, t in zip(lo["x"], lo["y"], lo["player"], lo["minute"],
                                             kind, lo["match_id"], lo["team"], strict=True)]


def build_dashboard_data(ev: pd.DataFrame, matches: pd.DataFrame, options: pd.DataFrame,
                         decisions: pd.DataFrame, frames: pd.DataFrame, value_grid: np.ndarray,
                         model_info: dict, out: Path) -> dict:
    prof = T.team_profiles(ev, decisions)
    rk = T.ranks(prof).set_index("team")
    prof = prof.set_index("team")
    n = len(prof)
    forms = T.formations(ev)
    shots = T.shots_with_context(ev)
    ps = player_stats(ev, decisions)

    losses = ev[((ev["type"].isin(["Dispossessed", "Miscontrol"]))
                 | ((ev["type"] == "Pass") & ev["pass_outcome"].isin(["Incomplete", "Out"])
                    & ev["pass_type"].isna())) & (ev["x"] < 60)]

    opp = T._opponent_map(ev)
    teams = {}
    for t in prof.index:
        ms = matches[(matches["home"] == t) | (matches["away"] == t)].sort_values("date")
        res = []
        for _, m in ms.iterrows():
            home = m["home"] == t
            res.append({"date": m["date"], "stage": m["stage"],
                        "opponent": m["away"] if home else m["home"],
                        "gf": int(m["home_score"] if home else m["away_score"]),
                        "ga": int(m["away_score"] if home else m["home_score"])})
        sf = shots[shots["team"] == t]
        sa = shots[shots["against"] == t]
        pl = ps[ps["team"] == t].copy()
        pl["threat"] = pl["xg"] + pl["xa"]
        key = pl.nlargest(5, "threat")
        prog = pl.assign(p=pl["prog_passes"] + pl["prog_carries"]).nlargest(3, "p")
        dqp = pl[pl["dq_passes"] >= 60].sort_values("dq", ascending=False)
        lo = losses[losses["team"] == t]
        teams[t] = {
            "matches": res,
            "formation": forms[forms["team"] == t].head(2)[["formation", "matches"]].to_dict(
                "records"),
            "metrics": {k: _r(prof.loc[t, k], 3) for k in T.METRICS},
            "ranks": {k: int(rk.loc[t, k]) for k in T.METRICS},
            "plan": game_plan(prof.loc[t], rk.loc[t], n),
            "shots_for": _shot_rows(sf, sf["against"]),
            "shots_against": _shot_rows(sa, sa["team"]),
            "losses": _loss_rows(lo, opp),
            "key_players": [{"player": r.player, "position": r.position, "xg": _r(r.xg),
                             "xa": _r(r.xa), "goals": int(r.goals)}
                            for r in key.itertuples()],
            "progressors": [{"player": r.player, "passes": int(r.prog_passes),
                             "carries": int(r.prog_carries)} for r in prog.itertuples()],
            "decision_makers": [{"player": r.player, "dq": _r(r.dq * 100, 1),
                                 "passes": int(r.dq_passes)} for r in dqp.itertuples()],
        }

    from .decisions import player_table
    table = player_table(decisions, 80)
    examples = decision_examples(options, decisions, frames, table["player"].tolist())
    data = {
        "n_teams": n,
        "teams": teams,
        "decision_table": [{"team": r.team, "player": r.player, "passes": int(r.passes),
                            "score_oe": _r(r.score_oe * 100, 1),
                            "picked_best": _r(r.picked_best, 3), "top3": _r(r.top3, 3),
                            "completion": _r(r.completion, 3),
                            "under_pressure": _r(r.under_pressure, 3)}
                           for r in table.itertuples()],
        "examples": examples,
        "value_grid": [[_r(v * 100, 2) for v in row] for row in value_grid],
        "model": model_info,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    return data
