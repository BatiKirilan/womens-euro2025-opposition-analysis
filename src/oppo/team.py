"""Team profiles for opposition analysis: how a team attacks, defends, presses and where it is
vulnerable. All figures are per match over the tournament, in the team's own attacking
direction (x 0 -> 120), penalty shoot-outs excluded.
"""

from __future__ import annotations

import pandas as pd

DEF_ACTIONS = {"Pressure", "Interception", "Ball Recovery", "Block", "Foul Committed", "Duel"}
SET_PIECE = {"From Corner", "From Free Kick", "From Throw In"}
LANES = [(-1, 18, "left"), (18, 62, "centre"), (62, 81, "right")]

# Short descriptions; the dashboard carries its own translated labels.
METRICS = {
    "possession": "Possession share",
    "passes_per_poss": "Passes per possession",
    "xg_for": "xG for",
    "shots_for": "Shots for",
    "xg_against": "xG against",
    "shots_against": "Shots against",
    "ppda": "Opponent passes per defensive action incl. pressures (lower = more pressing)",
    "def_height": "Average height of defensive actions (m from own goal)",
    "high_recoveries": "Ball recoveries in the attacking third",
    "counterpress": "Counter-pressures",
    "own_third_losses": "Ball losses in own third",
    "pressured_completion": "Pass completion under pressure",
    "goal_kick_short": "Goal kicks played short",
    "crosses": "Crosses",
    "through_balls": "Through balls",
    "box_entries": "Passes and carries into the box",
    "final_third_left": "Final-third entries down the left",
    "final_third_centre": "Final-third entries through the centre",
    "final_third_right": "Final-third entries down the right",
    "sp_xg_for": "Set-piece xG for",
    "sp_xg_against": "Set-piece xG against",
    "counter_xg_for": "Counter-attack xG for",
    "counter_xg_against": "Counter-attack xG against",
    "cross_xg_against": "xG conceded from crosses",
    "decision_score": "Pass decision score over expected (x100)",
}


def euro_events(events: pd.DataFrame, matches: pd.DataFrame, competition: str) -> pd.DataFrame:
    ids = matches.loc[matches["competition"] == competition, "match_id"]
    return events[events["match_id"].isin(ids) & (events["period"] <= 4)].copy()


def _lane(y) -> pd.Series:
    return pd.cut(pd.Series(y, dtype=float), [b[0] for b in LANES] + [81],
                  labels=[b[2] for b in LANES]).astype(str)


def _opponent_map(ev: pd.DataFrame) -> dict[tuple[int, str], str]:
    teams = ev.groupby("match_id")["team"].unique()
    out = {}
    for mid, ts in teams.items():
        a, b = ts[0], ts[1]
        out[(mid, a)], out[(mid, b)] = b, a
    return out


def shots_with_context(ev: pd.DataFrame) -> pd.DataFrame:
    """Shots with the team that conceded them and whether a cross created them."""
    opp = _opponent_map(ev)
    s = ev[ev["type"] == "Shot"].copy()
    s["against"] = [opp[(m, t)] for m, t in zip(s["match_id"], s["team"], strict=True)]
    crosses = ev[(ev["type"] == "Pass") & ev["pass_cross"] & ev["pass_shot_assist"]]
    key = set(zip(crosses["match_id"], crosses["possession"], strict=True))
    pairs = zip(s["match_id"], s["possession"], strict=True)
    s["from_cross"] = [k in key for k in pairs]
    s["set_piece"] = s["play_pattern"].isin(SET_PIECE) | s["shot_type"].isin(
        ["Free Kick", "Penalty"])
    s["counter"] = s["play_pattern"] == "From Counter"
    s["goal"] = s["shot_outcome"] == "Goal"
    return s


def team_profiles(ev: pd.DataFrame, decisions: pd.DataFrame | None = None) -> pd.DataFrame:
    opp = _opponent_map(ev)
    games = ev.groupby("team")["match_id"].nunique()
    teams = games.index
    out = pd.DataFrame(index=teams)
    pg = lambda s: (s.reindex(teams).fillna(0) / games)  # noqa: E731  per game

    passes = ev[ev["type"] == "Pass"]
    # Possession share by passes in each match, averaged over matches.
    per_match = passes.groupby(["match_id", "team"]).size()
    share = per_match / per_match.groupby(level=0).transform("sum")
    out["possession"] = share.groupby(level=1).mean()
    n_poss = ev[ev["team"] == ev["possession_team"]].groupby("team")[
        ["match_id", "possession"]].apply(lambda d: len(d.drop_duplicates()))
    out["passes_per_poss"] = passes.groupby("team").size() / n_poss

    shots = shots_with_context(ev)
    out["xg_for"] = pg(shots.groupby("team")["shot_xg"].sum())
    out["shots_for"] = pg(shots.groupby("team").size())
    out["xg_against"] = pg(shots.groupby("against")["shot_xg"].sum())
    out["shots_against"] = pg(shots.groupby("against").size())
    out["sp_xg_for"] = pg(shots[shots["set_piece"]].groupby("team")["shot_xg"].sum())
    out["sp_xg_against"] = pg(shots[shots["set_piece"]].groupby("against")["shot_xg"].sum())
    out["counter_xg_for"] = pg(shots[shots["counter"]].groupby("team")["shot_xg"].sum())
    out["counter_xg_against"] = pg(shots[shots["counter"]].groupby("against")["shot_xg"].sum())
    out["cross_xg_against"] = pg(shots[shots["from_cross"]].groupby("against")["shot_xg"].sum())

    # Pressing: PPDA = opponent passes in their first 60% / our defensive actions in that area.
    pairs = zip(passes["match_id"], passes["team"], strict=True)
    p = passes.assign(defending=[opp[k] for k in pairs])
    opp_build = p[p["x"] < 72].groupby("defending").size()
    d = ev[ev["type"].isin(DEF_ACTIONS) & ev["x"].notna()]
    d_high = d[d["x"] > 48].groupby("team").size()  # their first 60% = our last 60%
    out["ppda"] = (opp_build / d_high).reindex(teams)
    out["def_height"] = d.groupby("team")["x"].mean()
    rec = ev[ev["type"].isin(["Ball Recovery", "Interception"]) & (ev["x"] >= 80)]
    out["high_recoveries"] = pg(rec.groupby("team").size())
    out["counterpress"] = pg(ev[ev["counterpress"]].groupby("team").size())

    # Ball security.
    loss = ev[((ev["type"].isin(["Dispossessed", "Miscontrol"]))
               | ((ev["type"] == "Pass") & ev["pass_outcome"].isin(["Incomplete", "Out"])
                  & ev["pass_type"].isna()))
              & (ev["x"] < 40)]
    out["own_third_losses"] = pg(loss.groupby("team").size())
    op = passes[passes["pass_type"].isna() & passes["under_pressure"]]
    out["pressured_completion"] = op.groupby("team")["pass_outcome"].apply(
        lambda s: s.isna().mean())

    gk = passes[passes["pass_type"] == "Goal Kick"]
    out["goal_kick_short"] = gk.assign(short=gk["end_x"] < 40).groupby("team")["short"].mean()

    openp = passes[passes["pass_type"].isna()]
    out["crosses"] = pg(openp[openp["pass_cross"]].groupby("team").size())
    out["through_balls"] = pg(openp[openp["pass_through_ball"]].groupby("team").size())

    moves = ev[ev["type"].isin(["Pass", "Carry"]) & ev["end_x"].notna()
               & ~((ev["type"] == "Pass") & ev["pass_outcome"].notna())]
    in_box = (moves["end_x"] >= 102) & moves["end_y"].between(18, 62)
    was_out = ~((moves["x"] >= 102) & moves["y"].between(18, 62))
    out["box_entries"] = pg(moves[in_box & was_out].groupby("team").size())
    entry = moves[(moves["x"] < 80) & (moves["end_x"] >= 80)]
    lanes = entry.assign(lane=_lane(entry["end_y"]).to_numpy()).groupby(["team", "lane"]).size()
    for lane in ["left", "centre", "right"]:
        out[f"final_third_{lane}"] = pg(lanes.xs(lane, level="lane"))

    if decisions is not None:
        out["decision_score"] = decisions.groupby("team")["score_oe"].mean() * 100
    out["matches"] = games
    out.index.name = "team"
    return out.reset_index()


def ranks(profiles: pd.DataFrame) -> pd.DataFrame:
    """Rank of every metric among the tournament's teams (1 = highest value)."""
    r = profiles.set_index("team").drop(columns="matches")
    return r.rank(ascending=False, method="min").astype(int).reset_index()


def formations(ev: pd.DataFrame) -> pd.DataFrame:
    xi = ev[ev["type"] == "Starting XI"][["match_id", "team", "formation"]].dropna()
    xi["formation"] = xi["formation"].astype(int).astype(str).map(lambda s: "-".join(s))
    return xi.groupby(["team", "formation"]).size().rename("matches").reset_index().sort_values(
        ["team", "matches"], ascending=[True, False])
