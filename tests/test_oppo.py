import numpy as np
import pandas as pd
import pytest

from oppo import data, decisions, report, value


def test_flatten_event_reads_pass_fields():
    e = {
        "id": "a", "index": 5, "period": 2, "timestamp": "00:01:02.500", "minute": 46,
        "second": 2, "type": {"name": "Pass"}, "possession": 3,
        "possession_team": {"name": "Spain"}, "play_pattern": {"name": "Regular Play"},
        "team": {"name": "Spain"}, "player": {"id": 9, "name": "A"},
        "location": [50, 40], "under_pressure": True,
        "pass": {"end_location": [70, 30], "outcome": {"name": "Incomplete"}, "cross": True,
                 "recipient": {"name": "B"}},
    }
    row = data.flatten_event(e, 1)
    assert (row["x"], row["end_x"], row["end_y"]) == (50.0, 70.0, 30.0)
    assert row["pass_outcome"] == "Incomplete" and row["pass_cross"] and row["under_pressure"]
    assert row["t"] == pytest.approx(62.5 + 10_000)


def test_lane_defender_and_marker_are_counted():
    # Pass from (50, 40) to (70, 40); one defender sits in the lane, one marks the target.
    f = decisions.option_features(50, 40, [70], [40], ox=[60, 71], oy=[40.5, 41])
    assert f.loc[0, "lane_opp_2"] == 1
    assert f.loc[0, "lane_min_dist"] == pytest.approx(0.5)
    assert f.loc[0, "marker_dist"] == pytest.approx(np.hypot(1, 1))
    assert f.loc[0, "length"] == pytest.approx(20)


def test_no_opponents_gives_open_defaults():
    f = decisions.option_features(30, 30, [40, 50], [30, 50], ox=[], oy=[])
    assert (f["lane_opp_4"] == 0).all() and (f["marker_dist"] == 30).all()


def test_score_decisions_scales_best_to_one():
    opts = pd.DataFrame({
        "event_id": ["e"] * 3, "match_id": 1, "team": "T", "player": "P", "player_id": 1,
        "minute": 10, "x": [50] * 3, "y": [40] * 3, "tx": [60, 70, 80], "ty": [40] * 3,
        "p_complete": [0.9, 0.8, 0.5], "value_if_complete": [0.01, 0.02, 0.05],
        "ev": [0.01, 0.02, 0.04], "chosen": [False, False, True], "completed": True,
        "under_pressure": False,
    })
    d = decisions.score_decisions(opts)
    assert len(d) == 1
    assert d.loc[0, "picked_best"] and d.loc[0, "score"] == pytest.approx(1.0)
    assert d.loc[0, "ev_gap"] == 0


def test_possession_target_ignores_earlier_shots():
    ev = pd.DataFrame({
        "match_id": 1, "possession": 1, "index": [1, 2, 3, 4],
        "type": ["Pass", "Shot", "Pass", "Carry"], "team": "T", "possession_team": "T",
        "x": [40.0, 100, 50, 55], "y": [40.0, 40, 40, 40], "shot_xg": [None, 0.3, None, None],
    })
    t = value.possession_targets(ev).set_index("index")["target"]
    assert t[1] == pytest.approx(0.3) and t[2] == pytest.approx(0.3)
    assert t[3] == 0 and t[4] == 0


def test_game_plan_flags_extremes():
    keys = ["own_third_losses", "pressured_completion", "goal_kick_short", "cross_xg_against",
            "sp_xg_against", "counter_xg_against", "def_height", "ppda", "crosses", "sp_xg_for",
            "counter_xg_for", "high_recoveries", "possession", "through_balls"]
    prof = pd.Series({k: 1.0 for k in keys} | {"final_third_left": 10, "final_third_centre": 5,
                                               "final_third_right": 5})
    rank = pd.Series({k: 8 for k in keys} | {"own_third_losses": 1, "possession": 16})
    plan = report.game_plan(prof, rank, 16)
    assert [p["rule"] for p in plan["exploit"]] == ["press_high"]
    assert {p["rule"] for p in plan["beware"]} == {"main_route", "low_block"}
