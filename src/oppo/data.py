"""StatsBomb open data: download, flatten and load into a DuckDB warehouse.

Raw JSON goes to data/raw/<competition>_<season>/, flat tables to data/tables/*.parquet
and data/warehouse.duckdb exposes them as views for SQL.

Pitch coordinates are StatsBomb's: x 0-120 towards the opponent goal, y 0-80.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import requests

BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
DATA = Path("data")


@dataclass(frozen=True)
class Competition:
    competition_id: int
    season_id: int
    label: str

    @property
    def key(self) -> str:
        return f"{self.competition_id}_{self.season_id}"


# The tournament we analyse.
EURO_2025 = Competition(53, 315, "Women's Euro 2025")
# Other women's tournaments with 360 data, used only to train the models.
TRAINING = [
    Competition(72, 107, "Women's World Cup 2023"),
    Competition(53, 106, "Women's Euro 2022"),
]
ALL = [EURO_2025, *TRAINING]


# --------------------------------------------------------------------- download


def _get_json(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(url, timeout=120)
    resp.raise_for_status()
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(resp.content)
    tmp.replace(dest)


def download(comp: Competition, data_dir: Path = DATA, workers: int = 8) -> list[int]:
    """Fetch matches, events, 360 frames and lineups; files already on disk are kept."""
    raw = data_dir / "raw" / comp.key
    _get_json(f"{BASE}/matches/{comp.competition_id}/{comp.season_id}.json", raw / "matches.json")
    matches = json.loads((raw / "matches.json").read_text())
    ids = [m["match_id"] for m in matches]
    jobs = [
        (f"{BASE}/{kind}/{mid}.json", raw / kind / f"{mid}.json")
        for mid in ids
        for kind in ("events", "three-sixty", "lineups")
    ]
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda job: _get_json(*job), jobs))
    return ids


# ---------------------------------------------------------------------- flatten


def _name(d: dict | None, key: str) -> str | None:
    v = d.get(key) if d else None
    return v.get("name") if isinstance(v, dict) else None


def _xy(v) -> tuple[float | None, float | None]:
    if isinstance(v, list) and len(v) >= 2:
        return float(v[0]), float(v[1])
    return None, None


def _seconds(ts: str) -> float:
    h, m, s = ts.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def flatten_event(e: dict, match_id: int) -> dict:
    """One StatsBomb event -> one flat row with the fields the analysis uses."""
    kind = e["type"]["name"]
    x, y = _xy(e.get("location"))
    detail = e.get("pass") or e.get("carry") or e.get("shot") or {}
    end_x, end_y = _xy(detail.get("end_location"))
    p = e.get("pass") or {}
    s = e.get("shot") or {}
    return {
        "match_id": match_id,
        "event_id": e["id"],
        "index": e["index"],
        "period": e["period"],
        "minute": e["minute"],
        "second": e["second"],
        "t": _seconds(e["timestamp"]) + (e["period"] - 1) * 10_000,  # sortable within a match
        "type": kind,
        "possession": e["possession"],
        "possession_team": e["possession_team"]["name"],
        "play_pattern": e["play_pattern"]["name"],
        "team": e["team"]["name"],
        "player": (e.get("player") or {}).get("name"),
        "player_id": (e.get("player") or {}).get("id"),
        "position": (e.get("position") or {}).get("name"),
        "x": x,
        "y": y,
        "end_x": end_x,
        "end_y": end_y,
        "duration": e.get("duration"),
        "under_pressure": bool(e.get("under_pressure", False)),
        "counterpress": bool(e.get("counterpress", False)),
        "out": bool(e.get("out", False)),
        # pass
        "pass_outcome": (p.get("outcome") or {}).get("name"),  # None = completed
        "pass_height": (p.get("height") or {}).get("name"),
        "pass_type": (p.get("type") or {}).get("name"),
        "pass_technique": (p.get("technique") or {}).get("name"),
        "pass_body_part": (p.get("body_part") or {}).get("name"),
        "pass_recipient": (p.get("recipient") or {}).get("name"),
        "pass_cross": bool(p.get("cross", False)),
        "pass_switch": bool(p.get("switch", False)),
        "pass_through_ball": bool(p.get("through_ball", False)),
        "pass_shot_assist": bool(p.get("shot_assist", False)),
        "pass_goal_assist": bool(p.get("goal_assist", False)),
        # shot
        "shot_xg": s.get("statsbomb_xg"),
        "shot_outcome": (s.get("outcome") or {}).get("name"),
        "shot_type": (s.get("type") or {}).get("name"),
        "shot_body_part": (s.get("body_part") or {}).get("name"),
        # other outcomes
        "duel_type": _name(e.get("duel"), "type") if e.get("duel") else None,
        "duel_outcome": _name(e.get("duel"), "outcome") if e.get("duel") else None,
        "gk_type": _name(e.get("goalkeeper"), "type") if e.get("goalkeeper") else None,
        "dribble_outcome": _name(e.get("dribble"), "outcome") if e.get("dribble") else None,
        "formation": (e.get("tactics") or {}).get("formation"),
    }


def flatten_frames(frames: list[dict], match_id: int) -> pd.DataFrame:
    """360 freeze frames -> one row per visible player per event."""
    rows = []
    for f in frames:
        for p in f["freeze_frame"]:
            rows.append(
                (
                    match_id,
                    f["event_uuid"],
                    bool(p["teammate"]),
                    bool(p["actor"]),
                    bool(p["keeper"]),
                    float(p["location"][0]),
                    float(p["location"][1]),
                )
            )
    return pd.DataFrame(
        rows, columns=["match_id", "event_id", "teammate", "actor", "keeper", "x", "y"]
    )


def flatten_visible_area(frames: list[dict], match_id: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "match_id": match_id,
            "event_id": [f["event_uuid"] for f in frames],
            "visible_area": [json.dumps(f.get("visible_area", [])) for f in frames],
        }
    )


def flatten_matches(matches: list[dict], comp: Competition) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "match_id": m["match_id"],
            "competition": comp.label,
            "date": m["match_date"],
            "stage": m["competition_stage"]["name"],
            "home": m["home_team"]["home_team_name"],
            "away": m["away_team"]["away_team_name"],
            "home_score": m["home_score"],
            "away_score": m["away_score"],
        }
        for m in matches
    )


# ------------------------------------------------------------------------ build


def build_tables(comps: list[Competition] = ALL, data_dir: Path = DATA) -> dict[str, int]:
    """Flatten every downloaded competition into parquet tables."""
    out = data_dir / "tables"
    out.mkdir(parents=True, exist_ok=True)
    matches, events, frames, areas = [], [], [], []
    for comp in comps:
        raw = data_dir / "raw" / comp.key
        ms = json.loads((raw / "matches.json").read_text())
        matches.append(flatten_matches(ms, comp))
        for m in ms:
            mid = m["match_id"]
            ev = json.loads((raw / "events" / f"{mid}.json").read_text())
            events.append(pd.DataFrame([flatten_event(e, mid) for e in ev]))
            try:
                fr = json.loads((raw / "three-sixty" / f"{mid}.json").read_text())
            except json.JSONDecodeError:
                # A few upstream 360 files are corrupt; keep the events, skip the frames.
                print(f"warning: {comp.label} match {mid}: unreadable 360 file, skipped")
                continue
            frames.append(flatten_frames(fr, mid))
            areas.append(flatten_visible_area(fr, mid))
    tables = {
        "matches": pd.concat(matches, ignore_index=True),
        "events": pd.concat(events, ignore_index=True),
        "frames": pd.concat(frames, ignore_index=True),
        "visible_areas": pd.concat(areas, ignore_index=True),
    }
    for name, df in tables.items():
        df.to_parquet(out / f"{name}.parquet", index=False)
    return {name: len(df) for name, df in tables.items()}


def warehouse(data_dir: Path = DATA):
    """DuckDB connection with every parquet table as a view."""
    import duckdb

    con = duckdb.connect(str(data_dir / "warehouse.duckdb"))
    for f in sorted((data_dir / "tables").glob("*.parquet")):
        con.execute(f"CREATE OR REPLACE VIEW {f.stem} AS SELECT * FROM read_parquet('{f}')")
    return con


def load(name: str, data_dir: Path = DATA) -> pd.DataFrame:
    return pd.read_parquet(data_dir / "tables" / f"{name}.parquet")
