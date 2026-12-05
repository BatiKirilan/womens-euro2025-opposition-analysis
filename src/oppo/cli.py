"""Command line: `oppo all` runs the whole pipeline from download to dashboard data."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

from . import data, decisions, report, team, value

DOCS = Path("docs")


def _log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def cmd_download(_args) -> None:
    for comp in data.ALL:
        print(comp.label, len(data.download(comp)), "matches")
    print(data.build_tables())


def cmd_build(_args) -> None:
    t0 = time.time()
    ev, fr, m = data.load("events"), data.load("frames"), data.load("matches")
    target = data.EURO_2025.label
    euro_ids = set(m.loc[m["competition"] == target, "match_id"])

    # 1. Pass completion model: trained on the other tournaments, tested on Euro 2025.
    rows = decisions.training_rows(ev, fr)
    train, test = rows[~rows["match_id"].isin(euro_ids)], rows[rows["match_id"].isin(euro_ids)]
    cm = decisions.CompletionModel().fit(train)
    p = cm.predict(test)
    base_cols = ["length", "sx", "tx"]
    base = LogisticRegression(max_iter=1000).fit(train[base_cols], train["completed"])
    info = {
        "train_passes": int(len(train)), "test_passes": int(len(test)),
        "auc": round(roc_auc_score(test["completed"], p), 3),
        "brier": round(brier_score_loss(test["completed"], p), 4),
        "baseline_auc": round(roc_auc_score(
            test["completed"], base.predict_proba(test[base_cols])[:, 1]), 3),
    }
    bins = pd.qcut(p, 10, duplicates="drop")
    cal = pd.DataFrame({"pred": p, "obs": test["completed"].to_numpy()}).groupby(
        bins, observed=True).mean()
    info["calibration"] = [[round(a, 3), round(b, 3)] for a, b in cal.to_numpy()]
    _log(f"completion model: AUC {info['auc']} (baseline {info['baseline_auc']})", t0)

    # 2. Possession value surface (all tournaments).
    v = value.PossessionValue().fit(ev)
    _log("possession value fitted", t0)

    # 3. Every option of every pass; decision scores use all tournaments as the baseline.
    opts = decisions.evaluate_options(ev, fr, cm, v)
    dec = decisions.score_decisions(opts)
    e_opts = opts[opts["match_id"].isin(euro_ids)]
    e_dec = dec[dec["match_id"].isin(euro_ids)].reset_index(drop=True)
    _log(f"{len(e_dec)} Euro 2025 pass decisions scored", t0)

    # Split-half reliability of the player score (odd vs even passes).
    h = e_dec.assign(half=np.arange(len(e_dec)) % 2)
    s = h.groupby(["player", "half"])["score_oe"].mean().unstack()
    enough = h.groupby("player").size() >= 120
    info["split_half_r"] = round(float(s[enough].corr().iloc[0, 1]), 2)
    info["split_half_players"] = int(enough.sum())
    info["euro_passes_scored"] = int(len(e_dec))

    e_ev = team.euro_events(ev, m, target)
    e_fr = fr[fr["match_id"].isin(euro_ids)]
    e_m = m[m["competition"] == target]
    out = report.build_dashboard_data(e_ev, e_m, e_opts, e_dec, e_fr, v.grid(), info,
                                      DOCS / "data.json")
    _log(f"docs/data.json written ({len(out['teams'])} teams)", t0)
    print(json.dumps({k: v for k, v in info.items() if k != "calibration"}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(prog="oppo", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download", help="download StatsBomb data and build tables").set_defaults(
        fn=cmd_download)
    sub.add_parser("build", help="train models and write docs/data.json").set_defaults(
        fn=cmd_build)
    sub.add_parser("all", help="download + build").set_defaults(
        fn=lambda a: (cmd_download(a), cmd_build(a)))
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
