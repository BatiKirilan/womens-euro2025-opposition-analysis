"""Static figures for the README, drawn from docs/data.json."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Arc, Circle, Rectangle

OUT = Path("reports/figures")
INK, OPP, LINE = "#0b0b0b", "#eb6834", "#9d9c97"
EV = LinearSegmentedColormap.from_list("ev", ["#dbe7f6", "#0d4fa3"])


def pitch(ax, x0=0, x1=120, y0=0, y1=80):
    kw = dict(fill=False, ec=LINE, lw=1)
    ax.add_patch(Rectangle((0, 0), 120, 80, **kw))
    ax.plot([60, 60], [0, 80], color=LINE, lw=1)
    ax.add_patch(Circle((60, 40), 10, **kw))
    for bx, s in [(0, 1), (120, -1)]:
        ax.add_patch(Rectangle((min(bx, bx + s * 18), 18), 18, 44, **kw))
        ax.add_patch(Rectangle((min(bx, bx + s * 6), 30), 6, 20, **kw))
    ax.add_patch(Arc((108, 40), 20, 20, theta1=127, theta2=233, ec=LINE, lw=1))
    ax.set_xlim(x0 - 1, x1 + 1)
    ax.set_ylim(y1 + 1, y0 - 1)  # StatsBomb y grows downwards
    ax.set_aspect("equal")
    ax.axis("off")


def pick_example(d):
    """A clear missed option: safe-ish best option, big value gap, top-10 decision-maker."""
    top = {r["player"] for r in d["decision_table"][:10]}
    best_ex, best_gap = None, -1
    for e in d["examples"]:
        if e["kind"] != "missed" or e["player"] not in top:
            continue
        evs = [o[3] for o in e["options"]]
        b = e["options"][evs.index(max(evs))]
        c = next(o for o in e["options"] if o[4])
        if b[2] >= 0.6 and b[3] - c[3] > best_gap:
            best_ex, best_gap = e, b[3] - c[3]
    return best_ex


def decision_moment(ex):
    player = ex["player"]
    evs = [o[3] for o in ex["options"]]
    lo, hi = min(evs), max(evs)
    best = evs.index(hi)
    chosen = next(k for k, o in enumerate(ex["options"]) if o[4])
    pts = [ex["passer"], *[o[:2] for o in ex["options"]], *ex["opponents"]]
    xs, ys = [q[0] for q in pts], [q[1] for q in pts]
    w = min(120, max(54, max(xs) - min(xs) + 16))
    h = min(80, max(36, max(ys) - min(ys) + 12, w / 1.5))
    w = min(120, max(w, h * 1.5))
    x0 = min(max((max(xs) + min(xs)) / 2 - w / 2, 0), 120 - w)
    y0 = min(max((max(ys) + min(ys)) / 2 - h / 2, 0), 80 - h)
    x1, y1 = x0 + w, y0 + h
    fig, ax = plt.subplots(figsize=(8, 8 * h / w + 0.8), dpi=150)
    pitch(ax, x0, x1, y0, y1)
    px, py = ex["passer"]
    c, b = ex["options"][chosen], ex["options"][best]
    ax.annotate("", (c[0], c[1]), (px, py), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6))
    if best != chosen:
        ax.plot([px, b[0]], [py, b[1]], ls="--", color=INK, lw=1.2)
    for x, y in ex["opponents"]:
        ax.scatter(x, y, s=90, color=OPP, ec="white", lw=1, zorder=3)
    for k, o in enumerate(ex["options"]):
        f = (o[3] - lo) / (hi - lo) if hi > lo else 1
        ax.scatter(o[0], o[1], s=150, color=EV(f), ec="white", lw=1, zorder=4)
        ax.text(o[0], o[1] + 3.4, f"{o[2]:.0%}", ha="center", fontsize=8, color="#52514e")
        if k == chosen:
            ax.scatter(o[0], o[1], s=420, facecolor="none", ec=INK, lw=1.4, zorder=5)
        if k == best:
            ax.scatter(o[0], o[1] - 3.2, marker="*", s=180, color=INK, zorder=6)
    ax.scatter(px, py, s=150, color=INK, ec="white", lw=1, zorder=6)
    team = ex["team"].replace(" Women's", "")
    ax.set_title(f"{player} ({team}), {ex['minute']}': chosen pass (ring) vs best option (star)\n"
                 "teammates coloured by expected value, % = chance the pass arrives",
                 fontsize=10, loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "decision_moment.png", bbox_inches="tight")
    plt.close(fig)


def decision_ranking(d, n=10):
    rows = d["decision_table"]
    top = rows[:n]
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    names = [f"{r['player']} ({r['team'].replace(' Women' + chr(39) + 's', '').replace('WNT ', '')})"
             for r in top]
    ax.barh(range(n)[::-1], [r["score_oe"] for r in top], color="#2a78d6", height=0.6)
    ax.set_yticks(range(n)[::-1], names, fontsize=9)
    ax.set_xlabel("Pass decision score over expected (x100)", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Women's Euro 2025: best pass decision-makers (min. 80 scored passes)",
                 fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "decision_ranking.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    d = json.loads(Path("docs/data.json").read_text())
    decision_moment(pick_example(d))
    decision_ranking(d)
    print(sorted(p.name for p in OUT.glob("*.png")))
