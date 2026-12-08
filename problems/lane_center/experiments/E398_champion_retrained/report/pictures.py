"""The lane pictures of this report, drawn from the stored predictions of E398.retrain_s0 into media/: the delivered graph as lines with arrows for
the direction of travel, in the colours of the earlier reports (green up to 1 m from the truth, orange up to 2 m, red beyond; true lanes grey,
the own lane on a yellow band, true lanes with nothing within 2 m blue). The examples follow the written rule of chapter 6.

    python3 -m research py lane_center ../problems/lane_center/experiments/E398_champion_retrained/report/pictures.py        (WSL, from autoresearch/)
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from lane_center.evaluation import adapter as AD  # noqa: E402
from lane_center.training import bflc_paths as BP  # noqa: E402

RUN = "E398.retrain_s0"
GT, EGO_LANE, GOOD, NEAR, FAR, MISS, ARROW = "#b8b8b8", "#ffd23f", "#1a9a2a", "#f0a000", "#e02020", "#1f4fff", "#0b4d12"
HALF = 50.0


def resample(p, ds=0.25):
    p = np.asarray(p, float)[:, :2]
    if len(p) < 2:
        return p, 0.0
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if s[-1] < 1e-6:
        return p[:1], 0.0
    t = np.r_[np.arange(0, s[-1], ds), s[-1]]
    return np.c_[np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], float(s[-1])


def arrow(ax, at, tangent, color, size, z):
    t = tangent / max(np.linalg.norm(tangent), 1e-9)
    n = np.array([-t[1], t[0]])
    shape = [at + t * size * 0.62, at - t * size * 0.38 + n * size * 0.48, at - t * size * 0.12, at - t * size * 0.38 - n * size * 0.48]
    ax.add_patch(Polygon(shape, closed=True, facecolor=color, edgecolor="white", linewidth=0.7, zorder=z))


def panel(ax, frame, graph_lines):
    gts = [resample(p)[0] for p in frame.gt["pts"] if len(p) > 1]
    G = np.vstack(gts)
    lines = [(q, length) for q, length in (resample(l) for l in graph_lines) if len(q) > 1]
    P = np.vstack([q for q, _ in lines]) if lines else np.zeros((0, 2))
    tree_g = cKDTree(G)
    for piece in frame.lane()["pieces"]:                                  # the own lane (tier 1) on a yellow band
        q, own = np.asarray(piece["pts"], float), np.asarray(piece.get("tier", []), int) == 1
        if own.any():
            ax.plot(q[own, 0], q[own, 1], color=EGO_LANE, lw=13, alpha=0.5, solid_capstyle="round", zorder=0)
    ax.add_collection(LineCollection(gts, colors=GT, linewidths=6.0, capstyle="round", joinstyle="round", zorder=1))
    tree_p = cKDTree(P) if len(P) else None
    for g in gts:                                                         # true lanes with no delivered point within 2 m
        far = np.r_[False, tree_p.query(g)[0] > 2.0 if tree_p is not None else np.ones(len(g), bool), False]
        for a, b in zip(np.flatnonzero(~far[:-1] & far[1:]), np.flatnonzero(far[:-1] & ~far[1:])):
            if b - a > 3:
                ax.plot(g[a:b, 0], g[a:b, 1], color=MISS, lw=3.0, solid_capstyle="round", zorder=2)
    seg = {0: [], 1: [], 2: []}
    for q, _ in lines:
        d = tree_g.query((q[:-1] + q[1:]) / 2)[0]
        for i, c in enumerate(np.where(d <= 1.0, 0, np.where(d <= 2.0, 1, 2))):
            seg[int(c)].append(q[i:i + 2])
    for c, color in enumerate((GOOD, NEAR, FAR)):
        ax.add_collection(LineCollection(seg[c], colors=color, linewidths=2.4, capstyle="round", joinstyle="round", zorder=3 + c))
    placed = []                                                           # arrows along the travel direction, 13 m apart on a lane
    for q, length in sorted(lines, key=lambda x: -x[1]):
        if length < 4.0:
            continue
        for i in range(min(len(q) // 2, 14), len(q) - 2, 4):
            at = q[i]
            tangent = q[min(i + 8, len(q) - 1)] - q[max(i - 8, 0)]
            t = tangent / max(np.linalg.norm(tangent), 1e-9)
            same_lane = any(abs((at - o) @ t) < 13.0 and abs((at - o) @ np.array([-t[1], t[0]])) < 2.6 for o in placed)
            if same_lane or np.abs(at).max() > HALF - 2.5 or np.linalg.norm(at) < 5.0 or any(np.linalg.norm(at - o) < 3.5 for o in placed):
                continue
            d = tree_g.query(at)[0]
            arrow(ax, at, tangent, ARROW if d <= 1 else NEAR if d <= 2 else FAR, 3.0, 8)
            placed.append(at)
    ax.add_patch(Polygon([(0, 2.8), (-1.3, -2.0), (1.3, -2.0)], closed=True, facecolor="#111827", edgecolor="white", linewidth=1.0, zorder=10))
    ax.plot([-HALF + 5, -HALF + 15], [-HALF + 5, -HALF + 5], color="#374151", lw=2.5, solid_capstyle="butt", zorder=9)
    ax.text(-HALF + 10, -HALF + 6.5, "10 m", ha="center", va="bottom", fontsize=9, color="#374151", zorder=9)
    ax.set_xlim(-HALF, HALF)
    ax.set_ylim(-HALF, HALF)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#d1d5db")
    good = float(np.mean(tree_g.query(P)[0] <= 1.0)) if len(P) else 0.0
    covered = float(np.mean(tree_p.query(G)[0] <= 2.0)) if tree_p is not None else 0.0
    return good, covered


def legend_handles():
    return [Line2D([], [], color=GT, lw=7, label="true lane"), Line2D([], [], color=EGO_LANE, lw=11, alpha=0.5, label="own lane"),
            Line2D([], [], color=GOOD, lw=3, label="delivered, within 1 m"), Line2D([], [], color=NEAR, lw=3, label="delivered, 1 to 2 m off"),
            Line2D([], [], color=FAR, lw=3, label="delivered, over 2 m off"), Line2D([], [], color=MISS, lw=3, label="true lane missed (nothing within 2 m)"),
            Line2D([], [], color=ARROW, marker=">", ms=10, ls="none", label="direction of travel"), Line2D([], [], color="#111827", marker="^", ms=11, ls="none", label="own car")]


def main():
    result = json.load(open(os.path.join(HERE, "..", "runs", RUN, "result.json")))
    per = result["per_scene"]
    order = sorted(per, key=per.get)
    frames = AD.frames_of("val")
    by_scene = {}
    for f in frames:
        by_scene.setdefault(str(f.scene), []).append(f)
    sub = AD.LaneSubject(os.path.join(BP.RUNS, RUN), "val")
    QE = AD._qe()
    os.makedirs(os.path.join(HERE, "media"), exist_ok=True)
    picks = [("best", "Best scene", order[-1]), ("median", "Median scene", order[len(order) // 2]), ("worst", "Worst scene", order[0])]
    drawn = []
    for name, label, scene in picks:
        f = by_scene[scene][len(by_scene[scene]) // 2]
        graph, _ = QE.readout(sub.preds[f.token], 0.5, 0.5)
        lines = [np.asarray(p, float)[:, :2] for p in QE.to_raw(graph)["pts"] if len(p) > 1]
        drawn.append((label, scene, f, lines))
        fig, ax = plt.subplots(figsize=(7.0, 8.2), dpi=120)
        good, covered = panel(ax, f, lines)
        ax.set_title(f"{label} {scene}: delivered length within 1 m {good:.0%}, true lane length covered {covered:.0%}", fontsize=10, loc="left")
        fig.legend(handles=legend_handles(), loc="lower center", ncol=3, frameon=False, fontsize=8.5)
        fig.subplots_adjust(left=0.01, right=0.99, top=0.955, bottom=0.115)
        fig.savefig(os.path.join(HERE, "media", f"{name}.png"), facecolor="white")
        plt.close(fig)
        print(name, scene, len(by_scene[scene]) // 2, f"{good:.3f} {covered:.3f}")
    fig, axes = plt.subplots(2, 2, figsize=(12, 12.7), dpi=120)
    for ax, (label, scene, f, lines) in zip(axes.flat, drawn):
        good, covered = panel(ax, f, lines)
        ax.set_title(f"{label} ({scene})", fontsize=12.5, fontweight="bold", loc="left", pad=22)
        ax.text(0.0, 1.012, f"delivered length within 1 m: {good:.0%}   |   true lane length covered (2 m): {covered:.0%}", transform=ax.transAxes, fontsize=9.8, color="#4b5563", va="bottom")
    key = axes.flat[3]
    key.axis("off")
    key.legend(handles=legend_handles(), loc="center left", frameon=False, fontsize=13, handlelength=2.6, labelspacing=1.2)
    key.text(0.02, 0.93, "Champion, seed 0, VAL", transform=key.transAxes, fontsize=14, fontweight="bold")
    key.text(0.02, 0.88, "the graph exactly as scored, not smoothed", transform=key.transAxes, fontsize=11, color="#4b5563")
    fig.subplots_adjust(left=0.012, right=0.988, top=0.955, bottom=0.012, wspace=0.05, hspace=0.14)
    fig.savefig(os.path.join(HERE, "media", "overview.png"), facecolor="white")
    print("overview written")


if __name__ == "__main__":
    main()
