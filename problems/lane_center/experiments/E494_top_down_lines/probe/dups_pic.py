"""E494, "fix the duplicates": the frames where the line read-out has the most duplicate points more than the tracer graph, drawn: top row the lines, bottom row the
tracer graph, the ground truth grey, a piece one colour, its duplicate points (`dups.frame`) red, 0.1 m dots. `--skip` moves down the list.

    python -m research py lane_center experiments/E494_top_down_lines/probe/dups_pic.py --lines <road_val_lines.pkl> --tracer <road_val.pkl> --out <x.png>
"""
import argparse
import pickle
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from lane_center.evaluation import road_score as RS  # noqa: E402
from lane_center.evaluation.sparse_lanes import graph_eval as GE  # noqa: E402
from lane_center.evaluation.sparse_lanes import topo_metrics as TM  # noqa: E402
from lane_center.net.prep import road_targets as RT  # noqa: E402

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import dups as DU  # noqa: E402


def points_of(pred, rows):
    """the duplicate points of a frame: the dense points that `dups.frame` counts, again, to draw them"""
    P, D, I = GE.dense_points(pred)
    margin = TM._arc_margin(pred)
    near = set()
    for i, j in pred["edges"]:
        near |= {(i, j), (j, i)}
    succ, back = {}, {}
    for i, j in pred["edges"]:
        succ.setdefault(i, set()).add(j)
        back.setdefault(j, set()).add(i)
    for grp in list(succ.values()) + list(back.values()):
        near |= {(a, b) for a in grp for b in grp if a != b}
    from scipy.spatial import cKDTree

    mark = []
    for k, nb in enumerate(cKDTree(P).query_ball_point(P, 0.75)):
        if margin[k] >= 4.0 and any(I[j] != I[k] and (int(I[k]), int(I[j])) not in near and abs(float(D[k] @ D[j])) > 0.9 for j in nb):
            mark.append(P[k])
    return np.array(mark).reshape(-1, 2)


def draw(ax, pred, truth, title):
    for r in truth:
        ax.plot(r[:, 0], r[:, 1], color="#cccccc", lw=5, solid_capstyle="round", zorder=1)
    cmap = plt.get_cmap("tab20")
    for k, line in enumerate(pred["pts"]):
        ax.plot(line[:, 0], line[:, 1], color=cmap(k % 20), lw=1.4, zorder=2)
        if len(line) > 1:
            ax.annotate("", xy=line[-1], xytext=line[-2], arrowprops=dict(arrowstyle="->", color=cmap(k % 20), lw=1.0), zorder=3)
    d = points_of(pred, None)
    if len(d):
        ax.scatter(d[:, 0], d[:, 1], s=4, color="red", zorder=4)
    ax.plot([0], [0], marker="s", color="black", ms=5, zorder=5)
    ax.set_xlim(-48, 48)
    ax.set_ylim(-48, 48)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=8)
    ax.tick_params(labelsize=6)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lines", required=True)
    p.add_argument("--tracer", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--n", type=int, default=3)
    a = p.parse_args()
    L, T = pickle.load(open(a.lines, "rb")), pickle.load(open(a.tracer, "rb"))
    rank = []
    for token in sorted(L):
        rl, _ = DU.frame(RS.chains(L[token]))
        rt, _ = DU.frame(RS.chains(T[token]))
        rank.append((len(rl) - len(rt), len(rl), len(rt), token))
    rank.sort(reverse=True)
    pick = rank[a.skip : a.skip + a.n]
    fig, axes = plt.subplots(2, a.n, figsize=(6 * a.n, 12))
    axes = np.asarray(axes).reshape(2, a.n)
    for c, (diff, nl, nt, token) in enumerate(pick):
        roads, _, _ = RT.truth_graph(token, "lane")
        draw(axes[0, c], RS.chains(L[token]), roads, f"lines: {nl} duplicate points, tracer {nt} ({token[:8]})")
        draw(axes[1, c], RS.chains(T[token]), roads, "tracer graph")
        print(token, diff, nl, nt)
    fig.tight_layout()
    fig.savefig(a.out, dpi=70)


if __name__ == "__main__":
    main()
