"""pictures of frames with their false and missed junctions (scratch): python -P view.py <out dir> <run> <rows.pkl> [--n 6]
One PNG per frame: the whole picture and zooms on false junctions. Grey: the true lanes; blue arrows: the delivered links; a node's ring: magenta = merge flag
>= 0.5 of the node head, cyan = split flag >= 0.5; junctions of the scorer: green = hit, red = false (with its structure), orange = missed (with its cause)"""
import argparse
import collections
import json
import os
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import junction_causes as JC  # noqa: E402

AD, BP, DU, QE, QT, RO, LaneGraph = JC.AD, JC.BP, JC.DU, JC.QE, JC.QT, JC.RO, JC.LaneGraph


def draw(ax, gd, pos, src, dst, p, flags, rp, rg, lim=None, text=True):
    ax.scatter(gd[:, 1], gd[:, 0], s=1.5, c="#b0b0b0", linewidths=0, zorder=1)
    for a, b, q in zip(src, dst, p):
        ax.annotate("", xy=(pos[b, 1], pos[b, 0]), xytext=(pos[a, 1], pos[a, 0]), zorder=3,
                    arrowprops=dict(arrowstyle="-|>", color="#1f5fbf", lw=0.6 + 1.2 * q, alpha=0.85, shrinkA=0, shrinkB=0, mutation_scale=7 if lim else 4))
    ax.scatter(pos[:, 1], pos[:, 0], s=10 if lim else 3, c="#1f3f7f", zorder=4, linewidths=0)
    for col, colour in ((QT.FI["merge"], "magenta"), (QT.FI["split"], "c")):
        m = flags[:, col] >= 0.5
        ax.scatter(pos[m, 1], pos[m, 0], s=110 if lim else 28, facecolors="none", edgecolors=colour, linewidths=1.3, zorder=5)
    for r in rp:
        x, y = r["xy"]
        ax.scatter([y], [x], s=150 if lim else 45, marker="s", facecolors="none", edgecolors="g" if r["hit"] else "r", linewidths=1.6, zorder=6)
        if text and not r["hit"] and lim:
            ax.text(y - 0.4, x + 0.4, f"{r['kind']} {r['structure']}", color="r", fontsize=7, zorder=7, clip_on=True)
    for r in rg:
        x, y = r["xy"]
        if not r["hit"]:
            ax.scatter([y], [x], s=150 if lim else 45, marker="D", facecolors="none", edgecolors="orange", linewidths=1.6, zorder=6)
            if text and lim:
                ax.text(y - 0.4, x - 1.0, f"{r['kind']} {r['cause']}", color="darkorange", fontsize=7, zorder=7, clip_on=True)
    ax.set_aspect("equal")
    if lim:
        ax.set_xlim(lim[1] + 12, lim[1] - 12)
        ax.set_ylim(lim[0] - 12, lim[0] + 12)
    else:
        ax.set_xlim(50, -50)
        ax.set_ylim(-50, 50)
    ax.tick_params(labelsize=6)


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("run")
    ap.add_argument("rows")
    ap.add_argument("--n", type=int, default=6)
    a = ap.parse_args(argv)
    rows = pickle.load(open(a.rows, "rb"))
    by_p, by_g = collections.defaultdict(list), collections.defaultdict(list)
    for r in rows["delivered"]:
        by_p[r["k"]].append(r)
    for r in rows["true"]:
        by_g[r["k"]].append(r)
    # frames with a typical number of false junctions (3 to 5), spread over the split
    ks = sorted(k for k, v in by_p.items() if 3 <= sum(not r["hit"] for r in v) <= 5)
    want = set(np.asarray(ks)[np.linspace(0, len(ks) - 1, a.n).round().astype(int)].tolist())
    net = os.path.join(BP.RUNS, a.run)
    cfg = json.load(open(os.path.join(net, "config.json"), encoding="utf-8"))
    r = DU.read_dump(argparse.Namespace(run=a.run, seed=cfg["seed"], split="val", live=True, every=1), BP.RUNS, 0)
    D = RO.Decode(**cfg["decode"])
    frames = {f.token: f for f in AD.frames_of("val", AD.gt_splits(net))}
    os.makedirs(a.out, exist_ok=True)
    for i, f in enumerate(r["fr"]):
        frame = frames[f["token"]]
        if frame.k not in want:
            continue
        dv = RO.decode_variant(f, r["valid"][i], D.link_thr, D.keep_thr, D.none_gate, D.link_thr_long)
        pred = RO.frame_prediction(r["toks"][i], dv, "rec", D.keep_thr)
        nd, lk = pred["nodes"], pred["links"]
        pos, flags = np.asarray(nd["pos"], float).reshape(-1, 2), np.asarray(nd["flags"], float)
        src, dst = np.asarray(lk["src"]).astype(int), np.asarray(lk["dst"]).astype(int)
        new = np.cumsum(np.asarray(dv["keep"], bool)) - 1
        real = {(int(new[x]), int(new[y])): float(q) for x, y, q in zip(dv["rec"]["src"], dv["rec"]["dst"], dv["rec"]["p"])}
        p = np.array([real[(int(x), int(y))] for x, y in zip(src, dst)], float)
        gd = LaneGraph.of({"pts": frame.gt["pts"], "edges": frame.gt.get("edges")}).dense(0.25).xy
        rp, rg = by_p[frame.k], by_g[frame.k]
        false = [q for q in rp if not q["hit"]][:5]
        fig, axes = plt.subplots(2, 3, figsize=(16, 10.5))
        draw(axes[0, 0], gd, pos, src, dst, p, flags, rp, rg)
        axes[0, 0].set_title(f"{a.run} frame {frame.k} scene {frame.scene}: {len(rp)} delivered junctions, {len(false)} false shown", fontsize=8)
        for ax, q in zip(axes.flat[1:], false):
            draw(ax, gd, pos, src, dst, p, flags, rp, rg, lim=q["xy"])
            ax.set_title(f"{q['kind']} / {q['structure']} / {q['relation']}, nearest true junction {q['d_true']:.1f} m", fontsize=8)
        for ax in axes.flat[1 + len(false):]:
            ax.axis("off")
        fig.subplots_adjust(left=0.04, right=0.99, top=0.95, bottom=0.04, wspace=0.12, hspace=0.14)
        fig.savefig(os.path.join(a.out, f"{a.run}_k{frame.k}.png"), dpi=95)
        plt.close(fig)
        print("wrote", f"{a.run}_k{frame.k}.png", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
