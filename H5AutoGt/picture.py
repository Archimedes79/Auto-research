"""A top view of one lane graph, to check a conversion by eye: lanes with their direction, events, guessed intersections, the car at the origin."""
import numpy as np

STYLE = {"split": ("^", "#1f5fbf"), "merge": ("v", "#8a2be2"), "cross": ("X", "#8a2be2"), "stop": ("o", "#d62728"), "exit": ("o", "#12924f"),
         "start": ("s", "#555555"), "end": ("X", "#555555"), "window": (".", "#999999")}
NAMES = {"stop": "entry"}


def draw(graph, path, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    half = graph["half"]
    fig, ax = plt.subplots(figsize=(9, 9))
    for area in graph["areas"]["intersection"]:
        ax.add_patch(plt.Polygon(area["exterior"], closed=True, fc="#1f5fbf", alpha=0.08, ec="#1f5fbf", ls="--"))
    for piece in graph["pieces"]:
        p = np.asarray(piece["pts"], float)
        ax.plot(p[:, 0], p[:, 1], color="#333333", lw=1.2)
        k = len(p) // 2
        if len(p) > 2:
            ax.annotate("", p[min(k + 2, len(p) - 1)], p[k], arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.2))
    seen = set()
    for e in graph["events"]:
        marker, colour = STYLE[e["type"]]
        label = None if e["type"] in seen else NAMES.get(e["type"], e["type"])
        seen.add(e["type"])
        ax.plot(*e["pos"], marker=marker, color=colour, ms=7, ls="", label=label)
    ax.plot(0, 0, marker="^", color="#e0a000", ms=13)
    ax.set_xlim(-half, half), ax.set_ylim(-half, half), ax.set_aspect("equal")
    ax.set_xlabel("x, right [m]"), ax.set_ylabel("y, forward [m]")
    ax.set_title(title or str(graph.get("sample", "")))
    if seen:
        ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
