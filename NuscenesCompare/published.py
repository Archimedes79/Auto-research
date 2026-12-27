"""What the papers report under the protocol, and the table that sets results of the suite beside it.

Every published row is a network that reads the cameras alone, trained on the 700 official training scenes of nuScenes and scored on ALL 150 official
validation scenes (6019 key frames). The numbers are in per cent as the papers print them, read from the papers on 2026-12-19 (the sources and what was
checked against the released code: `problems/lane_center/PLAN_nuscenes_protocol.md`). A row is added here with its source, never from memory."""

HEADLINE = ("GEO F1", "TOPO F1", "JTOPO F1", "APLS", "SDA")
SCORED_ON = "all 150 validation scenes, 6019 frames"
ROWS = (
    dict(protocol="cgnet", method="CGNet", detail="cameras, 110 epochs", numbers=(63.9, 53.2, 43.3, 41.4, 14.5), source="arXiv 2407.11337 (ECCV 2024)"),
    dict(protocol="cgnet", method="CGNet", detail="cameras, 24 epochs", numbers=(54.7, 42.2, 34.1, 30.7, 8.8), source="arXiv 2407.11337 (ECCV 2024)"),
    dict(protocol="cgnet", method="LaneDiffusion", detail="cameras, 24 epochs", numbers=(58.9, 46.8, 38.8, 37.1, 10.6),
         source="arXiv 2511.06272 (ICCV 2025), table 1"),
)
LEGEND = ("Per cent, as the papers print them; a row of the suite carries the 95 % interval over scenes drawn with replacement. A published row is a "
          "camera-only network on all 150 validation scenes: a row on fewer scenes, with other sensors or on training scenes is not the same test "
          "(NuscenesCompare/README.md, \"What a number says\").")


def rows(protocol="cgnet"):
    return [r for r in ROWS if r["protocol"] == protocol]


def scored_on(res):
    """in words, on which frames a result was measured, set against nuScenes' official split"""
    o = res.get("official") or {}
    parts = []
    if o.get("val"):
        parts.append(f"{o['val']} of the {o.get('val_total', 150)} validation scenes")
    if o.get("train"):
        parts.append(f"{o['train']} TRAINING scenes")
    if o.get("other"):
        parts.append(f"{o['other']} scenes outside the official split")
    of = f" of {res['key_frames']}" if res.get("key_frames") else ""             # how many key frames these scenes have
    return (" + ".join(parts) or f"{res.get('scenes', '?')} scenes") + f", {res['frames']}{of} frames"


def note(res):
    """what a reader must know before setting the row beside a published one"""
    out = [res["note"]] if res.get("note") else []
    if res.get("index") == "stand-in":
        out.append("stand-in index: not the protocol's number")
    o = res.get("official") or {}
    if o.get("train"):
        out.append("training scenes: the published networks have seen them")
    fewer = [f"{k} on {res['defined'][k]}" for k in HEADLINE if res.get("defined", {}).get(k, res["frames"]) < res["frames"]]
    if fewer:
        out.append("defined: " + ", ".join(fewer) + " frames")
    if res.get("apls_errors"):
        out.append(f"APLS step failed on {res['apls_errors']} frames (counted as 0 by their code)")
    if res.get("no_truth"):
        out.append(f"{res['no_truth']} frames without a lane in the patch left out")
    if res.get("empty_graphs"):
        out.append(f"{res['empty_graphs']} frames with an empty graph")
    return "; ".join(out)


def _cell(res, key):
    v = (res.get("numbers") or {}).get(key)
    if v is None or v != v:
        return "-"
    iv = (res.get("interval") or {}).get(key)
    span = f" [{100 * iv[0]:.1f}, {100 * iv[1]:.1f}]" if iv and all(x is not None and x == x for x in iv) else ""
    return f"{100 * v:.1f}{span}"


def table(results=(), published=True, protocol="cgnet"):
    """the published rows of the protocol and the results (dicts as `Benchmark.score` returns them) as one markdown table with its legend"""
    head = ["method", "scored on", *HEADLINE, "source / note"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    if published:
        for r in rows(protocol):
            lines.append("| " + " | ".join([f"{r['method']} ({r['detail']}), published", SCORED_ON, *(f"{v:.1f}" for v in r["numbers"]), r["source"]]) + " |")
    for res in results:
        lines.append("| " + " | ".join([str(res["name"]), scored_on(res), *(_cell(res, k) for k in HEADLINE), note(res)]) + " |")
    return "\n".join(lines) + "\n\n" + LEGEND
