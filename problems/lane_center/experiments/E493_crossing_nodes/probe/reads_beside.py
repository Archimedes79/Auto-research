"""E493, the reads beside the verdict (2026-12-22): tabulates the stored outputs of four readers on the arms' runs, VAL 873 frames, CPU, no record. Nothing is run
or scored again; the readers' outputs are in `probe/out/` and E479.a's reference rows come from E491's and E490's own folders.

    python3 reads_beside.py [<runs root>]          # default /mnt/c/Linux/auto-research-data/runs/lane_center (the stage-2 logs of the label counts)

The readers (each run once on the four E493 runs, one at a time, niced, `research py lane_center <file> ...`):
  fork_places   `tools/fork_places.py E479.a_s0 E479.a_s1 E493.steprule_s{0,1} E493.nodestep_s{0,1} --json probe/out/fork_places_E493.json`
  E491          `E491_missed_junctions/probe/missed_junctions.py <out> <run>`                       -> `probe/out/e491_<run>.json`
  E490 diag     `E490_open_end_layer/diagnostic/junction_causes4.py <out> <run> --no-variants`       -> `probe/out/e490_diag_<run>.json`
  label counts  the mean of the stage-2 log rows from step 18000 on (`<run>/stage2/log.jsonl`, 21 rows)
`ceiling` below is arithmetic on the E490 diagnostic's counts, no rule and no run: the junction F1 if every false junction whose structure is a stub (an arm that ends
within 12 m) were removed and no true junction were lost."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
EXPS = os.path.dirname(os.path.dirname(HERE))
E491 = os.path.join(EXPS, "E491_missed_junctions", "probe", "out")
E490 = os.path.join(EXPS, "E490_open_end_layer", "diagnostic", "out")
RUNS = sys.argv[1] if len(sys.argv) > 1 else "/mnt/c/Linux/auto-research-data/runs/lane_center"
ARMS = ["E479.a_s0", "E479.a_s1", "E493.steprule_s0", "E493.steprule_s1", "E493.nodestep_s0", "E493.nodestep_s1"]
KEYS = ["gt_cov", "n_valid", "nact_mean", "n_nosrc", "n_noown", "gate_node_prec_2m", "gate_node_rec_2m", "nll_s"]


def path(reader, run):
    if run.startswith("E479"):
        return os.path.join(E491 if reader == "e491" else E490, run + ".json")
    return os.path.join(OUT, f"{reader}_{run}.json" if reader == "e491" else f"e490_diag_{run}.json")


def fork_places():
    d = json.load(open(os.path.join(OUT, "fork_places_E493.json")))["per_frame"]
    print("== fork_places (false / true forks a frame; inside = inside the map's intersection areas; near = near an outline-only event node)")
    for r in ARMS:
        v = d[r]
        print(f"{r:18s} inside_false {v['inside_false']:.3f} (near {v['inside_false_near']:.3f}) inside_true {v['inside_true']:.3f} "
              f"outside_false {v['outside_false']:.3f} outside_true {v['outside_true']:.3f}")


def e491():
    print("\n== E491 miss reading (delivered / true junctions a frame, matched, precision, recall; shares of the missed by cause)")
    for r in ARMS:
        d = json.load(open(path("e491", r)))
        jc, c, m = d["junction_counts"], d["cause"], d["missed"]
        print(f"{r:18s} delivered {jc['delivered'] / d['frames']:.2f} true {d['true_per_frame']:.2f} matched {int(jc['matched'])} "
              f"P {jc['matched'] / jc['delivered']:.3f} R {jc['recall']:.3f} | missed: displaced {c.get('displaced', 0):.2f} arms_covered {c.get('arms_covered', 0):.2f} "
              f"one_arm {c.get('one_arm_missing', 0):.2f} more_arms {c.get('more_arms_missing', 0):.2f} | open arm a connector {m['open_connector_arm']:.2f}")


def e490():
    print("\n== E490 diagnostic, false delivered junctions a frame and their structure (stub = an arm ends within 12 m; bubble = two arms meet again)")
    for r in ARMS:
        d = json.load(open(path("e490", r)))
        f, nfr = d["false"], d["frames"]
        line = f"{r:18s} false {f['per_frame']:.2f}"
        for kind in ("merge", "split"):
            tot = sum(v.get(kind, 0) for v in f["by_structure"].values())
            part = {s: v.get(kind, 0) for s, v in f["by_structure"].items()}
            stub = part.get("stub_on", 0) + part.get("stub_off", 0)
            line += (f" | {kind} {tot / nfr:.2f}: stub {stub / tot:.2f} lane_to_lane {part.get('lane_to_lane', 0) / tot:.2f} "
                     f"bubble {part.get('bubble', 0) / tot:.2f} off_lane {part.get('off_lane', 0) / tot:.2f}")
        st_all = sum(f["by_structure"].get("stub_on", {}).values()) + sum(f["by_structure"].get("stub_off", {}).values())
        jc = json.load(open(path("e491", r)))["junction_counts"]
        deliv, matched, true = jc["delivered"], jc["matched"], jc["true"]
        d2 = deliv - st_all
        p, rc = matched / d2, matched / true
        print(line + f" | stubs {st_all / nfr:.2f} a frame ({st_all / f['n']:.2f} of false), lengths {f['stub_len']}")
        print(f"{'':18s} ceiling (all false stubs gone, no true one lost): P {p:.3f} R {rc:.3f} F1 {2 * p * rc / (p + rc):.3f} (own {2 * matched / (deliv + true):.3f})")


def counts():
    print("\n== stage-2 log, mean of the rows from step 18000 (E479.a: gt_cov and n_valid are before the step, the arms' after it; n_nosrc / n_noown only in the arms)")
    for r in ARMS:
        rows = []
        for ln in open(os.path.join(RUNS, r, "stage2", "log.jsonl"), encoding="utf-8"):
            try:
                x = json.loads(ln)
            except ValueError:
                continue
            if isinstance(x.get("step"), (int, float)) and x["step"] >= 18000:
                rows.append(x)
        res = {k: sum(x[k] for x in rows if k in x) / max(1, sum(1 for x in rows if k in x)) for k in KEYS if any(k in x for x in rows)}
        print(f"{r:18s} rows {len(rows)} " + " ".join(f"{k} {v:.3f}" for k, v in res.items()))


if __name__ == "__main__":
    fork_places()
    e491()
    e490()
    counts()
