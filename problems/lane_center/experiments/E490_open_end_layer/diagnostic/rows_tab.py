"""tables from the rows of junction_causes.py: python -P rows_tab.py <rows.pkl> [<rows.pkl> ...]"""
import collections
import pickle
import sys

import numpy as np


def tab(rows, a, b):
    out = collections.defaultdict(collections.Counter)
    for r in rows:
        out[str(r[a])][str(r[b])] += 1
    return {k: dict(v) for k, v in out.items()}


for path in sys.argv[1:]:
    d = pickle.load(open(path, "rb"))
    rp, rg = d["delivered"], d["true"]
    fp = [r for r in rp if not r["hit"]]
    fn = [r for r in rg if not r["hit"]]
    nfr = len({r["k"] for r in rp} | {r["k"] for r in rg})
    print(f"\n===== {path.split('/')[-1]}: frames with a junction {nfr}; false {len(fp)}, missed {len(fn)}")
    merges = [r for r in fp if r["kind"] == "merge"]
    print("false merges: structure x same lane ", tab(merges, "structure", "same_lane"))
    print("false merges: structure x relation  ", tab(merges, "structure", "relation"))
    splits = [r for r in fp if r["kind"] == "split"]
    print("false splits: structure x same lane ", tab(splits, "structure", "same_lane"))
    dt = np.array([r["d_true"] for r in fp])
    print("false: distance to the nearest true junction (m), share within 3 / 6 / 10 / 20 / inf:", [round(float((dt <= x).mean()), 3) for x in (3, 6, 10, 20, np.inf)],
          " no true junction in the frame:", int(np.isinf(dt).sum()))
    # how the false ones spread over the frames
    per = collections.Counter(r["k"] for r in fp)
    c = np.array(sorted(per.values(), reverse=True))
    print("false per frame: frames with one or more", len(c), " the worst 10 % of those frames hold", round(float(c[:max(1, len(c) // 10)].sum() / c.sum()), 3), "of them; max", int(c[0]))
    fl = d["feats"]
    for side in ("merge", "split"):
        s = [q for q in fl if q["side"] == side]
        for name, sel in (("hit", True), ("false", False)):
            g = [q for q in s if q["hit"] == sel]
            if g:
                print(f"  {side} {name}: n {len(g)}  flag median {np.median([q['flag'] for q in g]):.2f}  flag1 median {np.median([q['flag1'] for q in g]):.2f}  "
                      f"p1 median {np.median([q['p1'] for q in g]):.2f}  p2 median {np.median([q['p2'] for q in g]):.2f}  p2 >= 0.5: {np.mean([q['p2'] >= 0.5 for q in g]):.2f}")
