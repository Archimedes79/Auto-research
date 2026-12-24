"""E493 task 3, the D227 CPU step: the real stage-2 trainer of the CODE THIS IS RUN FROM (`research py lane_center` from a checkout's autoresearch/), built from the
recipe of E479.a_s0 (base v2), with `fit` replaced by a few steps on the CPU: the control's trained weights (float32), no loader workers, the loss and its backward, no
optimiser step. Writes a JSON: the batches (a sha256 of every tensor), the frames, the loss, the logged numbers (`info`), a sha256 of every gradient, and the weights.
`--compare a.json b.json` says what differs (the timing `info/label_s`, the seconds of the label step, is a clock and is left out).
    research py lane_center <this file> --tag NAME --out <json> [--extra=--label-cover=own] [--steps 3] [--bs 8]
    research py lane_center <this file> --compare A.json B.json
The parity (D227, E493): run it from the start commit of E479 (63ffb9efc, a detached checkout) and from this branch with every new option off (the base config's
`label_cover` null = near, `gt_intersections` null = map): the batches, the loss, the logged numbers and the gradients must be bit for bit the same. A new script has to
FAIL on a known difference first: `--extra=--label-cover=own` (other labels) and `--extra=--gt-intersections=nodes` (other tables) must differ. `--bs 2` is the
deviation for a machine that also trains (a batch of 8 on the CPU needs about 7 GB); the card's form is the default, bs 8.
Born as E495's `cpu_step.py` (kept as `E497_pull_after_pick/probe/e495_cpu_step.py`): the same measuring, the same JSON, so a result of one is comparable with the other."""
import argparse
import hashlib
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np  # noqa: E402
import torch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tag")
ap.add_argument("--control", default="E479.a_s0")
ap.add_argument("--extra", action="append", default=[], help="an option of the trainer, one per use, as --extra=--label-cover=own or --extra=--bs=4")
ap.add_argument("--steps", type=int, default=3)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--out")
ap.add_argument("--frames", type=int, default=0, help="only the loader: the frames and the batch hashes of the first N batches (no model step; bs as given, the recipe's 8 to compare with train.log)")
ap.add_argument("--compare", nargs=2)
A = ap.parse_args()


def compare(pa, pb):
    a, b = (json.load(open(p, encoding="utf-8")) for p in (pa, pb))
    bad = []
    assert a["steps"] and b["steps"], "a run with no step: nothing is compared"
    if a.get("control") != b.get("control"):                                                # other weights: not a comparison of the code
        bad.append(("control", f"{a.get('control')} != {b.get('control')}"))
    for name, x in (("first", a), ("second", b)):                                            # what is in the file besides the numbers: which code, which options, what was left out
        print(f"  {name}: code {x.get('code', 'not recorded (made before the script wrote it)')}; options {[t for t in x.get('argv', []) if t not in ('--name',)][-8:]}; "
              f"info entries left out {x.get('info_dropped', 'not recorded')}")

    def walk(x, y, path):
        if isinstance(x, dict) and isinstance(y, dict):
            for k in sorted(set(x) | set(y)):
                if k not in x or k not in y:
                    bad.append((f"{path}/{k}", "only in " + ("first" if k in x else "second")))
                else:
                    walk(x[k], y[k], f"{path}/{k}")
        elif x != y:
            bad.append((path, f"{str(x)[:60]} != {str(y)[:60]}"))
    walk(a["steps"], b["steps"], "steps")
    bad = [(p, w) for p, w in bad if not p.endswith("/info/label_s")]                       # label_s = the seconds of the label step: a clock, not a result
    n = sum(len(s.get("grad", {})) for s in a["steps"].values())
    print(f"{pa} against {pb}: {len(a['steps'])} steps, {n} gradients, {len(bad)} differences")
    for p, w in bad[:40]:
        print("  DIFFERENT", p, w)
    return not bad


def sha(x):
    h = hashlib.sha256()

    def feed(v):
        if isinstance(v, torch.Tensor):
            v = v.detach().cpu().contiguous().numpy()
        if isinstance(v, np.ndarray):
            h.update(str((v.dtype, v.shape)).encode())
            h.update(np.ascontiguousarray(v).tobytes() if v.dtype != object else repr(v.tolist()).encode())
        elif isinstance(v, dict):
            for k in sorted(v, key=str):
                h.update(str(k).encode())
                feed(v[k])
        elif isinstance(v, (list, tuple)):
            h.update(f"[{len(v)}]".encode())
            for u in v:
                feed(u)
        else:
            h.update(repr(v).encode())
    feed(x)
    return h.hexdigest()[:20]


if A.compare:
    sys.exit(0 if compare(*A.compare) else 1)
assert A.tag and A.out, "--tag and --out"
torch.set_num_threads(2)

from lane_center.training import bflc_paths as BP  # noqa: E402
from lane_center.training import trainer as T  # noqa: E402
from lane_center.training.train import jlive_train as JT  # noqa: E402
from lane_center.training.train import lane_train as LT  # noqa: E402
from lane_center.net.model import lane_net as LN  # noqa: E402

cfg = json.load(open(os.path.join(BP.RUNS, A.control, "config.json"), encoding="utf-8"))
argv = LT.stage_args(cfg, "stage2")
argv[argv.index("--name") + 1] = f"_scratch/E493/step_{A.tag}"
argv += ["--bs", str(A.bs), "--workers", "0"]
for e in A.extra:                                                                           # --extra=--label-cover=own -> ["--label-cover", "own"]
    k, _, v = e.partition("=")
    argv += [k] + ([v] if v else [])
a = JT.parse_args(argv)


def code_identity():
    """which code this ran: the trainer's file and the HEAD of the checkout it is in (the JSON of a run must say what it measured)"""
    import subprocess
    here = os.path.dirname(os.path.abspath(JT.__file__))
    try:
        head = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20).stdout.strip() or "unknown"
        dirty = bool(subprocess.run(["git", "-C", here, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, timeout=20).stdout.strip())
    except Exception as e:  # noqa: BLE001
        head, dirty = f"unknown ({type(e).__name__})", None
    return dict(trainer=JT.__file__, head=head, uncommitted_changes=dirty)


out = dict(tag=A.tag, control=A.control, argv=argv, code=code_identity(), info_dropped=[], steps={})


class Done(Exception):
    pass


def fake_fit(model, loss_fn, run, *, steps, loader=None, seed=0, **kw):
    T.seed_all(seed)
    if A.frames:
        it = T._endless(loader)
        for k in range(A.frames):
            batch = next(it)
            out["steps"][f"step{k + 1}"] = dict(frames=[str(f) for f in batch["token"]], batch={n: sha(v) for n, v in sorted(batch.items())})
            print(f"step {k + 1}: frames {out['steps'][f'step{k + 1}']['frames']}", flush=True)
        raise Done
    net = LN.LaneNet.from_checkpoint(os.path.join(BP.RUNS, A.control, "model.pt"), device="cpu", K=JT.K)[0]
    model.b.load_state_dict(net.b.state_dict())
    model.head.load_state_dict(net.head.state_dict())
    model.to("cpu").train()
    it = T._endless(loader)
    for k in range(A.steps):
        batch = next(it)
        loss, info = loss_fn(model, batch)
        model.zero_grad(set_to_none=True)
        loss.backward()
        out["info_dropped"] = sorted(set(out["info_dropped"]) | {n for n, v in (info or {}).items() if not (isinstance(v, (int, float)) or hasattr(v, "item"))})      # non-numbers are not compared: say which
        out["steps"][f"step{k + 1}"] = dict(
            frames=[str(f) for f in batch["token"]], batch={n: sha(v) for n, v in sorted(batch.items())}, loss=float(loss).hex(),
            info={n: float(v).hex() for n, v in sorted((info or {}).items()) if isinstance(v, (int, float)) or hasattr(v, "item")},
            grad={n: (sha(p.grad) if p.grad is not None else "none") for n, p in model.named_parameters()},
            weights=sha({n: p for n, p in model.named_parameters()}))
        print(f"step {k + 1}: loss {float(loss):.6f}, frames {out['steps'][f'step{k + 1}']['frames']}, {len(out['steps'][f'step{k + 1}']['grad'])} gradients", flush=True)
    raise Done


T.fit = fake_fit
try:
    JT.train(a, BP.RUNS)
except Done:
    pass
os.makedirs(os.path.dirname(A.out), exist_ok=True)
json.dump(out, open(A.out, "w", encoding="utf-8"), indent=1)
print("written", A.out)
