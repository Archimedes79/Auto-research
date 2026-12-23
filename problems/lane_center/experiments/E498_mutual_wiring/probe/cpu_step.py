"""E495 step 1, the D227 CPU step (the script of E479, temp/fork_all_2026-12-05/cpu_step.py, is gone): the real stage-2 trainer of the CODE THIS IS RUN FROM
(`research py lane_center` from a checkout's autoresearch/), built from the recipe of E479.a_s0, with `fit` replaced by two steps on the CPU: the control's trained
weights (float32), bs 8, no loader workers, the loss and its backward, no optimiser step. Writes a JSON: the batches (a sha256 of every tensor), the frames, the
loss, the logged numbers (`info`), a sha256 of every gradient. `--compare a.json b.json` says what differs.
    research py lane_center <this file> --tag NAME [--extra=--train-pull=map] [--steps 2] [--bs 8]
    research py lane_center <this file> --compare A.json B.json
Run it twice from the same code first (the same twice), then from `63ffb9efc` (E479's start) and from the branch. A new script: it has to FAIL on a known
difference (the branch with `--extra=--train-pull=map`) before a PASS counts."""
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
ap.add_argument("--extra", action="append", default=[], help="an option of the trainer, one per use, as --extra=--train-pull=map or --extra=--bs=4")
ap.add_argument("--steps", type=int, default=2)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--out")
ap.add_argument("--frames", type=int, default=0, help="only the loader: the frames and the batch hashes of the first N batches (no model step; bs as given, the recipe's 8 to compare with train.log)")
ap.add_argument("--compare", nargs=2)
A = ap.parse_args()


def compare(pa, pb):
    a, b = (json.load(open(p, encoding="utf-8")) for p in (pa, pb))
    bad = []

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

from lane_center.net.loss import loss_jtoken as LJ  # noqa: E402
CNT = np.zeros(5, int)
if hasattr(LJ, "_direct"):
    _d0 = LJ._direct

    def _count(G):                                                                          # the short class: targets with a GT predecessor, with several, with several left, emptied, links dropped
        D = _d0(G)
        n, m = G.sum(-2), D.sum(-2)
        CNT[:] += [int((n > 0).sum()), int((n > 1).sum()), int((m > 1).sum()), int(((n > 0) & (m == 0)).sum()), int((n - m).sum())]
        return D
    LJ._direct = _count
cfg = json.load(open(os.path.join(BP.RUNS, A.control, "config.json"), encoding="utf-8"))
argv = LT.stage_args(cfg, "stage2")
argv[argv.index("--name") + 1] = f"_scratch/E498/cpu_step_{A.tag}"
argv += ["--bs", str(A.bs), "--workers", "0"]
for e in A.extra:                                                                           # --extra=--train-pull=map -> ["--train-pull", "map"]
    k, _, v = e.partition("=")
    argv += [k] + ([v] if v else [])
a = JT.parse_args(argv)
out = dict(tag=A.tag, control=A.control, argv=argv, steps={})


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
    miss = model.head.load_state_dict(net.head.state_dict(), strict=False)
    print('not in the stored head:', miss.missing_keys, 'unexpected:', miss.unexpected_keys, flush=True)
    model.to("cpu").train()
    it = T._endless(loader)
    for k in range(A.steps):
        batch = next(it)
        loss, info = loss_fn(model, batch)
        model.zero_grad(set_to_none=True)
        loss.backward()
        out["steps"][f"step{k + 1}"] = dict(
            frames=[str(f) for f in batch["token"]], batch={n: sha(v) for n, v in sorted(batch.items())}, loss=float(loss).hex(),
            info={n: float(v).hex() for n, v in sorted((info or {}).items()) if isinstance(v, (int, float)) or hasattr(v, "item")},
            grad={n: (sha(p.grad) if p.grad is not None else "none") for n, p in model.named_parameters()},
            weights=sha({n: p for n, p in model.named_parameters()}))
        print(f"step {k + 1}: loss {float(loss):.6f}, frames {out['steps'][f'step{k + 1}']['frames']}, {len(out['steps'][f'step{k + 1}']['grad'])} gradients", flush=True)
    print("targets with a GT predecessor, with several, with several after _direct, emptied, links dropped (short)", CNT.tolist(), flush=True)
    for n in ("orig.weight", "none_q"):
        q = dict(model.head.named_parameters()).get(n); print(n, None if q is None or q.grad is None else float(q.grad.abs().sum()))
    print({n: round(float(v), 4) for n, v in (info or {}).items() if n in ("nll_s", "nll_l", "in_s", "curve", "tr_part")}, flush=True)
    raise Done


T.fit = fake_fit
try:
    JT.train(a, BP.RUNS)
except Done:
    pass
os.makedirs(os.path.dirname(A.out), exist_ok=True)
json.dump(out, open(A.out, "w", encoding="utf-8"), indent=1)
print("written", A.out)
