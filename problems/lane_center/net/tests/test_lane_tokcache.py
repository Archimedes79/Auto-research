"""Tests of the predicted-node cache (`net/prep/lane_tokcache.py`) and its loader (`net/prep/lane_ptok_data.py`).

    python -P -m lane_center.net.tests.test_lane_tokcache            # the selftests of the two modules, then the hand mutants of the label, selection, comparison and loader code: every mutant must make the selftest of its module FAIL
                                                                     # (left out when the same sources killed them all before: `mutant.unless_passed`, MUTANTS_FRESH=1 runs them)
    python -P -m lane_center.net.tests.test_lane_tokcache selftests  # the selftests only (about 1 minute)

A mutant = one textual change of the source (a wrong assignment, a swapped link direction, the contraction removed, a padding token that becomes a node, ...); the mutated copy stands in for its module
(`mutant.py`) and runs its selftest, four at a time; KILLED = the child's output shows an AssertionError (any other failure is CRASHED and fails the
test, like a mutant that survives). An unmutated copy must pass first: else the launcher, not a mutant, would make the child fail.
"""
import concurrent.futures as cf
import os
import re
import subprocess
import sys
import tempfile

from lane_center.training import bflc_paths as BP
from lane_center.net.tests import mutant as MU

DATA = os.path.join(BP.ROOT, "net", "prep")

TC, PT = "lane_center.net.prep.lane_tokcache", "lane_center.net.prep.lane_ptok_data"
MUTANTS = [
    (TC, "tokens are taken in reverse order (not by descending existence)", "for t in range(min(K, near.shape[0])):",
     "for t in reversed(range(min(K, near.shape[0]))):"),
    (TC, "a token takes the FARTHEST near node", "g = int(np.argmin(np.where(cand, d[t], np.inf)))", "g = int(np.argmax(np.where(cand, d[t], -np.inf)))"),
    (TC, "a token takes the LOWEST near node", "g = int(np.argmin(np.where(cand, d[t], np.inf)))", "g = int(np.argmax(cand))"),
    (TC, "a node can be assigned twice", "cand = near[t] & ~used", "cand = near[t]"),
    (TC, "the heading cosine is ignored", "& (d <= r) & (cs >= cos), d", "& (d <= r), d"),
    (TC, "the cosine bound is exclusive", "& (d <= r) & (cs >= cos), d", "& (d <= r) & (cs > cos), d"),
    (TC, "the radius is exclusive", "& (d <= r) & (cs >= cos), d", "& (d < r) & (cs >= cos), d"),
    (TC, "the contraction is removed (every GT node counts as covered)", "sub = sub_table(table, covered)",
     "sub = sub_table(table, np.ones(M, bool)); covered = np.ones(M, bool)"),
    (TC, "covered by a token beyond K", "near_k = near[:K].any(0)", "near_k = near.any(0)"),
    (TC, "label cover own keeps the nodes near a token (E493)", "covered = near_k if cover == \"near\" else tok_of >= 0", "covered = near_k"),
    (TC, "label cover near keeps only the nodes with a token (E493)", "covered = near_k if cover == \"near\" else tok_of >= 0", "covered = tok_of >= 0"),
    (TC, "n_noown counts the nodes no token is near too (E493)", "n_noown=np.int32((m[\"near_k\"] & (tok_of < 0)).sum())", "n_noown=np.int32((tok_of < 0).sum())"),
    (TC, "a given matching is made again with the cover argument (E493)", "m = contracted(tk, table, K, cover, r=r, cos=cos) if m is None else m",
     "m = contracted(tk, table, K, cover, r=r, cos=cos)"),
    (TC, "targets beyond K", "for j in np.flatnonzero(near[:K, b]):", "for j in np.flatnonzero(near[:, b]):"),
    (TC, "the link direction is swapped", "a, b = int(kept[sub[\"src\"][l]]), int(kept[sub[\"dst\"][l]])",
     "b, a = int(kept[sub[\"src\"][l]]), int(kept[sub[\"dst\"][l]])"),
    (TC, "a link without a source token is not skipped", "            nosrc += 1\n            continue\n", "            nosrc += 1\n"),
    (TC, "a link without a source token is not counted", "            nosrc += 1\n", "            nosrc += 0\n"),
    (TC, "a token is its own target", "            if j == i:\n                continue\n", ""),
    (TC, "a pair of two classes keeps the short one", "if plong[(i, int(j))] or not lg:", "if not plong[(i, int(j))] or lg:"),
    (TC, "a pair of two classes is not counted", "conflict += int(plong[(i, int(j))] != lg)", "conflict += 0"),
    (TC, "the type priority is reversed", "for code, cols in ((6, (4, 5, 6, 7)), (5, (1,)), (4, (0,)), (3, (3,)), (2, (2,))):",
     "for code, cols in ((2, (2,)), (3, (3,)), (4, (0,)), (5, (1,)), (6, (4, 5, 6, 7))):"),
    (TC, "exit beats stop", "(5, (1,)), (4, (0,)),", "(4, (0,)), (5, (1,)),"),
    (TC, "stop beats merge", "(4, (0,)), (3, (3,)),", "(3, (3,)), (4, (0,)),"),
    (TC, "uout and uin of the node are swapped", "uout[gt[got]], uin[gt[got]]], 1)", "uin[gt[got]], uout[gt[got]]], 1)"),
    (TC, "the tokens are sorted ascending", "descending=True, stable=True", "descending=False, stable=True"),
    (TC, "the active threshold is 0.5", "g1(ep) > P_ACTIVE", "g1(ep) > 0.5"),
    (TC, "the delivered threshold is exclusive", "deliv = valid_k & (ep_k >= 0.5)", "deliv = valid_k & (ep_k > 0.5)"),
    (TC, "n_e20 counts above 0.3", "n_e20=(ep >= 0.2).sum(1)", "n_e20=(ep >= 0.3).sum(1)"),
    (TC, "the probabilities are rounded to half precision", "e_p=g1(ep)", "e_p=g1(ep).half().float()"),
    (TC, "uout and uin are swapped in the tokens", "uout=g1(no[\"uout\"].float()), uin=g1(no[\"uin\"].float())",
     "uout=g1(no[\"uin\"].float()), uin=g1(no[\"uout\"].float())"),
    (TC, "s is taken from uout", "s=g1(no[\"s\"].float()), s_p", "s=g1(no[\"uout\"].float()), s_p"),
    (TC, "the flag logits are reversed", "flags=gc(no[\"flags\"].float()), flags_p", "flags=gc(no[\"flags\"].float().flip(1)), flags_p"),
    (TC, "off is taken from pos", "off=gc(no[\"off\"].float())", "off=gc(no[\"pos\"].float())"),
    (TC, "the gate is read from the wrong pair", "g_ = bool(allowed[i, j]) if allowed is not None else False",
     "g_ = bool(allowed[j, i]) if allowed is not None else False"),
    (TC, "the stats use the stored K for every budget", "np.array([near[:min(k, T)].any(0).sum() for k in ks], np.int32)",
     "np.array([near[:K].any(0).sum() for k in ks], np.int32)"),
    (TC, "gt_out counts the contracted links", "gt_out=np.int32(len(src) - both(m[\"near_k\"]))", "gt_out=np.int32(len(sub[\"src\"]))"),
    (TC, "gt_out counts by the label cover (E493)", "gt_out=np.int32(len(src) - both(m[\"near_k\"]))", "gt_out=np.int32(len(src) - both(m[\"covered\"]))"),
    (TC, "the cache comparison ignores the tokens", "x, y = np.asarray(ca.f[k][:n]), np.asarray(cb.f[k][:n])",
     "x, y = np.asarray(ca.f[k][:n]), np.asarray(ca.f[k][:n])"),
    (PT, "a padding token becomes a node", "keep = np.asarray(keep, bool) & np.asarray(frame[\"valid\"], bool)", "keep = np.asarray(keep, bool)"),
    (PT, "the fitted scale goes to the wrong pair", "y[i, j], yl[i, j], ys[i, j] = 1, ylong[ok_idx], yscale[ok_idx]",
     "y[i, j], yl[i, j], ys[i, j] = 1, ylong[ok_idx[::-1]], yscale[ok_idx[::-1]]"),
    (PT, "ylong marks every pair", "yl[i, j] = (np.linalg.norm(pos[j] - pos[i], axis=-1) > QT.SHORT)", "yl[i, j] = True"),
    (PT, "ylong from the wrong token distance", "yl[i, j] = (np.linalg.norm(pos[j] - pos[i], axis=-1) > QT.SHORT)",
     "yl[i, j] = (np.linalg.norm(pos[j] - pos[i], axis=-1) > 2 * QT.SHORT)"),
    (PT, "a chord of exactly 8 m is long", "yl[i, j] = (np.linalg.norm(pos[j] - pos[i], axis=-1) > QT.SHORT)",
     "yl[i, j] = (np.linalg.norm(pos[j] - pos[i], axis=-1) >= QT.SHORT)"),
    (PT, "ylong uses the chord of the wrong pair", "yl[i, j] = (np.linalg.norm(pos[j] - pos[i], axis=-1) > QT.SHORT)",
     "yl[i, j] = (np.linalg.norm(pos[i] - pos[0], axis=-1) > QT.SHORT)"),
    (PT, "a GT field in the read-out input", "tokens_np=dict(pos=", "tokens_np=dict(gt_id=np.array(f[\"gt_id\"][i]), pos="),
    (PT, "the link direction is swapped in the prediction", "lk = dict(src=new[src[ok]], dst=new[dst[ok]],", "lk = dict(src=new[dst[ok]], dst=new[src[ok]],"),
]


def run_selftests():
    for mod in (TC, PT):
        r = subprocess.run([sys.executable, "-P", "-m", mod, "selftest"], capture_output=True, text=True)
        assert r.returncode == 0, f"{mod} selftest failed:\n{r.stdout[-800:]}{r.stderr[-1500:]}"
        print(r.stdout.strip().splitlines()[-1], flush=True)


def one(args):
    k, (mod, name, a, b), tmp = args
    file = mod.rsplit(".", 1)[1] + ".py"
    src = open(os.path.join(DATA, file), encoding="utf-8").read()
    if src.count(a) != 1:
        return name, "NOT APPLIED"
    d = os.path.join(tmp, str(k))
    os.makedirs(d)
    p = os.path.join(d, file)
    with open(p, "w", encoding="utf-8") as fh:
        fh.write(src.replace(a, b))
    r = subprocess.run([sys.executable, "-P", "-m", "lane_center.net.tests.mutant", mod, p, "selftest"], capture_output=True, text=True)
    if r.returncode == 0:
        return name, "SURVIVED"
    if re.search(r"^AssertionError", r.stderr + r.stdout, re.M):                                # the selftest names the failure itself
        return name, "killed"
    return name, "CRASHED: " + (r.stderr.strip().splitlines() or ["no output"])[-1][:140]


def run_mutants(workers=4):
    left = []
    with tempfile.TemporaryDirectory() as tmp, cf.ThreadPoolExecutor(workers) as ex:
        for mod in (TC, PT):
            _, res = one((mod.rsplit(".", 1)[1], (mod, "unmutated", "def selftest():", "def selftest():"), tmp))
            assert res == "SURVIVED", f"an unmutated copy of {mod} fails its selftest: the launcher, not a mutant, makes the child fail"
        for name, res in ex.map(one, [(k, m, tmp) for k, m in enumerate(MUTANTS)]):
            print(f"{res:<12} {name}", flush=True)
            if res != "killed":
                left.append(name)
    print(f"{len(MUTANTS) - len(left)} of {len(MUTANTS)} killed", flush=True)
    return left


if __name__ == "__main__":
    run_selftests()
    if len(sys.argv) < 2 or sys.argv[1] != "selftests":
        left = MU.unless_passed("test_lane_tokcache", len(MUTANTS), run_mutants)
        assert not left, f"mutants survived or crashed: {left}"
    print("test_lane_tokcache ok")
