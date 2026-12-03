"""Spec test of stage 0 (`training/train/qgraph_train.py`, its gates `qgates.py`, the steps stage0 and tokens of `lane_train.py`) on real TRAIN / VAL frames,
CPU (forced: CUDA_VISIBLE_DEVICES is emptied before torch is imported), a small B' (width 16), a few steps; everything is written below a temporary run root
(BP.RUNS of this process), nothing under the real one.

    python -P -m lane_center.net.tests.test_qgraph_train          (with the module path: README.md; `research tests lane_center` runs it)

1. phases: every phase (1 - 7, 9) on two TRAIN frames gives a finite loss and a gradient on every tensor of the modules of v1's phase table (V1_TRAIN, a
   literal) and on no other; the frozen stages are v1's (V1_FROZEN).
2. order: `StepBatches` from step s are the batches of the order from step 0 at s (epochs included).
3. stage 0: the three parts of the base config (steps cut to 1 - 2, width 16) through `lane_train stage0`; a stop request written between two parts is obeyed
   by the next (exit 75); a planted failed gate (node precision 1.01 in E292's phase 3) ends the stage with exit GATE_EXIT and no model, the step's log.jsonl
   holds every phase keyed <part>.p<phase>; with the gate off the stage resumes (finished phases loaded, not trained again; a stored gate that could not be
   read is read again) and writes <run>/stage0/model.pt in the format of runs/e292_a_s<S> (state + args + steps), which `lane_net.load_b` loads strictly into
   a `LaneNet`; a finished part with another recipe is refused.
4. resume: phase 6 (it reads the simulated map) stopped by a CONTROL file in the step's folder (exit 75) and started again continues at the step it stopped
   with the same frames and maps, and ends with the weights of the same phase run without a stop, bit for bit.
5. tokens: the cache of that B' on four VAL frames (`lane_tokcache.build` into <run>/tokens) is read by `lane_ptok_data` through the run's ident, whose B' is
   the run's stage 0 (`lane_ptok_data.b_run`, `lane_dump.base_b`).
6. preemption (toy data): a SIGTERM to the process group of a `trainer.fit` over a data loader with two persistent workers and no worker_init_fn of its own
   (fit gives it `control.loader_worker_init`) stops it at its next step boundary (checkpoint, STOPPED, exit 75); when the fit has ended, by its end, the
   stop or a failure, none of its workers is alive (the fit ended them, before the exit's own clean-up), and a second fit on the same loader starts new ones;
   none hangs and no process of its group is left. The hold of SIGTERM while workers start (a race at the fork) is not tested here (trainkit's selftest has
   it for `control.opened`).
7. labels of their own (PLAN_split_spline P7): `QData(splits="parting", table="refined")` (its tables against the token cache's, the unmoved pixel targets, the held
   set of the parted store, the file of the fitted scales), the arguments --gt-splits / --gt-table (their recipe), and a run with them and `stage0.e271_from`
   through `lane_train stage0` (only the two B' parts train, on what QData is asked for; the parted lane GT must be stored, else the data parts are skipped).
8. the part e293 (PLAN_sigma_chain.md 6.5): phase 10 through the trainer's wiring (`phase_params`, `phase_loss`); the options and their refusals, the old recipes
   that still resume (`test_args`); lane_train's rules for the part, each with a mutant (`test_e293_rules`: off in the base config, `e292_from` replaces the parts
   before it, its `--resume-from`); and a run of the part from a finished B' with `e271_from` and `e292_from` (`test_e293`: only e293 trains, the old tensors of
   the pyramid are the B''s, the pixel scale moved, the checkpoint loads strictly into `build_b(pix_sigma=True)`); `--resume-from` loads every tensor of the model but
   the two of the pixel scale that the file lacks, and `build` refuses a checkpoint with a dropped or reshaped tensor (`test_resume_keys`, and in `test_e293`)."""
import argparse
import hashlib
import itertools
import json
import os
import signal
import subprocess
import sys
import tempfile
import time

# the CPU, also where a GPU is visible: the bit-exact resume holds on the CPU (GPU kernels may sum in another order)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np  # noqa: E402
import torch  # noqa: E402

import GtGenerator
from trainkit import control
from lane_center.evaluation import lane_dump as DU
from lane_center.net.loss import loss_qgraph as LQG
from lane_center.net.model import jtok as JT
from lane_center.net.model import lane_net as LN
from lane_center.net.model import qgraph as QG
from lane_center.net.prep import grid_data as GD
from lane_center.net.prep.errors import LaneError
from lane_center.net.prep import lane_gt_data as LD
from lane_center.net.prep import lane_ptok_data as LP
from lane_center.net.prep import lane_tok_data as LTD
from lane_center.net.prep import lane_table as LTB
from lane_center.net.prep import lane_tokcache as LC
from lane_center.net.prep import qraster as QR
from lane_center.net.prep import qtargets as QTG
from lane_center.net.tests.test_qgraph import killed, mutated
from lane_center.training import bflc_paths as BP
from lane_center.training.train import lane_train as LT
from lane_center.training.train import qgates as QGt
from lane_center.training.train import qgraph_train as QT

BASE = json.load(open(os.path.join(BP.ROOT, "training", "configs", "base.json"), encoding="utf-8"))
SMALL = dict(gate_n=2, fit_n=4, workers=0)                                  # the VAL frames of a gate, the TRAIN frames of the E271 threshold, loader workers
GRID = ("stem", "e1", "e2", "e3", "d2", "d1", "d0", "out")                  # the modules of the E271 grid head
# v1's phase table (bev_fusion_lane_center/net/model/qgraph.py of the tag v1): the modules a phase trains, the stages it runs frozen
V1_TRAIN = {1: GRID, 2: ("pyr",), 3: ("nodes",), 4: ("links",), 5: ("nodes",), 6: ("menc", "asg"), 7: ("pyr", "nodes", "links", "menc", "asg"),
            9: ("nodes", "links", "menc", "asg")}
V1_FROZEN = {2: (), 3: ("pyr",), 4: ("pyr", "nodes"), 5: ("pyr", "links"), 6: ("pyr", "nodes", "links"), 7: (), 9: ("pyr",)}
BASE_PARTS = ("e271", "e273", "e292")                                       # the parts of stage 0 that the base config runs (e293 is off while its phases are empty)


def expect_exit(code, fn):
    try:
        fn()
    except SystemExit as e:
        assert e.code == code, f"exit {e.code}, want {code}"
        return
    raise AssertionError(f"no exit {code}")


def test_phases():
    torch.manual_seed(0)
    gb = GD.collate([GD.GridData("train", ks=[k])[0] for k in (0, 1)])
    ds = LD.QData("train", ks=list(range(4)), map_mode="train")
    qb = LD.collate([ds[0], ds[1]])
    # the stored fitted scales are the per-item fit, and an item reads them when they are there
    token = ds.tokens[int(ds.bd.rows[ds.ks[0]])]
    live = LD.QData("train", ks=list(range(4)), map_mode="train", map_seed=0)
    live.scales = {}
    assert np.array_equal(LD._scales_of(token)[1], live[(0, 0)]["lk_scale"].numpy(), equal_nan=True), "the stored scales differ from the per-item fit"
    live.scales = {token: np.full_like(live[(0, 0)]["lk_scale"].numpy(), 0.5)}
    assert bool((live[(0, 0)]["lk_scale"] == 0.5).all()), "an item does not read the stored scales"
    assert LD.scales_path().endswith(".pkl") and GtGenerator.lane_signature() in LD.scales_path(), LD.scales_path()
    # the stored GT's file keeps its name (every stored run reads it): the lane signature and the hash of qtargets.py
    assert LD.scales_path() == f"{BP.DATA}/cache/long_scales_{GtGenerator.sparse_signature()}_{hashlib.sha256(open(QTG.__file__, 'rb').read()).hexdigest()[:12]}.pkl"
    assert {k: QG.PHASE_FROZEN[k] for k in V1_FROZEN} == V1_FROZEN, f"the frozen stages of the phases are not v1's: {QG.PHASE_FROZEN}"
    assert QG.PHASE_FROZEN[10] == () and set(QG.PHASE_FROZEN) == set(V1_FROZEN) | {10}, "E293: phase 10 freezes by requires_grad, not by stage"
    grid, b = QT.build(QT.parse_args(["--name", "x", "--phases", "1", "--width", "16"]))[0], LN.build_b(dict(width=16, soft_nms=["mnms", 1.75, 0.1]))
    for k in (1, 2, 3, 4, 5, 6, 7, 9):
        m, batch = (grid, gb) if k == 1 else (b, qb)
        m.zero_grad(set_to_none=True)
        QT.phase_params(m, k)
        loss, info = QT.phase_loss(k, "cpu")(m, batch)
        assert torch.isfinite(loss), (k, info)
        loss.backward()
        got = {n for n, p in m.named_parameters() if p.grad is not None and torch.isfinite(p.grad).all()}
        want = {n for n, _ in m.named_parameters() if n.split(".")[0] in V1_TRAIN[k]}
        assert got == want, f"phase {k}: the modules of v1's table {V1_TRAIN[k]}: no gradient on {sorted(want - got)[:5]}, one outside them on {sorted(got - want)[:5]}"
        print(f"phase {k}: loss {float(loss):.3f}, a gradient on every tensor of {V1_TRAIN[k]} ({len(want)}) and no other")
    test_pos(grid, b, gb, qb)
    test_phase10(qb)


def test_phase10(qb):
    """E293: phase 10 through the trainer's wiring (`build`, `phase_params`, `phase_loss`): the arguments build the pyramid with the pixel scale, the phase trains
    exactly its two tensors (a gradient on each), the pixel scale's NLL is in the loss with the weight of --pix-nll-weight and not without --pix-sigma"""
    a = QT.parse_args(["--name", "x", "--phases", "10", "--pix-sigma", "1", "--width", "16", "--head", "runs/e271_a_s0/model.pt"])
    m = LN.build_b(dict(width=16, soft_nms=a.soft_nms, pix_sigma=bool(a.pix_sigma)))
    ps = QT.phase_params(m, 10)
    want = {n for n, p in m.named_parameters() if p.requires_grad}
    assert len(want) == len(ps) == 2 and want == {"pyr.logb1.weight", "pyr.logb1.bias"}, sorted(want)
    loss, info = QT.phase_loss(10, "cpu", a.pos, a.pix_nll_weight if a.pix_sigma else 0.0, a.nll_beta)(m, qb)
    loss.backward()
    got = {n for n, p in m.named_parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0}
    assert got == want and "px_pix_nll" in info, (sorted(want - got), sorted(info))
    assert "px_pix_nll" not in QT.phase_loss(10, "cpu", a.pos, 0.0, a.nll_beta)(m, qb)[1], "the pixel scale's NLL is in the loss without --pix-sigma"
    print("phase 10: the trainer's wiring trains the two tensors of logb1 and no other, the pixel scale's NLL is in the loss")


def args_refused(qt):
    """E293, `parse_args`: the defaults (the old recipes), phase 10 and its steps and rate, the refusals: phase 10 with no pixel scale or no NLL weight for it, the
    pixel scale with the E271 grid head, a negative weight or beta"""
    d = qt.parse_args(["--name", "x"])
    assert (d.pix_sigma, d.pix_nll_weight, d.nll_beta) == (0, 0.1, 0.5) and qt.STEPS[10] == 1500 and qt.LR[10] == 1e-3
    ok = qt.parse_args(["--name", "x", "--phases", "10", "3", "--pix-sigma", "1"])
    assert (ok.steps, ok.pix_sigma) == ([1500, 6000], 1) and qt.parse_args(["--name", "x", "--phases", "10", "--pix-sigma", "1"]).steps == [1500]
    for bad, text in ((["--phases", "10", "3"], "nothing to train"), (["--phases", "1", "--pix-sigma", "1"], "phase 1"), (["--phases", "10", "--pix-sigma", "1", "--pix-nll-weight", "0"],
                                                                                                                      "leaves the loss without it"),
                      (["--pix-nll-weight", "-0.1"], "not below 0"), (["--nll-beta", "-1"], "not below 0")):
        try:
            qt.parse_args(["--name", "x"] + bad)
        except LaneError as e:
            assert text in str(e), (bad, e)
        else:
            raise RuntimeError(f"{bad} was accepted")


def recipe_resumes(qt):
    """E293, `check_start`: a recipe written before the pixel scale (none of its three keys) resumes with the defaults and is refused with any of the three changed; a
    recipe with the pixel scale is refused by one without it"""
    base = vars(qt.parse_args(["--name", "x"]))
    new = ("pix_sigma", "pix_nll_weight", "nll_beta")
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "recipe.json"), "w", encoding="utf-8") as fh:
            json.dump({k: base[k] for k in qt.RECIPE if k not in new}, fh)
        qt.check_start(base, d)
        for other in (dict(pix_sigma=1), dict(pix_nll_weight=0.2), dict(nll_beta=0.25)):
            try:
                qt.check_start(dict(base, **other), d)
            except LaneError as e:
                assert "another recipe" in str(e), e
            else:
                raise RuntimeError(f"a part written before E293 was resumed with {other}")
        with open(os.path.join(d, "recipe.json"), "w", encoding="utf-8") as fh:
            json.dump({k: dict(base, pix_sigma=1)[k] for k in qt.RECIPE}, fh)
        qt.check_start(dict(base, pix_sigma=1), d)
        try:
            qt.check_start(base, d)
        except LaneError:
            return
        raise RuntimeError("a part with the pixel scale was resumed without it")


def test_args():
    args_refused(QT)
    recipe_resumes(QT)
    killed("phase 10 without a pixel scale accepted", args_refused, mutated(QT.__file__, ("if 10 in a.phases and not a.pix_sigma:", "if False:")))
    killed("phase 10 without an NLL weight accepted", args_refused, mutated(QT.__file__, ("if 10 in a.phases and a.pix_nll_weight <= 0:", "if False:")))
    killed("old recipes: pix_sigma default 1", recipe_resumes, mutated(QT.__file__, ("gt_table=None, pix_sigma=0,", "gt_table=None, pix_sigma=1,")))
    killed("pix_sigma not in the recipe", recipe_resumes, mutated(QT.__file__, ('"gt_table", "pix_sigma", "pix_nll_weight",', '"gt_table", "pix_nll_weight",'),
                                                                 ("gt_table=None, pix_sigma=0,", "gt_table=None,")))
    print("e293 options: the defaults are the old recipes (an old recipe.json resumes), phase 10 without the pixel scale or its NLL weight and the pixel scale with the "
          "grid head are refused, each of the three keys in the recipe; 4 mutants fail")


def resume_keys(qt):
    """review S3, `resume_tensors` (the tensors that --resume-from loads): a B' file of before into a model with the pixel scale leaves out exactly the two tensors of
    the addition; a file with the addition loads it; a model without it loads every tensor; a model tensor that is missing from the file or has another shape
    (also one of the addition) is refused, with and without the pixel scale (the old code loaded the rest and trained on a partly random B')"""
    mk = lambda ps: LN.build_b(dict(width=16, soft_nms=["mnms", 1.75, 0.1], pix_sigma=ps)).state_dict()  # noqa: E731
    old, new = mk(False), mk(True)
    assert set(new) - set(old) == set(qt.PIX_KEYS) == {"pyr.logb1.weight", "pyr.logb1.bias"}
    fit = qt.resume_tensors(new, old, "old")
    assert set(fit) == set(old) and set(new) - set(fit) == set(qt.PIX_KEYS)
    assert set(qt.resume_tensors(old, old, "old")) == set(old) and set(qt.resume_tensors(new, new, "new")) == set(new)
    assert set(qt.resume_tensors(old, new, "new")) == set(old), "a model without the pixel scale loads a file that has it (the extra tensors stay out)"
    pyr, links = (next(k for k in sorted(old) if k.startswith(p)) for p in ("pyr.", "links."))

    def refused(own, sd, key):
        try:
            qt.resume_tensors(own, sd, "drift.pt")
        except LaneError as e:
            assert key in str(e), (key, e)
            return
        raise RuntimeError(f"a checkpoint without / with another shape of {key} was accepted")
    for own, file in ((old, old), (new, old), (new, new)):
        for key in (pyr, links):
            refused(own, {k: v for k, v in file.items() if k != key}, key)                               # a tensor dropped
            refused(own, dict(file, **{key: file[key].reshape(-1)[:-1]}), key)                           # a tensor of another shape
    refused(new, dict(old, **{qt.PIX_KEYS[0]: new[qt.PIX_KEYS[0]].reshape(-1)}), qt.PIX_KEYS[0])    # the addition of another shape


def test_resume_keys():
    resume_keys(QT)
    killed("no check", resume_keys, mutated(QT.__file__, ("    if left:\n", "    if False:\n")))
    killed("the addition may be missing whatever it is", resume_keys, mutated(QT.__file__, ("- {k for k in PIX_KEYS if k not in sd}", "- set(PIX_KEYS)")))
    killed("the addition is never missing", resume_keys, mutated(QT.__file__, ("- {k for k in PIX_KEYS if k not in sd}", "- set()")))
    print("resume keys: a B' of before leaves out the two tensors of the pixel scale and nothing else; a dropped or reshaped tensor is refused; 3 mutants fail")


def test_pos(grid, b, gb, qb):
    """D175: --pos lateral reaches the position terms of every phase (the grid head's L_off in phase 1; qgraph_loss, whose own test follows it into the pixel
    map and the node head); a recipe written before D175 (no pos) is the L1's"""
    seen, keep_g, keep_q = [], QT.GL.grid_loss, LQG.qgraph_loss
    spy = lambda fn, what: lambda *a, **kw: seen.append((what, kw.get("pos", "l1"))) or fn(*a, **kw)  # noqa: E731
    try:
        QT.GL.grid_loss, LQG.qgraph_loss = spy(keep_g, "grid"), spy(keep_q, "qgraph")
        assert QT.parse_args(["--name", "x"]).pos == "l1"
        for k in (1, 2, 3, 9):
            m, batch = (grid, gb) if k == 1 else (b, qb)
            QT.phase_params(m, k)
            for pos in ("lateral", "l1"):
                seen.clear()
                QT.phase_loss(k, "cpu", QT.parse_args(["--name", "x", "--pos", pos]).pos)(m, batch)
                # phase 1: the grid head's loss; the others: qgraph_loss (which calls the pixel map's grid_loss in phases 2 and 7)
                assert seen[0] == ("grid" if k == 1 else "qgraph", pos) and {p for _, p in seen} == {pos}, (k, pos, seen)
    finally:
        QT.GL.grid_loss, LQG.qgraph_loss = keep_g, keep_q
    with tempfile.TemporaryDirectory() as d:
        a = vars(QT.parse_args(["--name", "x"]))
        with open(os.path.join(d, "recipe.json"), "w", encoding="utf-8") as fh:
            json.dump({k: a[k] for k in QT.RECIPE if k != "pos"}, fh)
        QT.check_start(a, d)
        try:
            QT.check_start(dict(a, pos="lateral"), d)
            raise RuntimeError("a part written with the L1 was resumed with the lateral loss")
        except LaneError as e:
            assert "another recipe" in str(e), e
    print("pos: 'lateral' reaches the loss of phases 1, 2, 3, 9; an old recipe without pos is the L1's")


def test_labels():
    """PLAN_split_spline P7, the data and the trainer's arguments: `QData(splits="parting")` reads the parted lane GT and `QData(table="refined")` makes the node
    table from `lane_table.events_apart` with the fine handle scales (as the token cache does), the stored GT unchanged otherwise; --gt-splits / --gt-table
    are part of a part's recipe (an old recipe has none) and the E271 phase refuses them -> False when this machine has no parted lane GT"""
    a = QT.parse_args(["--name", "x", "--gt-splits", "parting", "--gt-table", "refined"])
    assert (a.gt_splits, a.gt_table) == ("parting", "refined") and QT.parse_args(["--name", "x"]).gt_splits == "joint" and QT.parse_args(["--name", "x"]).gt_table is None
    for bad in (["--phases", "1", "--gt-splits", "parting"], ["--phases", "1", "--gt-table", "refined"]):
        try:
            QT.parse_args(["--name", "x"] + bad)
            raise RuntimeError(f"{bad}: the grid head has no labels of its own, accepted")
        except LaneError as e:
            assert "phase 1" in str(e), e
    with tempfile.TemporaryDirectory() as d:
        base = vars(QT.parse_args(["--name", "x"]))
        with open(os.path.join(d, "recipe.json"), "w", encoding="utf-8") as fh:
            json.dump({k: base[k] for k in QT.RECIPE if k not in ("gt_splits", "gt_table")}, fh)        # written before D188 / D198
        QT.check_start(base, d)
        for other in (dict(gt_splits="parting"), dict(gt_table="refined")):
            try:
                QT.check_start(dict(base, **other), d)
                raise RuntimeError(f"a part written on the stored GT was resumed with {other}")
            except LaneError as e:
                assert "another recipe" in str(e), e
    for other in (dict(splits="middle"), dict(table="coarse")):
        try:
            LD.QData("train", ks=[0], held=False, **other)
            raise RuntimeError(f"{other} accepted")
        except LaneError as e:
            assert "gt " in str(e), e
    if not GtGenerator.parted_lane_tokens():
        print("labels: the arguments are checked; the data part is skipped, no parted lane GT is stored on this machine")
        return False
    keep = BP.DATA
    with tempfile.TemporaryDirectory() as tmpdata:
        BP.DATA = tmpdata                                         # no file of fitted scales anywhere (scales_path): every item fits its own, the real data is not touched
        try:
            return labels_data(tmpdata)
        finally:
            BP.DATA = keep


def labels_data(tmpdata):
    """the data part of `test_labels`: the items against the token cache's table, the unmoved pixel targets, the held set, the file of the fitted scales"""
    ks = list(range(8))
    arms = {"joint": {}, "refined": dict(table="refined"), "parting": dict(splits="parting")}
    ds = {n: LD.QData("train", ks=ks, map_mode="train", **kw) for n, kw in arms.items()}
    assert all(d.missing == 0 for d in ds.values()), {n: d.missing for n, d in ds.items()}
    assert all(d.scales == {} for d in ds.values()), "a file of fitted scales was found in the empty data folder"
    moved = 0
    for i in ks:
        token = ds["joint"].tokens[int(ds["joint"].bd.rows[ds["joint"].ks[i]])]
        g = {"joint": GtGenerator.load_lane(token), "parting": GtGenerator.load_parted_lane(token)}
        for name, gr, refined in (("joint", "joint", False), ("refined", "joint", True), ("parting", "parting", True)):
            item = ds[name][i]
            tab = LTB.events_apart(g[gr], QTG.RES) if refined else (g[gr], dict(moved=[]))
            nt = QTG.node_table(tab[0])
            want = QTG.grid_targets(nt)
            for n in ("exists", "flags", "offset", "dirv", "sstart", "piece", "uout", "uin"):
                assert np.array_equal(item[n].numpy(), want[n], equal_nan=True), f"{name} frame {i}: {n} is not the table of {gr} ({'refined' if refined else 'as stored'})"
            lk, lk_long = QTG.link_array(nt)
            assert np.array_equal(item["lk"].numpy(), lk) and np.array_equal(item["lk_long"].numpy(), lk_long), f"{name} frame {i}: the links"
            if refined:
                assert np.array_equal(item["lk_scale"].numpy(), LTB.fit_scales(nt).astype(np.float32), equal_nan=True), f"{name} frame {i}: the fine handle scales"
            assert item["n_pieces"] == len(g[gr]["pieces"]), f"{name} frame {i}: the pieces of the map targets are those of {gr}"
            # what the token cache makes of the same graph (`lane_tok_data.frame_table`): the links between the cells, the scales, the piece of every cell
            ft = LTD.frame_table(g[gr], QTG.RES, refined=refined)
            cells = np.concatenate([ft["cell"][ft["src"]], ft["cell"][ft["dst"]]], 1)
            assert np.array_equal(item["lk"].numpy(), cells), f"{name} frame {i}: the links are not the token cache's"
            assert np.array_equal(item["lk_scale"].numpy(), ft["scale"].astype(np.float32), equal_nan=True), f"{name} frame {i}: the scales are not the token cache's"
            piece = np.full((QTG.N, QTG.N), -1)
            piece[tuple(ft["cell"].T)] = ft["piece"]
            assert np.array_equal(item["piece"].numpy(), piece), f"{name} frame {i}: the piece of the cells is not the token cache's"
        moved += int(not np.array_equal(ds["parting"][i]["flags"].numpy(), ds["refined"][i]["flags"].numpy()))
    assert moved, "the parted GT's node flags equal the stored GT's on eight frames: the labels did not change"
    # `events_apart` moves an event for the node table only: the pixel targets keep the graph's own events. In the real data it moves window points only, which
    # `events1` does not draw, so this is decided with a stand-in that shifts every event by 1.5 m (a frame whose events1 is not empty)
    wide = LD.QData("train", ks=list(range(80)), map_mode="train", splits="parting")
    for apart in range(len(wide)):
        g_i = GtGenerator.load_parted_lane(wide.tokens[int(wide.bd.rows[wide.ks[apart]])])
        if np.asarray(QR.pixel_targets(g_i, dilate=2.0)["events1"]).any():
            break
    else:
        raise AssertionError("no frame with an event in the event heat maps in 80 frames")
    want_ev = np.asarray(QR.pixel_targets(g_i, dilate=2.0)["events1"])
    base_item, real_apart = wide[apart], LTB.events_apart
    LTB.events_apart = lambda g, res: (dict(g, events=[dict(e, pos=np.asarray(e["pos"], float) + 1.5) for e in g["events"]]), dict(moved=[1.5], left=0))
    try:
        shifted = wide[apart]
    finally:
        LTB.events_apart = real_apart
    assert np.array_equal(shifted["events1"].numpy(), want_ev), f"frame {apart}: the event heat maps are not drawn from the unmoved graph"
    assert not np.array_equal(shifted["offset"].numpy(), base_item["offset"].numpy(), equal_nan=True), f"frame {apart}: the node table did not follow the moved events"
    # the held set: a TRAIN set that lacks a parted graph is shorter, and the trainer's strict mode refuses it
    real, first = GtGenerator.parted_lane_tokens, ds["parting"].tokens[int(ds["parting"].bd.rows[ds["parting"].ks[0]])]
    GtGenerator.parted_lane_tokens = lambda *a, **k: real(*a, **k) - {first}
    try:
        cut = LD.QData("train", ks=ks, map_mode="train", splits="parting")
        assert cut.missing == 1 and len(cut) == 7 and LD.QData("train", ks=ks, map_mode="train").missing == 0, (cut.missing, len(cut))
        try:
            LD.QData("train", ks=ks, map_mode="train", splits="parting", strict=True)
            raise RuntimeError("a parted TRAIN set with a frame less was accepted in the strict mode")
        except FileNotFoundError as e:
            assert "parted" in str(e) and GtGenerator.parted_lane_signature() in str(e), e
    finally:
        GtGenerator.parted_lane_tokens = real
    # the file of the fitted scales: a path per label set, built for the held frames, read by the items
    paths = {LD.scales_path("joint", False), LD.scales_path("joint", True), LD.scales_path("parting", True)}
    assert len(paths) == 3 and all(p.startswith(tmpdata) for p in paths) and GtGenerator.parted_lane_signature() in LD.scales_path("parting", True), paths
    tokens = {ds["parting"].tokens[int(ds["parting"].bd.rows[ds["parting"].ks[i]])] for i in range(6)}
    GtGenerator.parted_lane_tokens = lambda *a, **k: tokens
    try:
        p = LD.build_scales(2, lambda *a: None, splits="parting", refined=True)
    finally:
        GtGenerator.parted_lane_tokens = real
    import pickle
    got = pickle.load(open(p, "rb"))
    assert p == LD.scales_path("parting", True) and set(got) == tokens, (p, sorted(got))
    for i in range(6):                  # the file's numbers are the per-item fit of the same label set (ds was made before the file existed: its items fit their own)
        t = ds["parting"].tokens[int(ds["parting"].bd.rows[ds["parting"].ks[i]])]
        assert got[t].dtype == np.float32 and np.array_equal(got[t], ds["parting"][i]["lk_scale"].numpy(), equal_nan=True), f"the scales' file differs from the per-item fit of frame {i}"
    # the stored splits with the refined table (E453's control): the same, and the feature file's TEST rows are not asked for
    vt, val_rows = json.load(open(f"{LD.FR.D}/feats/val_tokens.json")), {int(r) for r in LD.FR.Frames("val_clean").rows}
    test_token = next(vt[r] for r in range(len(vt)) if r not in val_rows)
    real_joint = GtGenerator.lane_tokens
    GtGenerator.lane_tokens = lambda *a, **k: tokens | {test_token}
    try:
        pj = LD.build_scales(2, lambda *a: None, splits="joint", refined=True)
    finally:
        GtGenerator.lane_tokens = real_joint
    gj = pickle.load(open(pj, "rb"))
    assert pj == LD.scales_path("joint", True) and set(gj) == tokens and test_token not in gj, (pj, sorted(gj), test_token)
    for i in range(6):
        t = ds["refined"].tokens[int(ds["refined"].bd.rows[ds["refined"].ks[i]])]
        assert gj[t].dtype == np.float32 and np.array_equal(gj[t], ds["refined"][i]["lk_scale"].numpy(), equal_nan=True), f"the stored-splits file differs from the per-item fit of frame {i}"
    token0 = ds["parting"].tokens[int(ds["parting"].bd.rows[ds["parting"].ks[0]])]
    planted = np.where(np.isnan(got[token0]), np.nan, 0.5).astype(np.float32)
    pickle.dump({**got, token0: planted}, open(p, "wb"))
    read = LD.QData("train", ks=ks, map_mode="train", splits="parting")
    assert token0 in read.scales and np.array_equal(read[0]["lk_scale"].numpy(), planted, equal_nan=True), "an item did not read the file of the fitted scales"
    print(f"labels: --gt-splits / --gt-table in the recipe, QData's parted and refined labels are the token cache's tables of the GT tool's graphs ({moved} of 8 frames differ "
          f"from the stored GT's; frame {apart} has a moved event and keeps the unmoved pixel targets), the held set follows the parted store, the scales have a file per label set")
    return True


def test_order():
    full = list(itertools.islice(QT.StepBatches(10, 3, 7), 9))
    assert all(len(set(sum(full[e * 3:(e + 1) * 3], []))) == 9 for e in range(3)) and full[0] != full[3], "an epoch is three batches without repeats, a new order each epoch"
    for s in (1, 3, 5):
        assert list(itertools.islice(QT.StepBatches(10, 3, 7, start=s), 4)) == full[s:s + 4], s


def small_cfg(name, e292_gate):
    """the base config with stage 0 on, width 16, 1 - 2 steps per phase, no loader workers"""
    s0 = {p: dict(BASE["stage0"][p], width=16, workers=0, bs=2, steps=[2 if p == "e271" else 1] * len(BASE["stage0"][p]["phases"])) for p in LT.STAGE0}
    s0["e292"].update(e292_gate)
    return dict(BASE, name=name, seed=0, out_root=BP.RUNS, stage0=dict(s0, enabled=1), tokens=dict(BASE["tokens"], enabled=1, workers=0))


def run_stage0(tmp, cfg):
    p = os.path.join(tmp, "cfg.json")
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh)
    return LT.main(["stage0", p])


def test_stage0(tmp):
    keep = QT.main
    trained, stop_after = [], [None]

    def small_main(argv, step_dir):
        a = QT.parse_args(argv)
        trained.append(a.name)
        out = QT.train(a, BP.RUNS, step_dir, **SMALL)
        if a.name.endswith(f"/{stop_after[0]}"):
            # as the worker writes it while a part ends (its gate, the next part's build)
            control.request_stop(step_dir, "test: between two parts")
        return out
    try:
        QT.main = small_main
        stop_after[0] = "e271"                                                                # a stop between two parts is obeyed by the next part
        expect_exit(control.EXIT_STOPPED, lambda: run_stage0(tmp, small_cfg("E1.stop_s0", dict(gate_phases=[]))))
        assert trained == ["E1.stop_s0/stage0/e271", "E1.stop_s0/stage0/e273"] and not os.path.exists(os.path.join(BP.RUNS, "E1.stop_s0", "stage0", "e273", "p2", "ckpt.pt"))
        assert os.path.exists(os.path.join(BP.RUNS, "E1.stop_s0", "stage0", "STOPPED")), "the stop between two parts was not obeyed"
        stop_after[0], trained[:] = None, []
        # E292 with the lateral position loss (D175): the config's pos reaches the part, its recipe and its node gate
        expect_exit(QT.GATE_EXIT, lambda: run_stage0(tmp, small_cfg("E1.s0_s0", dict(gate_phases=[3], gate_node_prec=1.01, pos="lateral"))))
        run = os.path.join(BP.RUNS, "E1.s0_s0", "stage0")
        assert not os.path.exists(os.path.join(run, "model.pt")) and not os.path.exists(os.path.join(run, "e292", "model.pt")), "a failed gate wrote a model"
        status = os.path.join(run, "e292", "p3", "status.json")
        g3 = json.load(open(status))["gate"]
        assert "node precision within 2 m" in g3["why"] and "across the line" in g3["why"] and "pos_err_lat_med" in g3, g3
        assert json.load(open(os.path.join(run, "e292", "recipe.json")))["pos"] == "lateral" and json.load(open(os.path.join(run, "e273", "recipe.json")))["pos"] == "l1"
        assert "position loss lateral" in open(os.path.join(run, "e292", "p3", "train.log")).read()
        rows = [json.loads(line) for line in open(os.path.join(run, "log.jsonl"))]
        assert {(r["part"], r["phase"]) for r in rows} == {("e271", 1)} | {("e273", k) for k in range(2, 8)} | {("e292", 3)} and any(r.get("e292.p3.gate_pass") == 0.0 for r in rows)
        gr = next(r for r in rows if "e292.p3.gate_pass" in r)                               # the gate's numbers in the row (a card's kill rule reads them)
        assert gr["e292.p3.gate_node_f1"] == g3["node_f1"] and "e292.p3.gate_pos_err_lat_med" in gr, gr
        assert all(isinstance(r["e273.p7.total"], float) for r in rows if (r["part"], r["phase"]) == ("e273", 7) and "e273.p7.gate_pass" not in r), "a row's numbers are keyed <part>.p<phase>"
        st = json.load(open(status))
        st["gate"] = {"pass": False, "why": QGt.UNREAD + ": planted (an OOM in the gate)"}
        json.dump(st, open(status, "w"))
        mtime = os.path.getmtime(os.path.join(run, "e273", "p7", "model.pt"))
        assert run_stage0(tmp, small_cfg("E1.s0_s0", dict(gate_phases=[], pos="lateral"))) == 0
        assert trained == ["E1.s0_s0/stage0/" + p for p in BASE_PARTS] + ["E1.s0_s0/stage0/e292"], trained       # the part e293 is off in the base config
        assert os.path.getmtime(os.path.join(run, "e273", "p7", "model.pt")) == mtime, "a finished part was trained again"
        assert not json.load(open(status))["gate"]["why"].startswith(QGt.UNREAD), "a gate that could not be read was not read again on the restart"
        refused = small_cfg("E1.s0_s0", dict(gate_phases=[], pos="lateral"))
        refused["stage0"]["e292"]["bs"] = 3
        try:
            QT.train(QT.parse_args(LT.stage0_args(refused, "e292")), BP.RUNS, **SMALL)
            raise RuntimeError("a finished part with another recipe was accepted")
        except LaneError as e:
            assert "another recipe" in str(e), e
        # P7: a run with labels of its own and a finished E271 head of another run: only the two B' parts train, on the labels, from that head
        # (E453's two arms: the parted splits with the refined table, and the stored splits with the refined table)
        if not GtGenerator.parted_lane_tokens():
            print("stage 0 with labels of its own: skipped, no parted lane GT is stored on this machine")
        for name, labels, want in (("E1.p_s0", dict(gt_splits="parting", gt_table="refined"), ("parting", "refined", True)),
                                   ("E1.t_s0", dict(gt_table="refined"), ("joint", "refined", False))):
            if want[0] == "parting" and not GtGenerator.parted_lane_tokens():
                continue
            cfg = small_cfg(name, dict(gate_phases=[]))
            cfg.update(labels)
            cfg["stage0"]["e271_from"] = "runs/E1.s0_s0/stage0/e271"
            trained[:] = []
            real_qdata, real_scales, asked, built = LD.QData, LD.build_scales, [], []             # what the trainer really builds its data and the scales' file with
            LD.QData = lambda *a, **k: asked.append((a, k)) or real_qdata(*a, **k)
            LD.build_scales = lambda *a, **k: built.append(k)                                     # (the real one fits 9287 frames: tested apart in test_labels)
            try:
                assert run_stage0(tmp, cfg) == 0 and trained == [f"{name}/stage0/e273", f"{name}/stage0/e292"], trained
            finally:
                LD.QData, LD.build_scales = real_qdata, real_scales
            assert built == [dict(splits=want[0], refined=True)] * 2, built
            train_asked = [k for a, k in asked if a and a[0] == "train"]
            assert len(train_asked) == 2 and all((k.get("splits"), k.get("table"), k.get("strict")) == want for k in train_asked), train_asked
            assert all(k.get("splits", "joint") == "joint" and k.get("table") is None for a, k in asked if a and a[0] != "train"), "a gate read the run's labels"
            own = os.path.join(BP.RUNS, name, "stage0")
            assert not os.path.exists(os.path.join(own, "e271")), "the E271 part was trained although e271_from names one"
            for part in ("e273", "e292"):
                rec = json.load(open(os.path.join(own, part, "recipe.json")))
                assert (rec["gt_splits"], rec["gt_table"], rec["head"]) == (want[0], "refined", "runs/E1.s0_s0/stage0/e271/model.pt"), (part, rec)
                assert f"labels of their own (as the data loader has them): splits {want[0]}, table refined" in open(os.path.join(own, part, "train.log")).read(), part
            assert os.path.exists(os.path.join(own, "model.pt")), "the stage wrote no model"
    finally:
        QT.main = keep
    ck = LN.load_checkpoint(os.path.join(run, "model.pt"))
    assert sorted(ck) == ["args", "state", "steps"] and ck["steps"] == {3: 1, 4: 1, 5: 1, 6: 1, 9: 1} and ck["args"]["soft_nms"] == ["mnms", 1.75, 0.1]
    assert ck["args"]["pos"] == "lateral"
    net = LN.LaneNet(LN.load_b(run), K=512)                                                   # load_b: strict
    assert net.b.mnms == (1.75, 0.1) and set(net.b.state_dict()) == set(ck["state"])
    with open(os.path.join(run, "e292", "model.pt"), "rb") as a, open(os.path.join(run, "model.pt"), "rb") as b:
        assert a.read() == b.read(), "stage0/model.pt is the last part's, byte for byte"
    print("stage 0: three parts, a failed gate exits", QT.GATE_EXIT, "and the resumed stage writes a model.pt that LaneNet loads strictly")
    return run


def e293_rules(lt):
    """lane_train's rules for the part e293 (`runs_part`, `stage0_args`; pure functions of a config): off in the base config (the three parts run as before); with
    `e271_from` the grid head is not trained; with `e292_from` only e293 runs, from that run's model.pt and the E271 head; without it from the part before"""
    cfg = dict(BASE, name="E1.a_s1", seed=1, out_root=BP.RUNS)
    on = dict(cfg, stage0=dict(BASE["stage0"], enabled=1))
    parts = lambda c: [p for p in lt.STAGE0 if lt.runs_part(c, p)]  # noqa: E731
    assert lt.STAGE0 == BASE_PARTS + ("e293",) and parts(on) == list(BASE_PARTS), "the base config does not run the three parts of before"
    e293 = dict(BASE["stage0"]["e293"], phases=[10, 3], steps=[1500, 3000], pix_sigma=1)
    chain = dict(cfg, stage0=dict(BASE["stage0"], enabled=1, e271_from="runs/e271_a_s{seed}", e293=e293))
    assert parts(chain) == ["e273", "e292", "e293"], parts(chain)
    own = dict(chain, stage0=dict(chain["stage0"], e292_from="runs/e292_a_s{seed}"))
    assert parts(own) == ["e293"] and lt.e292_from(own) == "runs/e292_a_s1" and lt.e292_from(chain) is None, parts(own)
    a, c = lt.stage0_args(own, "e293"), lt.stage0_args(chain, "e293")
    assert a[a.index("--resume-from") + 1] == "runs/e292_a_s1/model.pt" and a[a.index("--head") + 1] == "runs/e271_a_s1/model.pt", a
    assert c[c.index("--resume-from") + 1] == "runs/E1.a_s1/stage0/e292/model.pt" and a[a.index("--name") + 1] == "E1.a_s1/stage0/e293", c
    assert a[a.index("--phases") + 1:a.index("--phases") + 3] == ["10", "3"] and a[a.index("--pix-sigma") + 1] == "1", a
    assert "--pix-sigma" not in lt.stage0_args(on, "e292"), "a null key of the config reached an old part"


def test_e293_rules():
    e293_rules(LT)
    killed("skip rule inverted", e293_rules, mutated(LT.__file__, ('return bool(((cfg.get("stage0") or {}).get(part) or {}).get("phases"))',
                                                                  'return not bool(((cfg.get("stage0") or {}).get(part) or {}).get("phases"))')))
    killed("e292_from does not replace the parts", e293_rules, mutated(LT.__file__, ('    if part in ("e273", "e292"):\n        return not e292_from(cfg)', "    if part in ():\n        return True")))
    killed("resume from the own e292 folder", e293_rules, mutated(LT.__file__, ('if part == "e293" and e292_from(cfg):', "if False:")))
    print("e293 rules: off in the base config, e292_from replaces the parts before it and is its --resume-from; 3 mutants fail")


def test_e293(tmp, base_run):
    """a run of the part from a finished B' (`base_run`, the run of `test_stage0`) with `e271_from` and `e292_from`: refused before any part when e292_from has no
    e271_from, a finished B', or e293 has no phases; then only e293 trains (phases 10 and 3), from that B', on the E271 head of e271_from"""
    cfg = small_cfg("E1.c_s0", dict(gate_phases=[]))
    cfg["stage0"]["e271_from"] = "runs/E1.s0_s0/stage0/e271"
    cfg["stage0"]["e292_from"] = "runs/E1.s0_s0/stage0"
    cfg["stage0"]["e293"] = dict(BASE["stage0"]["e293"], width=16, workers=0, bs=2, phases=[10, 3], steps=[1, 1], pix_sigma=1, gate_phases=[])
    trained, keep = [], QT.main

    def small_main(argv, step_dir):
        a = QT.parse_args(argv)
        trained.append(a.name)
        return QT.train(a, BP.RUNS, step_dir, **SMALL)

    def refused(text, **stage0):
        try:
            run_stage0(tmp, dict(cfg, stage0=dict(cfg["stage0"], **stage0)))
        except SystemExit as e:
            assert text in str(e.code), e.code
            return
        raise RuntimeError(f"accepted although it must be refused ({text})")
    try:
        QT.main = small_main
        refused("needs stage0.e271_from", e271_from=None)
        refused("no phases", e293=dict(cfg["stage0"]["e293"], phases=[], steps=[]))
        refused("no B' (a model.pt)", e292_from="runs/E1.not_there")
        assert not trained and not os.path.exists(os.path.join(BP.RUNS, "E1.c_s0")), "a part ran, or the run folder was made, although the config was refused"
        assert run_stage0(tmp, cfg) == 0 and trained == ["E1.c_s0/stage0/e293"], trained
    finally:
        QT.main = keep
    run = os.path.join(BP.RUNS, "E1.c_s0", "stage0")
    assert not any(os.path.exists(os.path.join(run, p)) for p in BASE_PARTS), "a part before e293 was trained although e292_from names a finished B'"
    ck = LN.load_checkpoint(os.path.join(run, "e293", "model.pt"))
    assert ck["steps"] == {10: 1, 3: 1} and ck["args"]["pix_sigma"] == 1
    rec = json.load(open(os.path.join(run, "e293", "recipe.json")))
    assert (rec["resume_from"], rec["head"], rec["pix_sigma"]) == ("runs/E1.s0_s0/stage0/model.pt", "runs/E1.s0_s0/stage0/e271/model.pt", 1), rec
    with open(os.path.join(run, "e293", "model.pt"), "rb") as a, open(os.path.join(run, "model.pt"), "rb") as b:
        assert a.read() == b.read(), "stage0/model.pt is not e293's, byte for byte"
    net = LN.load_b(run)                                                   # strict: the checkpoint is the network with the pixel scale
    assert net.pyr.logb1 is not None and net.mnms == (1.75, 0.1)
    old = LN.load_checkpoint(os.path.join(base_run, "model.pt"))["state"]
    new = ck["state"]
    assert set(new) - set(old) == {"pyr.logb1.weight", "pyr.logb1.bias"}
    assert all(torch.equal(old[k], new[k]) for k in old if k.startswith("pyr.")), "phases 10 and 3 changed a tensor of the stored pyramid"
    assert float(new["pyr.logb1.weight"].abs().sum()) > 0, "phase 10 did not move the pixel scale"
    rows = [json.loads(line) for line in open(os.path.join(run, "log.jsonl"))]
    assert {(r["part"], r["phase"]) for r in rows} == {("e293", 10), ("e293", 3)}
    assert any(r.get("e293.p10.px_pix_nll") is not None for r in rows), "the pixel scale's NLL is not in the loss of phase 10"
    g10 = next(r for r in rows if "e293.p10.gate_pass" in r)
    assert g10["e293.p10.gate_centre_f1"] >= 0.0 and any("e293.p3.gate_node_f1" in r for r in rows), g10
    # a part written with the pixel scale is not resumed without it (a recipe of its own)
    again = vars(QT.parse_args(LT.stage0_args(dict(cfg, seed=0, out_root=BP.RUNS), "e293")))          # (parse_args refuses phase 10 without the pixel scale)
    QT.check_start(again, os.path.join(run, "e293"))
    try:
        QT.check_start(dict(again, pix_sigma=0), os.path.join(run, "e293"))
    except LaneError as e:
        assert "another recipe" in str(e), e
    else:
        raise RuntimeError("a finished part with another pix_sigma was accepted")
    # review S3, through the trainer's own `build`: the finished B' (the old file) resumes into the model with the pixel scale and leaves out exactly its two tensors;
    # the same file with a tensor dropped or reshaped is refused
    argv = ["--name", "x", "--phases", "3", "--width", "16", "--soft-nms-mnms", "1.75", "0.1", "--head", "runs/E1.s0_s0/stage0/e271/model.pt", "--pix-sigma", "1"]
    good = os.path.join(base_run, "model.pt")
    model, what = QT.build(QT.parse_args(argv + ["--resume-from", good]))
    assert what.endswith("(not loaded: ['pyr.logb1.bias', 'pyr.logb1.weight'])"), what
    base = LN.load_checkpoint(good)
    key = next(k for k in sorted(base["state"]) if k.startswith("menc."))
    for how, drift in (("dropped", {k: v for k, v in base["state"].items() if k != key}), ("reshaped", dict(base["state"], **{key: base["state"][key].reshape(-1)[:-1]}))):
        bad = os.path.join(tmp, f"drift_{how}.pt")
        torch.save(dict(base, state=drift), bad)
        try:
            QT.build(QT.parse_args(argv + ["--resume-from", bad]))
        except LaneError as e:
            assert key in str(e) and "--resume-from" in str(e), e
        else:
            raise RuntimeError(f"a resume checkpoint with a {how} tensor was accepted")
    print("e293: refused without e271_from / without phases / without a finished B'; only the part ran, from the B' of e292_from; the stored pyramid is unchanged, "
          "the pixel scale moved, the checkpoint loads strictly with it; another pix_sigma is another recipe; build refuses a resume checkpoint with a dropped or "
          "reshaped tensor")


def test_resume(tmp, head):
    rows, calls = {}, [0]
    loss = LQG.qgraph_loss

    def recording(stop_dir=None, at=None):
        def fn(m, b, k, **kw):
            calls[0] += 1
            rows.setdefault(stop_dir, []).append(b["row"].tolist())
            if calls[0] == at:
                control.request_stop(stop_dir, "test")
            return loss(m, b, k, **kw)
        return fn

    argv = lambda name: ["--name", name, "--phases", "6", "--steps", "4", "--bs", "2", "--width", "16", "--workers", "0", "--head", head, "--gate-phases"]  # noqa: E731
    try:
        LQG.qgraph_loss = recording()
        QT.train(QT.parse_args(argv("R.whole")), BP.RUNS, **SMALL)
        stop = os.path.join(BP.RUNS, "R.cut")
        os.makedirs(stop)
        calls[0] = 0
        LQG.qgraph_loss = recording(stop, at=2)
        expect_exit(control.EXIT_STOPPED, lambda: QT.train(QT.parse_args(argv("R.cut")), BP.RUNS, **SMALL))
        assert json.load(open(os.path.join(stop, "STOPPED")))["step"] == 2 and not os.path.exists(os.path.join(stop, "p6", ".done"))
        LQG.qgraph_loss = recording(stop, at=-1)
        QT.train(QT.parse_args(argv("R.cut")), BP.RUNS, **SMALL)
    finally:
        LQG.qgraph_loss = loss
    assert rows[stop] == rows[None], f"the frames of the stopped and resumed phase {rows[stop]} are not those of the whole one {rows[None]}"
    assert "resumed from" in open(os.path.join(stop, "p6", "train.log")).read() and "at step 2" in open(os.path.join(stop, "p6", "train.log")).read()
    a, b = (LN.load_checkpoint(os.path.join(BP.RUNS, n, "model.pt"))["state"] for n in ("R.whole", "R.cut"))
    assert all(torch.equal(a[k], b[k]) for k in a), "the resumed phase does not end with the weights of the whole one"
    print("resume: stopped at step 2 (exit 75), resumed with the same frames, the same weights bit for bit")


def test_tokens(run):
    a = argparse.Namespace(run="runs/E1.s0_s0/stage0", split="val", K=512, f2=True, limit=4, workers=0, out="runs/E1.s0_s0/tokens")
    LC.build(a, lambda r, dev: LN.LaneNet(LN.load_b(r, dev), K=a.K), JT.pair_geometry)
    ident = LT.own_tokens(dict(name="E1.s0_s0"))
    ds = LP.PTokData("val", 0, ident)
    meta = json.load(open(os.path.join(ds.dir, "meta.json")))
    assert len(ds) == 4 and ds.K == 512 and ds.dir == os.path.join(BP.RUNS, "E1.s0_s0", "tokens", "val") and meta["run_sha"] == BP.file_sha256(os.path.join(run, "model.pt"))[:16]
    b = LP.collate([ds[0], ds[1]])
    assert b["tok"].shape == (2, 512, 64) and b["y"].shape == (2, 512, 512)
    assert LP.b_run(ident, 0) == DU.base_b(DU.cache_kw(dict(seed=0, ident=ident))) == "runs/E1.s0_s0/stage0" and LP.b_run("e292_a", 1) == "runs/e292_a_s1"
    print("tokens: the cache of the run's B' on 4 VAL frames, read through the run's ident; its B' is the run's stage 0")


PREEMPTED = """import multiprocessing, sys, time
import torch
import GtGenerator
from trainkit import control
from lane_center.training import trainer as T
root, case = sys.argv[1], sys.argv[2]
data = torch.utils.data.TensorDataset(torch.randn(16, 4), torch.randn(16, 1))
loader = torch.utils.data.DataLoader(data, batch_size=4, shuffle=True, num_workers=2, persistent_workers=True)    # no worker_init_fn: fit sets it
calls = [0]
def loss_fn(model, b):
    calls[0] += 1
    if case == "failure" and calls[0] == 3:
        raise RuntimeError("a planted failure")
    time.sleep(0.05)
    return torch.nn.functional.mse_loss(model(b[0]), b[1]), {}
model = torch.nn.Linear(4, 1)
def fitted(name, steps):
    try:
        T.fit(model, loss_fn, T.Run(name, root), steps=steps, loader=loader, device="cpu", amp="off", guard=False, log_every=1, ckpt_every=10**6)
    finally:                                         # before the exit's own clean-up (control._end_children): only the fit can have ended them
        print(f"{name}: workers left {len(multiprocessing.active_children())}, init {loader.worker_init_fn is control.loader_worker_init}",
              file=sys.stderr, flush=True)
fitted(case, 10**6 if case == "stop" else 10)
if case == "end":                                    # a second fit on the same loader (no trainer does it): new workers
    fitted("end2", 6)
"""


def test_preempted(tmp):
    def started(case):                                                                        # a session of its own, as a job of a scheduler runs
        return subprocess.Popen([sys.executable, "-P", "-c", PREEMPTED, tmp, case], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                                start_new_session=True)

    def ended(proc, seconds=120):
        """-> (exit code or what went wrong, stderr); a process of its group alive after its exit (a loader worker) is killed and named"""
        try:
            err, code = proc.communicate(timeout=seconds)[1], proc.returncode
        except subprocess.TimeoutExpired:
            err, code = "", "hung" if proc.poll() is None else f"{proc.returncode} (a process of its group held its stderr open)"
        end = time.time() + 10
        try:
            while time.time() < end:
                os.killpg(proc.pid, 0)
                time.sleep(0.1)
            os.killpg(proc.pid, signal.SIGKILL)
            return f"{code}, a process of its group left", err
        except ProcessLookupError:                                                            # the group is gone
            return code, err

    def clean(err, *names):                                                                   # each fit ended its workers and gave them the init
        return all(f"{n}: workers left 0, init True" in err for n in names)

    def rows(log):
        if not os.path.exists(log):
            return 0
        with open(log) as f:
            return len(f.readlines())
    proc, log = started("stop"), os.path.join(tmp, "stop", "log.jsonl")
    end = time.time() + 120
    while proc.poll() is None and time.time() < end and rows(log) < 6:
        time.sleep(0.1)
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)                                                   # in the second pass over the data (4 batches each)
    code, err = ended(proc)
    stopped = os.path.join(tmp, "stop", "STOPPED")
    reason = json.load(open(stopped))["reason"] if os.path.exists(stopped) else ""
    assert code == control.EXIT_STOPPED and reason.startswith("SIGTERM") and os.path.exists(os.path.join(tmp, "stop", "ckpt.pt")) and clean(err, "stop"), \
        f"a preemption: exit {code} (want {control.EXIT_STOPPED}), STOPPED {reason!r} {err[-500:]}"
    code, err = ended(started("end"))
    done = all(os.path.exists(os.path.join(tmp, r, f)) for r in ("end", "end2") for f in ("model.pt", ".done"))
    assert code == 0 and done and clean(err, "end", "end2"), f"the end of two fits on the same loader: exit {code}, model.pt and .done {done} {err[-500:]}"
    code, err = ended(started("failure"))
    assert code == 1 and "a planted failure" in err and clean(err, "failure"), f"a failure: exit {code} (want 1) {err[-500:]}"
    print(f"preemption: a SIGTERM to the group stops trainer.fit with loader workers at a step boundary (exit {control.EXIT_STOPPED}, checkpoint); "
          "after its end, a stop or a failure no worker of the fit is alive; no hang, no process of the group left")


if __name__ == "__main__":
    test_phases()
    test_args()
    test_resume_keys()
    test_e293_rules()
    test_labels()
    test_order()
    with tempfile.TemporaryDirectory() as tmp:
        test_preempted(tmp)
    keep = BP.RUNS
    with tempfile.TemporaryDirectory() as tmp:
        try:
            BP.RUNS = tmp                                                                         # this test's run root (resolve, lane_train, the trainers)
            stage0 = test_stage0(tmp)
            test_e293(tmp, stage0)
            test_resume(tmp, "runs/E1.s0_s0/stage0/e271/model.pt")
            test_tokens(stage0)
        finally:
            BP.RUNS = keep
    print("test_qgraph_train ok")
