"""Spec test of the entry of the two training stages (`training/train/lane_train.py`) and of the base config (`training/configs/base.json`):
every setting of a trainer is a key of the base config, so an arm of a card can set it (`research check` refuses a key the base config lacks).

    python -P -m lane_center.net.tests.test_lane_train          # CPU, seconds after the imports; part 3 reads the run root, nothing is written there

1. argv: `options` on a toy block (known answer); the argv of the base config parses to what the two argv lists of OLD parse to (stage 2: the champion's
   one run as its trained run recorded it, so the recipe cannot move unseen); every key of a block, set to another value, reaches the trainer's option of its
   name; `from_run`; the random head of E456 (no head run, stage 1's cache); the one run from the E271 grid head of E457 (no head run, no B' run, the E271
   head's file, the refusals); the outline labels of D221 (`gt_intersections`: the refusals, and the data side on a stubbed GT tool); the crossing nodes of E493
   (`gt_intersections` "nodes" on a toy graph: the tables change, the events, pixel targets, centre lines, VAL gate and score GT do not) and label_cover's refusal.
   What starts from a head of stage 1 or from stage 0 is tested on the stage-2 block CHAIN (the champion before D219).
2. keys: the keys of the blocks stage1 / stage2 and of every part of stage0 are exactly the options of their parsers, without what the run gives;
   the parts of stage0 are the recipes of B' (E271 a, E273 p, E292 a) chained through the run's folders; e293 (the sigma chain's pyramid part) is off while its
   phases are empty, resumes from e292 or, with `stage0.e292_from` (a finished B' run, a source of weights), runs alone; tokens.enabled points stage 1 at the run's cache.
3. recipe: each trainer takes the argv of the base config for the recipe of its trained run in REF (`check_start`: the same recipe is resumed) and
   refuses it with one setting changed. Skipped with a printed line where the run root does not hold the runs of REF.
An adoption that changes the champion's recipe changes OLD and REF here with it."""
import inspect
import json
import os
import tempfile
from types import SimpleNamespace

import GtGenerator
import numpy as np
from lane_center.net.prep import lane_gt_data as LD
from lane_center.net.prep import lane_live_data as LLD
from lane_center.net.prep import lane_tok_data as TD
from lane_center.net.prep import qraster as QR
from lane_center.net.prep import qtargets as QT
from lane_center.training.train import lane_train as LT
from lane_center.training import bflc_paths as BP
from lane_center.training.train import jlive_train as JLT
from lane_center.training.train import jtoken_train as JKT
from lane_center.training.train import qgraph_train as QGT

BASE = json.load(open(os.path.join(BP.ROOT, "training", "configs", "base.json"), encoding="utf-8"))
PARSE = {"stage1": JKT.parse_args, "stage2": JLT.parse_args}
REF = {"stage1": "E398.retrain_s0",                                         # the champion (D219) trains no stage 1: the last champion that did
       "stage2": "E477.forkall_s0"}                                         # the champion's trained run (D231): one run from random weights, fork_loss all, delivered with the layers of D222
# the argv of the run E1.a_s1 (seed 1): stage 1 as lane_train built it before it passed the whole blocks; stage 2 the champion's, as the run E477.forkall_s1 recorded it
OLD = {"stage1": ["--name", "E1.a_s1/stage1", "--seed", "1", "--head-seed", "3", "--ident", "e292_a", "--none-weight", "0.25", "--steps", "12000",
                  "--bs", "8", "--lr", "0.001", "--workers", "4", "--fork-loss", "all"],                   # D231 (D223: the standard)
       "stage2": ["--name", "E1.a_s1/stage2", "--seed", "1", "--head-init", "random", "--ident", "e292_a", "--none-weight", "0.25", "--train-nodes", "1",
                  "--live-inputs", "1", "--b-weight", "1.0", "--train-pyr", "1", "--pyr-lr-mult", "1.0", "--node-lr-mult", "1.0",
                  "--output-snap", "map", "--deliver-nms", "dir14",                                       # D167: delivered with the two steps
                  "--node-pos", "none", "--curve-weight", "1.0",                                          # D182: no node position loss, the link curve loss
                  "--guard-ratio", "1.5", "--b-init", "random", "--pixel-weight", "1.0", "--token-ramp", "0", "--pyr-shield", "0",     # D219: B' from random weights
                  "--deliver-layers", "skipgap",                                                          # D222: delivered with the two soft output layers
                  "--fork-loss", "all",                                                                   # D231: every GT successor of a fork source counts
                  "--steps", "20000", "--bs", "8", "--lr", "0.001", "--workers", "4"]}
# the stage-2 block of the champion before D219 (E441.curves: a head from stage 1, the pyramid frozen): the keys that adoption changed, at their values of then
CHAIN = dict(head_init=None, none_weight=None, node_lr_mult=None, train_pyr=0, guard_ratio=None, b_init=None, pixel_weight=None, token_ramp=None, pyr_shield=None,
             deliver_layers=None, fork_loss=None, steps=3000, lr=0.0001)  # (deliver_layers: D222, no run before it delivers with layers; fork_loss: D231)
# another value for every key of a block (stage 2 in two sets: the pyramid needs train_nodes and live_inputs at 1); a new key gets a value here
SET = {"stage1": [dict(ident="e273_p", head_seed_offset=5, none_weight=0.5, steps=7, bs=3, lr=0.5, workers=1, fork_loss=None)],
       "stage2": [dict(head_run="h_s{seed}", b_run="runs/b_s{seed}", b_state_from="c_s{seed}", head_seed=9, b_weight=0.5, train_pyr=1, pyr_lr_mult=0.1, steps=7, bs=3,
                       lr=0.5, workers=1, deliver_layers="skipgap"),
                  dict(train_nodes=0, live_inputs=0, token_nms="dir14", output_snap=None, deliver_nms=None, fork_loss="all", node_pos="lateral", assign_map=1,
                       curve_weight=0.5, assign_level="link", assign_detach=1, ctx="road", ctx_rounds=2, road_weight=0.5, ctx_lr_mult=0.5, ctx_init="p_s{seed}",      # D200: the sketch's context
                       tok_sigma=1, tok_sigma_pix=0, fuse=1, fuse_window=2.5, fuse_thr=0.4, fuse_rounds=2, nll=1, nll_beta=0.25,
                       anchor_weight=0.5),                                                                    # the sigma chain (PLAN_sigma_chain.md): all off in the base config
                  dict(head_init="random", ident="e273_p", none_weight=0.5, node_lr_mult=0.5, curve_ramp=7, guard_ratio=2.0),      # E456: a random head (no head run), the node head's lr, the curve ramp, fit's guard
                  dict(head_init="random", none_weight=0.5, train_pyr=1, b_init="e271", e271_from="runs/e271_a_s{seed}/model.pt", pixel_weight=0.5, token_ramp=7, pyr_shield=5,        # E457: one run from the E271 grid head
                       centre_width=0.75),                                                          # E478: needs the pixel loss
                  dict(head_init="random", none_weight=0.5, train_pyr=1, b_init="random", node_d=32, head_d=32, head_ffn=40, ctx_append="4,8",
                       tracer_weight=0.5, tracer_start=7, tracer_ramp=3, tracer_ego=0.3, tracer_read="tok2", compile=1, backward=0.5, quarter=0.5,      # the lane tracer in the one run      # E469: widths and context
                       label_cover="own")]}                                                         # E493: the live labels' cover, one run only
E456 = dict(head_init="random", none_weight=0.25, steps=15000, lr=0.001, node_lr_mult=0.1, curve_weight=1.0, curve_ramp=5000, guard_ratio=1.5, node_pos="none")      # the arm live15k of the card
E457 = dict(head_init="random", none_weight=0.25, steps=20000, lr=0.0005, train_pyr=1, node_pos="none", curve_weight=1.0, b_init="e271", e271_from="runs/e271_a_s{seed}/model.pt", pixel_weight=1.0, token_ramp=4000, pyr_shield=4000)  # the arm ramp of the card
RUN_GIVES = ("name", "seed", "smoke", "gt_splits", "gt_table", "gt_intersections")             # no setting of a stage's block: the run's name and seed; the 20-step plumbing run; the run's top-level gt_splits (D188), gt_table (D198) and gt_intersections (D221)
STAGE0_GIVES = ("head", "resume_from")                                     # the chain of stage 0: the run's own E271 head and the part before


def cfg_of(name="E1.a_s1", seed=1, **top):
    return dict(BASE, name=name, seed=seed, out_root=BP.RUNS, **top)


def with_block(cfg, stage, **settings):
    return dict(cfg, **{stage: dict(cfg[stage], **settings)})


def chain_of(name="E1.a_s1", seed=1, **top):
    return with_block(cfg_of(name, seed, **top), "stage2", **CHAIN)


def parsed(cfg, stage):
    return vars(PARSE[stage](LT.stage_args(cfg, stage)))


def refused(fn, text):
    try:
        fn()
    except (SystemExit, AssertionError) as e:
        assert text in str(e), f"refused, but not for {text!r}: {e}"
        return
    raise RuntimeError(f"accepted although it must be refused ({text})")


def test_argv():
    assert LT.options({"none_weight": 0.25, "bs": 8, "lr": 1e-4, "head_run": None, "b_run": "runs/e292_a_s{seed}"}, 1) == \
        ["--none-weight", "0.25", "--bs", "8", "--lr", "0.0001", "--b-run", "runs/e292_a_s1"]
    refused(lambda: LT.options({"smoke": True}, 0), "no value of an option")                 # a flag without a value has no key form
    cfg, chain = cfg_of(), chain_of()                       # SET is applied to a head from stage 1 (head_run and b_run need one)
    for stage in PARSE:
        assert parsed(cfg, stage) == vars(PARSE[stage](OLD[stage])), f"{stage}: the base config is no longer the recipe of before"
        assert {k for s in SET[stage] for k in s} == set(BASE[stage]), f"{stage}: SET names other keys than the block {sorted(BASE[stage])}"
        for other in SET[stage]:
            assert all(chain[stage][k] != v for k, v in other.items()), f"{stage}: a value of SET is the block's already"
            got = parsed(with_block(chain, stage, **other), stage)
            want = {k: v.format(seed=1) if isinstance(v, str) else v for k, v in other.items()}
            if "head_seed_offset" in want:
                want["head_seed"] = 1 + want.pop("head_seed_offset")
            if "ctx_append" in want:                                           # a list of levels in the trainer's args
                want["ctx_append"] = [int(x) for x in want["ctx_append"].split(",")]
            assert {k: got[k] for k in want} == want, f"{stage}: {want} set in the block, the trainer reads {({k: got[k] for k in want})}"


def test_from_run():
    """`from_run`: stage 2 starts from that run's stage 1, the step stage1 trains nothing; a folder outside the run root and a second name
    for the head are refused"""
    for form in (os.path.join(BP.RUNS, "E9.b_s1"), "runs/E9.b_s1"):                          # as the worker writes a card's `needs`; as a record names a run
        got = parsed(chain_of(from_run=form), "stage2")
        assert got["head_run"] == "E9.b_s1/stage1" and got["name"] == "E1.a_s1/stage2", got
    got = parsed(chain_of(from_run="runs/E9.b_s{seed}"), "stage2")                              # a card's arm sets `runs/<run>_s{seed}` (E462): the seed of the run, not the text
    assert got["head_run"] == "E9.b_s1/stage1", got
    assert LT.source(chain_of(from_run="runs/E9.b_s{seed}")) == "E9.b_s1", "source() names the run with the seed filled in"
    refused(lambda: LT.stage_args(chain_of(from_run="/elsewhere/E9.b_s1"), "stage2"), "not a run below the run root")
    refused(lambda: LT.stage_args(with_block(chain_of(from_run="runs/E9.b_s1"), "stage2", head_run="h"), "stage2"), "both name the head of stage 1")
    trained = []
    keep = BP.RUNS, JKT.main
    with tempfile.TemporaryDirectory() as tmp:
        try:
            BP.RUNS, JKT.main = tmp, lambda argv: trained.append(argv)                       # (the run root of this test; no real training)
            for name, top in (("own", {}), ("other", dict(from_run=os.path.join(tmp, "E9.b_s1")))):
                with open(os.path.join(tmp, name + ".json"), "w", encoding="utf-8") as fh:
                    json.dump(chain_of(**top), fh)
            refused(lambda: LT.main(["stage1", os.path.join(tmp, "other.json")]), "its stage 1 is not complete")
            os.makedirs(os.path.join(tmp, "E9.b_s1", "stage1"))
            open(os.path.join(tmp, "E9.b_s1", "stage1", ".done"), "w").close()
            assert LT.main(["stage1", os.path.join(tmp, "other.json")]) == 0 and not trained, "stage 1 was trained although from_run has one"
            assert LT.main(["stage1", os.path.join(tmp, "own.json")]) == 0 and trained == [LT.stage_args(chain_of(), "stage1")], trained
        finally:
            BP.RUNS, JKT.main = keep


def test_random_head():
    """E456: stage2.head_init random: stage 2 gets no `--head-run` (the run has no stage 1), its cache is the one stage 1 reads (the stored one, the run's own with
    tokens.enabled, or the block's own), the arm of the card parses to its settings; a head run, from_run and a missing none weight are refused; the options the base
    config leaves null are the trainer's defaults (the stage-1 head as before)"""
    cfg = with_block(chain_of(), "stage2", **E456)
    argv = LT.stage_args(cfg, "stage2")
    assert "--head-run" not in argv and argv[argv.index("--head-init") + 1] == "random" and argv[argv.index("--ident") + 1] == "e292_a", argv
    got = parsed(cfg, "stage2")
    assert {k: got[k] for k in E456} == E456 and got["head_run"] is None and got["ident"] == "e292_a" and got["train_nodes"] == 1 and got["head_seed"] is None, got
    own = dict(cfg, tokens=dict(BASE["tokens"], enabled=1))
    assert parsed(own, "stage2")["ident"] == "runs/E1.a_s1/tokens" and parsed(with_block(cfg, "stage2", ident="e273_p"), "stage2")["ident"] == "e273_p"
    refused(lambda: LT.stage_args(dict(cfg, from_run="runs/E9.b_s1"), "stage2"), "starts from no stage 1")
    refused(lambda: parsed(with_block(cfg, "stage2", head_run="h"), "stage2"), "takes no --head-run")
    refused(lambda: parsed(with_block(cfg, "stage2", none_weight=None), "stage2"), "needs --none-weight")
    assert parsed(with_block(cfg, "stage2", guard_ratio=2.0), "stage2")["guard_ratio"] == 2.0, "the config's guard_ratio reaches the trainer's option"
    refused(lambda: parsed(with_block(cfg, "stage2", guard_ratio=1.0), "stage2"), "--guard-ratio 1.0")
    older = {k: v for k, v in chain_of()["stage2"].items() if k not in ("head_init", "ident", "none_weight", "node_lr_mult", "curve_ramp", "guard_ratio")}
    assert LT.stage_args(dict(chain_of(), stage2=older), "stage2") == LT.stage_args(chain_of(), "stage2"), "a base config of before E456 (without its keys) reads as off"
    off = parsed(chain_of(), "stage2")
    assert (off["head_init"], off["ident"], off["none_weight"], off["node_lr_mult"], off["curve_ramp"], off["guard_ratio"]) == ("stage1", None, None, 1.0, 0, None), off


def test_one_run():
    """E457: stage2.b_init e271: stage 2 gets no `--head-run` and no `--b-run` (the one run builds B' itself), the stored cache's ident for the frames' order, the E271 head's file with the run's seed; the card's arm parses to its settings; every incompatible combination is refused
    (from_run, a head run, a B' run, a start state, a head from stage 1, no E271 file, the E271 file or the pixel / ramp / shield options without b_init, a frozen pyramid or node head, a ramp or shield longer than the run, --curve-ramp with --token-ramp, the run's own stage 0 or token cache); off: the trainer's defaults"""
    cfg = with_block(chain_of(), "stage2", **E457)
    argv = LT.stage_args(cfg, "stage2")
    assert "--head-run" not in argv and "--b-run" not in argv and argv[argv.index("--ident") + 1] == "e292_a" and argv[argv.index("--e271-from") + 1] == "runs/e271_a_s1/model.pt", argv
    got = parsed(cfg, "stage2")
    assert {k: got[k] for k in E457 if k != "e271_from"} == {k: v for k, v in E457.items() if k != "e271_from"} and got["e271_from"] == "runs/e271_a_s1/model.pt" and got["head_run"] is None and got["b_run"] is None, got
    refused(lambda: LT.stage_args(dict(cfg, from_run="runs/E9.b_s1"), "stage2"), "starts from no stage 1")
    refused(lambda: parsed(with_block(cfg, "stage2", head_run="h"), "stage2"), "takes no --head-run")
    refused(lambda: parsed(with_block(cfg, "stage2", b_run="runs/b_s{seed}"), "stage2"), "takes no --head-run, --b-run")
    refused(lambda: parsed(with_block(cfg, "stage2", b_state_from="c_s{seed}"), "stage2"), "takes no --head-run, --b-run, --b-state-from")
    refused(lambda: parsed(with_block(cfg, "stage2", head_init=None, head_run="h", none_weight=None), "stage2"), "--b-init e271 needs --head-init random")
    refused(lambda: parsed(with_block(cfg, "stage2", e271_from=None), "stage2"), "go together")
    refused(lambda: parsed(with_block(cfg, "stage2", b_init=None), "stage2"), "go together")
    for key, value in (("pixel_weight", 0.5), ("token_ramp", 7), ("pyr_shield", 7)):                  # each of the three needs the mode
        refused(lambda: parsed(with_block(cfg, "stage2", b_init=None, e271_from=None, **{key: value}), "stage2"), "need --b-init e271")
    refused(lambda: parsed(with_block(cfg, "stage2", train_pyr=0), "stage2"), "--train-pyr 1")
    refused(lambda: parsed(with_block(cfg, "stage2", train_nodes=0, live_inputs=0), "stage2"), "--train-nodes 1")
    refused(lambda: parsed(with_block(cfg, "stage2", token_ramp=20001), "stage2"), "not above --steps 20000")
    refused(lambda: parsed(with_block(cfg, "stage2", pyr_shield=-1), "stage2"), "not negative")
    refused(lambda: parsed(with_block(cfg, "stage2", pixel_weight=-1.0), "stage2"), "not negative")
    refused(lambda: LT.stage_args(dict(cfg, tokens=dict(BASE["tokens"], enabled=1)), "stage2"), "tokens.enabled must be 0")
    refused(lambda: LT.stage_args(dict(cfg, stage0=dict(BASE["stage0"], enabled=1)), "stage2"), "stage0.enabled must be 0")
    refused(lambda: parsed(with_block(cfg, "stage2", curve_ramp=7), "stage2"), "two ramps")
    # E467: b_init "random" with no e271_from: the one run with no stored network; the same refusals of the run's own stage 0 / token cache
    rnd = with_block(cfg, "stage2", b_init="random", e271_from=None)
    assert "--e271-from" not in LT.stage_args(rnd, "stage2") and (parsed(rnd, "stage2")["b_init"], parsed(rnd, "stage2")["e271_from"]) == ("random", None), LT.stage_args(rnd, "stage2")
    refused(lambda: parsed(with_block(cfg, "stage2", b_init="random"), "stage2"), "go together")
    refused(lambda: LT.stage_args(dict(rnd, stage0=dict(BASE["stage0"], enabled=1)), "stage2"), "stage2.b_init random trains no stage 0")
    older = {k: v for k, v in chain_of()["stage2"].items() if k not in ("b_init", "e271_from", "pixel_weight", "token_ramp", "pyr_shield")}
    assert LT.stage_args(dict(chain_of(), stage2=older), "stage2") == LT.stage_args(chain_of(), "stage2"), "a base config of before E457 (without its keys) reads as off"
    off = parsed(chain_of(), "stage2")
    assert (off["b_init"], off["e271_from"], off["pixel_weight"], off["token_ramp"], off["pyr_shield"]) == (None, None, 0.0, 0, 0), off
    # E478: stage2.centre_width, null in the base config (not passed), reaches the trainer when set; only with the pixel loss
    assert "--centre-width" not in LT.stage_args(chain_of(), "stage2") and off["centre_width"] is None and BASE["stage2"]["centre_width"] is None
    assert parsed(with_block(rnd, "stage2", centre_width=0.5), "stage2")["centre_width"] == 0.5
    refused(lambda: parsed(with_block(rnd, "stage2", centre_width=0.5, pixel_weight=0.0), "stage2"), "only with --pixel-weight")


def test_width_context():
    """E469's widths and appended context on the champion's block: off by default, a base config without the keys reads as off, on they parse (ctx_append as the
    list of levels), and the refusals: without --b-init / a random head, a width that does not fit, unknown or doubled levels"""
    new = ("node_d", "head_d", "head_ffn", "ctx_append")
    off = parsed(cfg_of(), "stage2")
    assert [off[k] for k in new] == [None] * 4 and [JLT.RECIPE_DEFAULTS[k] for k in new] == [None] * 4 and set(new) <= set(JLT.RECIPE), [off[k] for k in new]
    older = {k: v for k, v in cfg_of()["stage2"].items() if k not in new}
    assert LT.stage_args(dict(cfg_of(), stage2=older), "stage2") == LT.stage_args(cfg_of(), "stage2"), "a base config of before E469 (without its keys) reads as off"
    on = with_block(cfg_of(), "stage2", node_d=128, head_d=128, head_ffn=256, ctx_append="4,8")
    got = parsed(on, "stage2")
    assert [got[k] for k in new] == [128, 128, 256, [4, 8]], [got[k] for k in new]
    for k, v in (("node_d", 128), ("ctx_append", "4,8")):
        refused(lambda: parsed(with_block(chain_of(), "stage2", head_run="h", **{k: v}), "stage2"), "need --b-init")
    for k, v in (("head_d", 128), ("head_ffn", 256)):
        refused(lambda: parsed(with_block(chain_of(), "stage2", head_run="h", **{k: v}), "stage2"), "need --head-init random")
    refused(lambda: parsed(with_block(on, "stage2", node_d=100), "stage2"), "a positive multiple of 8")
    refused(lambda: parsed(with_block(on, "stage2", head_d=130), "stage2"), "a multiple of the 4 heads")
    for bad in ("4,16", "8,8"):
        refused(lambda: parsed(with_block(on, "stage2", ctx_append=bad), "stage2"), "2")          # argparse's own exit (code 2; its message is on stderr)


def test_gt_intersections():
    """D221: stage 2 takes gt_intersections "outline" for the one run only, on the stored splits and without the refined table; off in the base config, and a
    config without the key reads as "map". The labels are then the GT tool's outline graph: the choice goes from the trainer down to the token data, whose tables
    lie in a cache folder of their own, and the tables, the centre lines and the pixel targets are made from that graph (the GT tool and the data stubbed)"""
    on, off = cfg_of(gt_intersections="outline"), cfg_of()
    assert parsed(on, "stage2")["gt_intersections"] == "outline" and parsed(off, "stage2")["gt_intersections"] == "map" and BASE["gt_intersections"] is None
    assert LT.stage_args({k: v for k, v in off.items() if k != "gt_intersections"}, "stage2") == LT.stage_args(off, "stage2"), "a config without the key reads as map"
    assert JLT.RECIPE_DEFAULTS["gt_intersections"] == "map" and "gt_intersections" in JLT.RECIPE
    refused(lambda: LT.stage_args(chain_of(gt_intersections="outline"), "stage2"), "one run only")
    for more in (["--gt-splits", "parting"], ["--gt-table", "refined"]):             # the trainer's own rule (lane_train refuses both for the one run before it)
        refused(lambda: JLT.parse_args(LT.stage_args(on, "stage2") + more), "on the stored splits")

    class Reached(Exception):
        pass

    def stop(*args, **kw):
        raise Reached(kw["intersections"])

    toy = SimpleNamespace(ks=[0], bd=SimpleNamespace(rows=[0]), tokens=["t"])
    keep = GtGenerator.load_lane, GtGenerator.load_outline_lane, LD.QData, LD.pixel_item, QR.centre_points, TD.frame_table, TD.TokData
    keep_trainer = JLT.resolve, JLT.check_start, JLT.build, JLT.start_file
    with tempfile.TemporaryDirectory() as tmp:
        try:
            GtGenerator.load_lane, GtGenerator.load_outline_lane = (lambda token: "map graph"), (lambda token: "outline graph")
            LD.QData, LD.pixel_item, QR.centre_points = (lambda *a, **k: toy), (lambda g: g), (lambda g, box: (g, g))
            TD.frame_table = lambda g, res, refined: g
            dirs = [TD.TokData("train", res=2.0, cache=tmp, feats=False, intersections=how).dir for how in ("map", "outline")]
            suffix = "_outline" + GtGenerator.outline_lane_signature().rsplit("-", 1)[1]
            assert [os.path.basename(os.path.dirname(d)).endswith(suffix) for d in dirs] == [False, True], dirs
            assert [TD.TokData("train", res=2.0, cache=None, feats=False, intersections=how).table(0) for how in ("map", "outline")] == ["map graph", "outline graph"]
            ds = LLD.LiveData.__new__(LLD.LiveData)                                  # one item without the stored caches
            ds.__dict__.update(td=[dict(x=0, token="t", row=0)], tables=False, maps=None, lines=True, pixels=True, rcells=False, splits="joint", intersections="outline")
            assert (ds[0]["pix"], ds[0]["g05"]) == ("outline graph", "outline graph"), "the pixel targets and the centre lines"
            TD.TokData = stop                                                        # train -> batches -> loader -> LiveData -> the token data
            JLT.resolve, JLT.check_start = (lambda a, runs: dict(b_run=None, ident="e292_a")), (lambda *a: None)
            JLT.build, JLT.start_file = (lambda *a: (SimpleNamespace(b=SimpleNamespace(state_dict=dict)), None)), (lambda *a: None)
            for cfg, want in ((on, "outline"), (cfg_of(gt_intersections="nodes"), "nodes"), (off, "map")):
                try:
                    JLT.train(JLT.parse_args(LT.stage_args(cfg, "stage2")), runs=tmp)
                except Reached as e:
                    assert e.args == (want,), (e.args, want)
                else:
                    raise AssertionError("the trainer did not make its token data")
        finally:
            GtGenerator.load_lane, GtGenerator.load_outline_lane, LD.QData, LD.pixel_item, QR.centre_points, TD.frame_table, TD.TokData = keep
            JLT.resolve, JLT.check_start, JLT.build, JLT.start_file = keep_trainer


def _crossing_graph():
    """a lane A that splits at (0, 0) into a lane B straight on and a connector C inside an intersection that turns 20 m to the side (the GT tool's sparse
    table gives C no node but its window end); the events of `qtargets`' selftest"""
    ys = lambda a, b: np.stack([np.zeros(int((b - a) / 0.5) + 1), np.arange(a, b + 1e-9, 0.5)], 1)  # noqa: E731
    t = np.linspace(0, 1, 61)
    c = np.stack([20 * t ** 2, 30 * t], 1)
    ev = [dict(type="window", io="in", pos=[0.0, -40.0], **{"in": [], "out": ["A"]}, dirs_in=[], dirs_out=[[0, 1]], partial=False),
          dict(type="split", pos=[0.0, 0.0], **{"in": ["A"], "out": ["B", "C"]}, dirs_in=[[0, 1]], dirs_out=[[0, 1], [0, 1]], partial=False),
          dict(type="stop", pos=[0.0, 0.0], on="A", s=40.0, n_succ=2, **{"in": ["A"], "out": ["B", "C"]}, dirs_in=[[0, 1]], dirs_out=[[0, 1], [0, 1]], partial=False),
          dict(type="window", io="out", pos=[0.0, 40.0], **{"in": ["B"], "out": []}, dirs_in=[[0, 1]], dirs_out=[], partial=False),
          dict(type="window", io="out", pos=[20.0, 30.0], **{"in": ["C"], "out": []}, dirs_in=[[0, 1]], dirs_out=[], partial=False)]
    return dict(pieces=[QT._piece("A", ys(-40, 0), succ=["B", "C"], start_open=True), QT._piece("B", ys(0, 40), end_open=True, pred=["A"]),
                        QT._piece("C", c, kind="connector", pred=["A"], end_open=True, inter=True)], events=ev, lines=dict(lane_divider=[], road_divider=[], boundary=[]))


def _check_gt_nodes():
    """the toy part of `test_gt_nodes` (the check its hand mutants must fail)"""
    from lane_center.evaluation import adapter as AD
    from lane_center.evaluation import qgraph_eval as QE
    g = _crossing_graph()
    h = TD.crossing_nodes(g)
    assert [s["in_intersection"] for p in g["pieces"] for s in p["segments"]] == [False, False, True], "the stored graph is not changed"
    assert [s["in_intersection"] for p in h["pieces"] for s in p["segments"]] == [False] * 3 and h["events"] is g["events"], \
        "nodes: a copy of the graph with in_intersection false on every segment"
    tm, tn = TD.frame_table(g, 2.0), TD.frame_table(h, 2.0)
    split = lambda t: int(np.flatnonzero(t["flags"][:, QT.FI["split"]])[0])  # noqa: E731
    on_c = lambda t: (t["piece"][t["src"]] == 2) & (t["piece"][t["dst"]] == 2)  # noqa: E731
    to_c = lambda t: np.flatnonzero((t["src"] == split(t)) & (t["piece"][t["dst"]] == 2))  # noqa: E731
    assert (tm["piece"] == 2).sum() == 1 and len(to_c(tm)) == 1 and tm["long"][to_c(tm)].all() and tm["conn"][to_c(tm)].all(), "map: one long link over the connector"
    assert (tn["piece"] == 2).sum() >= 10 and on_c(tn).sum() >= 9 and not tn["long"][on_c(tn)].any(), "nodes: the connector's nodes and short links along it"
    assert len(to_c(tn)) == 1 and not tn["long"][to_c(tn)].any() and tn["conn"][to_c(tn)].all(), "nodes: the split node's link into the connector is short"
    events = lambda t: sorted((tuple(np.round(p, 6)), tuple(f)) for p, f in zip(t["pos"][t["flags"].any(1)], t["flags"][t["flags"].any(1)]))  # noqa: E731
    assert events(tm) == events(tn) and len(events(tm)) == 4, "the event nodes and their flags"
    pm, pn = LD.pixel_item(g), LD.pixel_item(h)
    assert sorted(pm) == sorted(pn) and all(np.array_equal(pm[k].numpy(), pn[k].numpy()) for k in pm), "the pixel targets do not read in_intersection"
    assert all(np.array_equal(a, b) for a, b in zip(QR.centre_points(g, box=50.0), QR.centre_points(h, box=50.0))), "the centre lines do not read in_intersection"
    keep = GtGenerator.load_lane, LD.QData
    with tempfile.TemporaryDirectory() as tmp:
        try:
            loads = []
            GtGenerator.load_lane, LD.QData = (lambda token: loads.append(token) or g), (lambda *a, **k: SimpleNamespace(ks=[0], bd=SimpleNamespace(rows=[0]), tokens=["t"]))
            assert TD.lane_graph("t", "joint", "nodes")["pieces"][2]["segments"][0]["in_intersection"] is False
            refused_lane = []
            for kw in (dict(splits="parting"), dict(table="refined")):
                try:
                    TD.TokData("train", res=2.0, cache=tmp, feats=False, intersections="nodes", **kw)
                except TD.LaneError:
                    refused_lane.append(kw)
            assert len(refused_lane) == 2, refused_lane
            dirs = [os.path.basename(os.path.dirname(TD.TokData("train", res=2.0, cache=tmp, feats=False, intersections=how).dir)) for how in ("map", "outline", "nodes")]
            assert dirs[2].endswith("_nodes" + TD.NODES_VERSION) and len(set(dirs)) == 3, ("nodes: a table cache folder of its own", dirs)
            got = TD.TokData("train", res=2.0, cache=None, feats=False, intersections="nodes").table(0)
            assert all(np.array_equal(got[k], tn[k], equal_nan=tn[k].dtype.kind == "f") for k in tn), "the token data's tables are the nodes form's"
            ds = LLD.LiveData.__new__(LLD.LiveData)                                  # one item without the stored caches
            ds.__dict__.update(td=[dict(x=0, token="t", row=0)], tables=False, maps=None, lines=True, pixels=True, rcells=False, splits="joint", intersections="nodes")
            loads.clear()
            item = ds[0]
            assert loads == ["t"], ("nodes: the live loader reads the frame's graph once (the nodes form is the tables' only)", loads)
            assert all(np.array_equal(item["pix"][k].numpy(), pm[k].numpy()) for k in pm) and np.array_equal(item["g05"], QR.centre_points(g, box=50.0)[0]), \
                "the live loader's pixel targets and centre lines are the stored GT's"
            ref = QE.Frame(0, 0, "t", 0, {}).ref()
            assert len(ref.nt["pos"]) == len(QT.node_table(g)["pos"]) != len(QT.node_table(h)["pos"]), "the VAL gate's lane GT is the stored one"
        finally:
            GtGenerator.load_lane, LD.QData = keep
        run = os.path.join(tmp, "run")
        os.makedirs(run)
        with open(os.path.join(run, "config.json"), "w", encoding="utf-8") as fh:
            json.dump(dict(gt_intersections="nodes"), fh)
        assert AD.GT_FILES[AD.gt_splits(run)] == "graph_gt_val.pkl", "the score GT is the stored one"


# hand mutants of the nodes form, run in this process: (module, name, old text, new text, the assert of `_check_gt_nodes` that must fail)
NODES_MUTANTS = (
    (TD, "crossing_nodes", "return dict(g, pieces=", "return g or dict(g, pieces=", "nodes: a copy of the graph with in_intersection false"),   # the stored graph
    (TD, "TokData", "            variant = \"_nodes\" + NODES_VERSION\n", "            pass\n", "nodes: a table cache folder of its own"),  # the map's tables
    (LLD, "LiveData", "self.intersections == \"outline\") and (self.pixels or self.lines)", "self.intersections != \"map\") and (self.pixels or self.lines)",
     "nodes: the live loader reads the frame's graph once"),                                                                      # a second graph for pixels and lines
)


def _mutant_fails(module, name, old, new, check, named):
    """an in-process hand mutant: module.name (a function or a class) made again from its source with `old` replaced by `new`; check() must fail the assert
    whose message holds `named`, and no other"""
    src = inspect.getsource(getattr(module, name))
    assert src.count(old) == 1, (name, old)
    space = dict(vars(module))
    exec(src.replace(old, new), space)
    keep = getattr(module, name)
    setattr(module, name, space[name])
    try:
        check()
    except AssertionError as e:
        assert named in str(e), (f"the mutant of {name} ({old!r} -> {new!r}) failed another assert than {named!r}", str(e))
        return
    finally:
        setattr(module, name, keep)
    raise AssertionError(f"the mutant of {name} passed: {old!r} -> {new!r}")


def test_gt_nodes():
    """E493: gt_intersections "nodes" = the stored lane GT whose node table keeps the nodes on the connectors inside an intersection (`lane_tok_data.crossing_nodes`:
    in_intersection false on every segment of a copy), for the one run only, in a table cache of its own. On a toy: the connector gets nodes and short links
    along it where the stored table has one long link over it; the event nodes and their flags are the same in both; the pixel targets and the centre lines
    of the training (which do not read in_intersection) and the lane GT of the VAL gate (`qgraph_eval.Frame.ref`, `LaneRef`) stay the stored ones, and the
    score GT is the stored one whatever the training form; the live loader reads the stored graph once. label_cover "own" is refused outside the one run
    too. The hand mutants of NODES_MUTANTS fail their asserts"""
    _check_gt_nodes()
    for module, name, old, new, named in NODES_MUTANTS:
        _mutant_fails(module, name, old, new, _check_gt_nodes, named)
    on = cfg_of(gt_intersections="nodes")
    assert parsed(on, "stage2")["gt_intersections"] == "nodes"
    refused(lambda: LT.stage_args(chain_of(gt_intersections="nodes"), "stage2"), "one run only")
    refused(lambda: JLT.parse_args(LT.stage_args(on, "stage2") + ["--gt-table", "refined"]), "on the stored splits")
    assert parsed(cfg_of(), "stage2")["label_cover"] == "near" and JLT.RECIPE_DEFAULTS["label_cover"] == "near" and "label_cover" in JLT.RECIPE
    refused(lambda: parsed(with_block(chain_of(), "stage2", label_cover="own"), "stage2"), "built for the one run")


def test_keys():
    need = {"stage1": ["--name", "x"], "stage2": ["--name", "x", "--head-run", "h", "--train-nodes", "1"]}
    for stage, parse in PARSE.items():
        keys = {"head_seed" if k == "head_seed_offset" else k for k in BASE[stage]}          # stage 1's head seed is seed + the offset
        want = set(vars(parse(need[stage]))) - set(RUN_GIVES)
        assert keys == want, (f"{stage}: options of the trainer without a key of base.json {sorted(want - keys)}, keys without an option "
                              f"{sorted(keys - want)}")
    want = set(vars(QGT.parse_args(["--name", "x"]))) - set(RUN_GIVES) - set(STAGE0_GIVES) - {"soft_nms"}       # soft_nms: made from soft_nms_mnms
    assert set(BASE["stage0"]) == {"enabled", "e271_from", "e292_from"} | set(LT.STAGE0), sorted(BASE["stage0"])
    for key in ("e271_from", "e292_from"):
        assert BASE["stage0"][key] is None and f"stage0.{key}" in BASE["_weights_from"], f"{key}: off in the base config, named as a source of weights"
    for part in LT.STAGE0:
        assert set(BASE["stage0"][part]) == want, f"stage0.{part}: options of qgraph_train without a key {sorted(want - set(BASE['stage0'][part]))}, keys without one {sorted(set(BASE['stage0'][part]) - want)}"


def test_stage0_tokens():
    """the parts of stage 0 from the base config are the recipes of the champion's B' (E271 a, E273 p, E292 a: v1 ledger), chained through the run's folders;
    tokens.enabled makes stage 1 read the run's own cache"""
    cfg = dict(chain_of(), stage0=dict(BASE["stage0"], enabled=1), tokens=dict(BASE["tokens"], enabled=1))
    assert [p for p in LT.STAGE0 if LT.runs_part(cfg, p)] == ["e271", "e273", "e292"], "the base config: e293 (the sigma chain's pyramid part, phases []) is skipped"
    got = {p: vars(QGT.parse_args(LT.stage0_args(cfg, p))) for p in LT.STAGE0 if LT.runs_part(cfg, p)}
    assert {k: got["e271"][k] for k in ("phases", "steps", "bs", "width", "gate_phases")} == dict(phases=[1], steps=[4000], bs=8, width=48, gate_phases=[]), got["e271"]
    assert got["e273"]["steps"] == [QGT.STEPS[k] for k in range(2, 8)] and got["e273"]["gate_phases"] == [] and got["e273"]["soft_nms"] is None and got["e273"]["resume_from"] is None
    assert got["e273"]["head"] == got["e292"]["head"] == "runs/E1.a_s1/stage0/e271/model.pt" and got["e292"]["resume_from"] == "runs/E1.a_s1/stage0/e273/model.pt"
    assert {k: got["e292"][k] for k in ("phases", "steps", "bs", "gate_phases", "gate_node_prec", "gate_node_rec", "soft_nms", "name", "seed")} == dict(
        phases=[3, 4, 5, 6, 9], steps=[3000, 2500, 1000, 750, 1000], bs=4, gate_phases=[3], gate_node_prec=0.75, gate_node_rec=0.5, soft_nms=["mnms", 1.75, 0.1],
        name="E1.a_s1/stage0/e292", seed=1)
    # the sigma chain's part e293 (PLAN_sigma_chain.md): off with empty phases; with its phases it resumes from the part before, or from a finished B' (e292_from),
    # which then replaces the parts e271 - e292; its recipe is E292's (gates, soft NMS, batch) and the pixel scale of the pyramid is its own key
    on = dict(cfg["stage0"]["e293"], phases=[10, 3], steps=[1500, 3000], pix_sigma=1)
    full = dict(cfg, stage0=dict(cfg["stage0"], e293=on))
    assert [p for p in LT.STAGE0 if LT.runs_part(full, p)] == ["e271", "e273", "e292", "e293"]
    a = vars(QGT.parse_args(LT.stage0_args(full, "e293")))
    assert (a["resume_from"], a["head"], a["name"]) == ("runs/E1.a_s1/stage0/e292/model.pt", "runs/E1.a_s1/stage0/e271/model.pt", "E1.a_s1/stage0/e293"), a
    assert (a["phases"], a["steps"], a["pix_sigma"]) == ([10, 3], [1500, 3000], 1), a
    assert {k: a[k] for k in ("bs", "gate_phases", "gate_node_prec", "gate_node_rec", "soft_nms")} == dict(bs=4, gate_phases=[3], gate_node_prec=0.75, gate_node_rec=0.5,
                                                                                                         soft_nms=["mnms", 1.75, 0.1]), "e293 trains with E292's recipe"
    chain = dict(cfg, stage0=dict(cfg["stage0"], e271_from="runs/e271_a_s{seed}", e292_from="runs/e292_a_s{seed}", e293=on))
    assert LT.e292_from(cfg) is None and LT.e292_from(chain) == "runs/e292_a_s1"
    assert [p for p in LT.STAGE0 if LT.runs_part(chain, p)] == ["e293"], "e292_from replaces the parts e271 - e292"
    a = vars(QGT.parse_args(LT.stage0_args(chain, "e293")))
    assert (a["resume_from"], a["head"]) == ("runs/e292_a_s1/model.pt", "runs/e271_a_s1/model.pt"), a
    assert JLT.B_ARGS == dict(width=got["e292"]["width"], soft_nms=got["e292"]["soft_nms"]), "the B' that the one-run trainer builds is the champion's B' of stage 0 (E292 a)"
    assert parsed(cfg, "stage1")["ident"] == "runs/E1.a_s1/tokens" and LT.tokens_b(cfg) == "runs/E1.a_s1/stage0"
    assert LT.tokens_b(dict(cfg, stage0=BASE["stage0"])) == "runs/e292_a_s1", "tokens without stage 0: the stored B' of stage 1's ident"
    for stage in ("stage0", "tokens"):                                                         # the base config: both off, the steps refuse
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "c.json")
            json.dump(chain_of(), open(p, "w", encoding="utf-8"))
            refused(lambda: LT.main([stage, p]), "enabled is 0")


def test_stage0_labels():
    """PLAN_split_spline P7: the run's labels (gt_splits, gt_table) reach the parts of stage 0 after the E271 head, which reads the old graph GT; stage0.e271_from
    names a finished E271 head that replaces the run's own first part; a run with labels of its own needs its token cache, and no longer refuses a stage 0"""
    top = dict(tokens=dict(BASE["tokens"], enabled=1))
    cfg = dict(chain_of(), stage0=dict(BASE["stage0"], enabled=1), **top)
    plain = {p: LT.stage0_args(cfg, p) for p in LT.STAGE0}
    assert not any("--gt-splits" in a or "--gt-table" in a for a in plain.values()), "a run on the stored GT passes no labels to stage 0"
    assert LT.e271_from(cfg) is None and LT.e271_head(cfg) == "runs/E1.a_s1/stage0/e271/model.pt"
    own = dict(cfg, gt_splits="parting", gt_table="refined")
    got = {p: LT.stage0_args(own, p) for p in LT.STAGE0}
    assert "--gt-splits" not in got["e271"] and "--gt-table" not in got["e271"], "the grid head reads the old graph GT: no labels"
    for p in ("e273", "e292"):
        a = vars(QGT.parse_args(got[p]))
        assert (a["gt_splits"], a["gt_table"]) == ("parting", "refined"), (p, a)
        assert got[p][got[p].index("--gt-splits") + 1] == "parting" and got[p][got[p].index("--gt-table") + 1] == "refined"
    table_only = vars(QGT.parse_args(LT.stage0_args(dict(own, gt_splits=None), "e273")))                      # the control arm of E453
    assert (table_only["gt_splits"], table_only["gt_table"]) == ("joint", "refined"), "the refined table alone: the splits as stored, the table reaches stage 0"
    splits_only = vars(QGT.parse_args(LT.stage0_args(dict(own, gt_table=None), "e273")))
    assert (splits_only["gt_splits"], splits_only["gt_table"]) == ("parting", None), "the parted splits alone"
    from_stored = dict(own, stage0=dict(own["stage0"], e271_from="runs/e271_a_s{seed}"))
    assert LT.e271_from(from_stored) == "runs/e271_a_s1" and LT.e271_head(from_stored) == "runs/e271_a_s1/model.pt"
    for p in ("e273", "e292"):
        a = LT.stage0_args(from_stored, p)
        assert a[a.index("--head") + 1] == "runs/e271_a_s1/model.pt", (p, a)
    assert LT.stage0_args(from_stored, "e292")[LT.stage0_args(from_stored, "e292").index("--resume-from") + 1] == "runs/E1.a_s1/stage0/e273/model.pt"
    # a run with labels of its own still needs its own cache and stage 1
    refused(lambda: LT.stage0_args(dict(own, tokens=dict(BASE["tokens"], enabled=0)), "e273"), "tokens.enabled")
    refused(lambda: LT.stage0_args(dict(own, from_run="E0.x_s0"), "e273"), "another GT")
    # the step: the first part is skipped for e271_from, its head must be there
    trained = []
    keep = BP.RUNS, QGT.main
    with tempfile.TemporaryDirectory() as tmp:
        try:
            def fake(argv, step_dir):
                trained.append(argv[argv.index("--name") + 1])
                folder = os.path.join(tmp, argv[argv.index("--name") + 1])
                os.makedirs(folder, exist_ok=True)
                for f in ("model.pt", ".done"):
                    open(os.path.join(folder, f), "w").close()
            BP.RUNS, QGT.main = tmp, fake
            cfg_p = os.path.join(tmp, "c.json")
            json.dump(dict(from_stored, name="E1.a_s1", out_root=tmp, stage0=dict(from_stored["stage0"], e271_from="runs/head_s{seed}")), open(cfg_p, "w", encoding="utf-8"))
            refused(lambda: LT.main(["stage0", cfg_p]), "no finished E271 head at runs/head_s1")
            os.makedirs(os.path.join(tmp, "head_s1"))
            open(os.path.join(tmp, "head_s1", "model.pt"), "w").close()
            refused(lambda: LT.main(["stage0", cfg_p]), "no finished E271 head")                       # a model.pt alone is not a finished run
            open(os.path.join(tmp, "head_s1", "status.json"), "w", encoding="utf-8").write('{"state": "running"}')
            refused(lambda: LT.main(["stage0", cfg_p]), "no finished E271 head")
            open(os.path.join(tmp, "head_s1", "status.json"), "w", encoding="utf-8").write('{"state": "done"}')      # the runs of v1: no .done, the state says it
            assert not trained, "a part trained although the E271 head was refused"
            # a bad label config is refused before any part trains
            bad_p = os.path.join(tmp, "bad.json")
            json.dump(dict(from_stored, name="E1.b_s1", out_root=tmp, tokens=dict(BASE["tokens"], enabled=0)), open(bad_p, "w", encoding="utf-8"))
            refused(lambda: LT.main(["stage0", bad_p]), "tokens.enabled")
            assert not trained and not os.path.exists(os.path.join(tmp, "E1.b_s1", "stage0")), "a part trained or a folder was made for a refused config"
            assert LT.main(["stage0", cfg_p]) == 0 and trained == ["E1.a_s1/stage0/e273", "E1.a_s1/stage0/e292"], trained
        finally:
            BP.RUNS, QGT.main = keep


def test_e292_from_step():
    """stage0.e292_from takes a B' folder with a model.pt: the stored runs/e292_a_s0 / _s1 hold model.pt, log.txt, train.log and no marker (no .done, no
    status.json), and the step used to refuse them (`finished`); a folder without a model.pt is still refused; e271_from keeps `finished`"""
    chain = dict(chain_of(), stage0=dict(BASE["stage0"], enabled=1, e271_from="runs/head_s{seed}", e292_from="runs/bprime_s{seed}",
                                       e293=dict(BASE["stage0"]["e293"], phases=[10, 3], steps=[1500, 3000], pix_sigma=1)), tokens=dict(BASE["tokens"], enabled=1))
    trained = []
    keep = BP.RUNS, QGT.main
    with tempfile.TemporaryDirectory() as tmp:
        try:
            def fake(argv, step_dir):
                trained.append((argv[argv.index("--name") + 1], argv[argv.index("--resume-from") + 1]))
                folder = os.path.join(tmp, argv[argv.index("--name") + 1])
                os.makedirs(folder, exist_ok=True)
                for f in ("model.pt", ".done"):
                    open(os.path.join(folder, f), "w").close()
            BP.RUNS, QGT.main = tmp, fake
            cfg_p = os.path.join(tmp, "c.json")
            json.dump(dict(chain, name="E1.a_s1", out_root=tmp), open(cfg_p, "w", encoding="utf-8"))
            head, bprime = os.path.join(tmp, "head_s1"), os.path.join(tmp, "bprime_s1")
            os.makedirs(head)
            for f in ("model.pt", ".done"):
                open(os.path.join(head, f), "w").close()                                                  # a finished E271 head
            refused(lambda: LT.main(["stage0", cfg_p]), "no B' (a model.pt) at runs/bprime_s1")           # no folder
            os.makedirs(bprime)
            for f in ("log.txt", "train.log"):
                open(os.path.join(bprime, f), "w").close()
            refused(lambda: LT.main(["stage0", cfg_p]), "no B' (a model.pt) at runs/bprime_s1")           # a folder without model.pt
            assert not trained, "a part trained although the B' was refused"
            open(os.path.join(bprime, "model.pt"), "w").close()                                           # as the stored runs: model.pt, no .done, no status.json
            assert not LT.finished(bprime) and LT.main(["stage0", cfg_p]) == 0
            assert trained == [("E1.a_s1/stage0/e293", "runs/bprime_s1/model.pt")], trained
            os.remove(os.path.join(head, ".done"))                                                        # the E271 head still needs its marker
            refused(lambda: LT.main(["stage0", cfg_p]), "no finished E271 head")
        finally:
            BP.RUNS, QGT.main = keep


def test_recipe():
    gone = [r for r in REF.values() if not os.path.isdir(os.path.join(BP.RUNS, r))]
    if gone:
        print(f"part 3 skipped: {gone} not on this machine (the recipe of the base config is not compared with a trained run)")
        return False
    recipe = {"stage1": lambda c: parsed(c, "stage1"),       # jtoken_train.train stores these as the run's args (it changes only a smoke run's steps)
              "stage2": lambda c: JLT.resolve(JLT.parse_args(LT.stage_args(c, "stage2")), BP.RUNS)}
    check = {"stage1": JKT.check_start, "stage2": JLT.check_start}
    for stage, change in (("stage1", dict(none_weight=1.0)), ("stage2", dict(b_weight=0.0))):
        cfg, run = cfg_of(REF[stage], 0), os.path.join(BP.RUNS, REF[stage], stage)
        if stage == "stage1":          # D231: the base config takes fork_loss all (D223) for stage 1 too; no stage 1 of a champion has trained with it yet
            cfg = with_block(cfg, stage, fork_loss=None)
        check[stage](recipe[stage](cfg), run)
        refused(lambda: check[stage](recipe[stage](with_block(cfg, stage, **change)), run), "of another run")
    return True


if __name__ == "__main__":
    test_argv()
    test_from_run()
    test_random_head()
    test_one_run()
    test_width_context()
    test_gt_intersections()
    test_gt_nodes()
    test_keys()
    test_stage0_tokens()
    test_stage0_labels()
    test_e292_from_step()
    print("test_lane_train ok: the argv of the base config, every key of a block reaches its option, from_run, the random head of E456, the one run of E457, the outline labels of D221, the crossing nodes and label cover of E493; keys = options; stage 0 = the recipes of B', tokens, the labels and the E271 head of a run; "
          + ("the recipes of " + " and ".join(REF.values()) if test_recipe() else "NO recipe check"))
