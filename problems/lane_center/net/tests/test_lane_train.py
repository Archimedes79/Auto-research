"""Spec test of the entry of the two training stages (`training/train/lane_train.py`) and of the base config (`training/configs/base.json`):
every setting of a trainer is a key of the base config, so an arm of a card can set it (`research check` refuses a key the base config lacks).

    python -P -m lane_center.net.tests.test_lane_train          # CPU, seconds after the imports; part 3 reads the run root, nothing is written there

1. argv: `options` on a toy block (known answer); the argv of the base config parses to what the two argv lists of before this rule parsed to
   (OLD: the champion's recipe did not move); every key of a block, set to another value, reaches the trainer's option of its name; `from_run`; the random
   head of E456 (no head run, stage 1's cache); the one run from the E271 grid head of E457 (no head run, no B' run, the E271 head's file, the refusals);
   the arm of E469 on top of it (the widths, the appended levels, the exchange, the move, the own path, the detached link assignment) and its refusals.
2. keys: the keys of the blocks stage1 / stage2 and of every part of stage0 are exactly the options of their parsers, without what the run gives;
   the parts of stage0 are the recipes of B' (E271 a, E273 p, E292 a) chained through the run's folders; tokens.enabled points stage 1 at the run's cache.
3. recipe: the trainers take the argv of the base config for the recipe of the trained run REF (`check_start`: the same recipe is resumed) and
   refuse it with one setting changed. Skipped with a printed line where the run root does not hold REF.
An adoption that changes the champion's recipe changes OLD and REF here with it."""
import json
import os
import tempfile

from lane_center.training.train import lane_train as LT
from lane_center.training import bflc_paths as BP
from lane_center.training.train import jlive_train as JLT
from lane_center.training.train import jtoken_train as JKT
from lane_center.training.train import qgraph_train as QGT

BASE = json.load(open(os.path.join(BP.ROOT, "training", "configs", "base.json"), encoding="utf-8"))
PARSE = {"stage1": JKT.parse_args, "stage2": JLT.parse_args}
REF = "E398.retrain_s0"                                                    # the champion's recipe trained from the base config (2026-11-27)
# the argv of the run E1.a_s1 (seed 1) as lane_train built them before it passed the whole blocks
OLD = {"stage1": ["--name", "E1.a_s1/stage1", "--seed", "1", "--head-seed", "3", "--ident", "e292_a", "--none-weight", "0.25", "--steps", "12000",
                  "--bs", "8", "--lr", "0.001", "--workers", "4"],
       "stage2": ["--name", "E1.a_s1/stage2", "--seed", "1", "--head-run", "E1.a_s1/stage1", "--train-nodes", "1", "--live-inputs", "1",
                  "--steps", "3000", "--bs", "8", "--lr", "0.0001", "--workers", "4", "--output-snap", "map", "--deliver-nms", "dir14",       # D167: delivered with the two steps
                  "--node-pos", "none", "--curve-weight", "1.0"]}                                          # D182: no node position loss, the link curve loss
# another value for every key of a block (stage 2 in two sets: the pyramid needs train_nodes and live_inputs at 1); a new key gets a value here
SET = {"stage1": [dict(ident="e273_p", head_seed_offset=5, none_weight=0.5, steps=7, bs=3, lr=0.5, workers=1)],
       "stage2": [dict(head_run="h_s{seed}", b_run="runs/b_s{seed}", b_state_from="c_s{seed}", head_seed=9, b_weight=0.5, train_pyr=1, pyr_lr_mult=0.1, steps=7, bs=3,
                       lr=0.5, workers=1),
                  dict(train_nodes=0, live_inputs=0, token_nms="dir14", output_snap=None, deliver_nms=None, fork_loss="all", node_pos="lateral", assign_map=1,
                       curve_weight=0.5, assign_level="link", assign_detach=1, ctx="road", ctx_rounds=2, road_weight=0.5, ctx_lr_mult=0.5, ctx_init="p_s{seed}"),      # D200: the sketch's context
                  dict(head_init="random", ident="e273_p", none_weight=0.5, node_lr_mult=0.5, curve_ramp=7, guard_ratio=2.0),      # E456: a random head (no head run), the node head's lr, the curve ramp, fit's guard
                  dict(head_init="random", none_weight=0.5, train_pyr=1, b_init="e271", e271_from="runs/e271_a_s{seed}/model.pt", pixel_weight=0.5, token_ramp=7, pyr_shield=5),      # E457: one run from the E271 grid head
                  dict(head_init="random", none_weight=0.5, train_pyr=1, b_init="random", node_d=32, head_d=32, head_ffn=40, ctx_append="4,8", xrounds=3, xloss=0.25, move=1, curve_own=1)]}      # E469
E456 = dict(head_init="random", none_weight=0.25, steps=15000, lr=0.001, node_lr_mult=0.1, curve_weight=1.0, curve_ramp=5000, guard_ratio=1.5, node_pos="none")      # the arm live15k of the card
E457 = dict(head_init="random", none_weight=0.25, steps=20000, lr=0.0005, train_pyr=1, node_pos="none", curve_weight=1.0, b_init="e271", e271_from="runs/e271_a_s{seed}/model.pt", pixel_weight=1.0, token_ramp=4000, pyr_shield=4000)  # the arm ramp of the card
E469 = dict(head_init="random", none_weight=0.25, b_init="e271", e271_from="runs/e271_a_s{seed}/model.pt", train_nodes=1, train_pyr=1, steps=20000, bs=8, lr=0.001, node_lr_mult=1.0, pyr_lr_mult=0.2, pixel_weight=1.0,
            token_ramp=0, pyr_shield=0, curve_weight=1.0, guard_ratio=1.5, node_pos="none", node_d=128, head_d=128, head_ffn=256, ctx_append="4,8", xrounds=2, xloss=0.5, move=1, curve_own=1, assign_map=1, assign_level="link",
            assign_detach=1)                                                   # the arm p2 of the card, key by key
RUN_GIVES = ("name", "seed", "smoke")                                      # no setting of a card: the run's name and seed; the 20-step plumbing run
STAGE0_GIVES = ("head", "resume_from")                                     # the chain of stage 0: the run's own E271 head and the part before


def cfg_of(name="E1.a_s1", seed=1, **top):
    return dict(BASE, name=name, seed=seed, out_root=BP.RUNS, **top)


def with_block(cfg, stage, **settings):
    return dict(cfg, **{stage: dict(cfg[stage], **settings)})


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
    cfg = cfg_of()
    for stage in PARSE:
        assert parsed(cfg, stage) == vars(PARSE[stage](OLD[stage])), f"{stage}: the base config is no longer the recipe of before"
        assert {k for s in SET[stage] for k in s} == set(BASE[stage]), f"{stage}: SET names other keys than the block {sorted(BASE[stage])}"
        for other in SET[stage]:
            assert all(BASE[stage][k] != v for k, v in other.items()), f"{stage}: a value of SET is the base config's"
            got = parsed(with_block(cfg, stage, **other), stage)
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
        got = parsed(cfg_of(from_run=form), "stage2")
        assert got["head_run"] == "E9.b_s1/stage1" and got["name"] == "E1.a_s1/stage2", got
    refused(lambda: LT.stage_args(cfg_of(from_run="/elsewhere/E9.b_s1"), "stage2"), "not a run below the run root")
    refused(lambda: LT.stage_args(with_block(cfg_of(from_run="runs/E9.b_s1"), "stage2", head_run="h"), "stage2"), "both name the head of stage 1")
    trained = []
    keep = BP.RUNS, JKT.main
    with tempfile.TemporaryDirectory() as tmp:
        try:
            BP.RUNS, JKT.main = tmp, lambda argv: trained.append(argv)                       # (the run root of this test; no real training)
            for name, top in (("own", {}), ("other", dict(from_run=os.path.join(tmp, "E9.b_s1")))):
                with open(os.path.join(tmp, name + ".json"), "w", encoding="utf-8") as fh:
                    json.dump(cfg_of(**top), fh)
            refused(lambda: LT.main(["stage1", os.path.join(tmp, "other.json")]), "its stage 1 is not complete")
            os.makedirs(os.path.join(tmp, "E9.b_s1", "stage1"))
            open(os.path.join(tmp, "E9.b_s1", "stage1", ".done"), "w").close()
            assert LT.main(["stage1", os.path.join(tmp, "other.json")]) == 0 and not trained, "stage 1 was trained although from_run has one"
            assert LT.main(["stage1", os.path.join(tmp, "own.json")]) == 0 and trained == [LT.stage_args(cfg_of(), "stage1")], trained
        finally:
            BP.RUNS, JKT.main = keep


def test_random_head():
    """E456: stage2.head_init random: stage 2 gets no `--head-run` (the run has no stage 1), its cache is the one stage 1 reads (the stored one, the run's own with
    tokens.enabled, or the block's own), the arm of the card parses to its settings; a head run, from_run and a missing none weight are refused; the options the base
    config leaves null are the trainer's defaults (the stage-1 head as before)"""
    cfg = with_block(cfg_of(), "stage2", **E456)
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
    older = {k: v for k, v in BASE["stage2"].items() if k not in ("head_init", "ident", "none_weight", "node_lr_mult", "curve_ramp", "guard_ratio")}
    assert LT.stage_args(dict(cfg_of(), stage2=older), "stage2") == LT.stage_args(cfg_of(), "stage2"), "a base config of before E456 (without its keys) reads as off"
    off = parsed(cfg_of(), "stage2")
    assert (off["head_init"], off["ident"], off["none_weight"], off["node_lr_mult"], off["curve_ramp"], off["guard_ratio"]) == ("stage1", None, None, 1.0, 0, None), off


def test_one_run():
    """E457: stage2.b_init e271: stage 2 gets no `--head-run` and no `--b-run` (the one run builds B' itself), the stored cache's ident for the frames' order, the E271 head's file with the run's seed; the card's arm parses to its settings; every incompatible combination is refused
    (from_run, a head run, a B' run, a start state, a head from stage 1, no E271 file, the E271 file or the pixel / ramp / shield options without b_init, a frozen pyramid or node head, a ramp or shield longer than the run, --curve-ramp with --token-ramp, the run's own stage 0 or token cache); off: the trainer's defaults"""
    cfg = with_block(cfg_of(), "stage2", **E457)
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
    older = {k: v for k, v in BASE["stage2"].items() if k not in ("b_init", "e271_from", "pixel_weight", "token_ramp", "pyr_shield")}
    assert LT.stage_args(dict(cfg_of(), stage2=older), "stage2") == LT.stage_args(cfg_of(), "stage2"), "a base config of before E457 (without its keys) reads as off"
    off = parsed(cfg_of(), "stage2")
    assert (off["b_init"], off["e271_from"], off["pixel_weight"], off["token_ramp"], off["pyr_shield"]) == (None, None, 0.0, 0, 0), off


def test_proposal2():
    """E469: the card's arm p2 parses to its settings (ctx_append as the list of levels); every new option off by default; a base config without the keys reads as off; the refusals"""
    cfg = with_block(cfg_of(), "stage2", **E469)
    got = parsed(cfg, "stage2")
    want = dict(E469, e271_from="runs/e271_a_s1/model.pt", ctx_append=[4, 8])
    assert {k: got[k] for k in want} == want and got["head_run"] is None and got["b_run"] is None, {k: (got[k], v) for k, v in want.items() if got[k] != v}
    new = ("node_d", "head_d", "head_ffn", "ctx_append", "xrounds", "xloss", "move", "curve_own")
    off = parsed(cfg_of(), "stage2")
    assert [off[k] for k in new] == [None, None, None, None, 0, 0.0, 0, 0] and [JLT.RECIPE_DEFAULTS[k] for k in new] == [off[k] for k in new] and set(new) <= set(JLT.RECIPE), [off[k] for k in new]
    older = {k: v for k, v in BASE["stage2"].items() if k not in new}
    assert LT.stage_args(dict(cfg_of(), stage2=older), "stage2") == LT.stage_args(cfg_of(), "stage2"), "a base config of before E469 (without its keys) reads as off"
    no = lambda text, **k: refused(lambda: parsed(with_block(cfg, "stage2", **k), "stage2"), text)  # noqa: E731
    stage1 = lambda **k: refused(lambda: parsed(with_block(cfg_of(), "stage2", **k), "stage2"), "need")  # noqa: E731
    for k, v in (("node_d", 128), ("ctx_append", "4,8"), ("head_d", 128), ("head_ffn", 256), ("xrounds", 2), ("move", 1), ("xloss", 0.5)):
        stage1(**{k: v})                                                       # without b_init / a random head
    no("with --assign-level link --assign-detach 1 only", assign_detach=0)
    no("with --assign-level link --assign-detach 1 only", assign_level="node")
    no("a positive multiple of 8", node_d=100)
    no("a multiple of the 4 heads", head_d=130)
    no("need --xrounds", xrounds=0, move=1)
    no("need --xrounds", xrounds=0, move=0)
    no("--curve-own 1 needs --curve-weight", curve_weight=0.0)
    for bad in ("4,16", "8,8"):
        refused(lambda: parsed(with_block(cfg, "stage2", ctx_append=bad), "stage2"), "2")      # argparse's own exit (code 2; its message is on stderr)


def test_keys():
    need = {"stage1": ["--name", "x"], "stage2": ["--name", "x", "--head-run", "h", "--train-nodes", "1"]}
    for stage, parse in PARSE.items():
        keys = {"head_seed" if k == "head_seed_offset" else k for k in BASE[stage]}          # stage 1's head seed is seed + the offset
        want = set(vars(parse(need[stage]))) - set(RUN_GIVES)
        assert keys == want, (f"{stage}: options of the trainer without a key of base.json {sorted(want - keys)}, keys without an option "
                              f"{sorted(keys - want)}")
    want = set(vars(QGT.parse_args(["--name", "x"]))) - set(RUN_GIVES) - set(STAGE0_GIVES) - {"soft_nms"}       # soft_nms: made from soft_nms_mnms
    assert set(BASE["stage0"]) == {"enabled"} | set(LT.STAGE0), sorted(BASE["stage0"])
    for part in LT.STAGE0:
        assert set(BASE["stage0"][part]) == want, f"stage0.{part}: options of qgraph_train without a key {sorted(want - set(BASE['stage0'][part]))}, keys without one {sorted(set(BASE['stage0'][part]) - want)}"


def test_stage0_tokens():
    """the parts of stage 0 from the base config are the recipes of the champion's B' (E271 a, E273 p, E292 a: v1 ledger), chained through the run's folders;
    tokens.enabled makes stage 1 read the run's own cache"""
    cfg = dict(cfg_of(), stage0=dict(BASE["stage0"], enabled=1), tokens=dict(BASE["tokens"], enabled=1))
    got = {p: vars(QGT.parse_args(LT.stage0_args(cfg, p))) for p in LT.STAGE0}
    assert {k: got["e271"][k] for k in ("phases", "steps", "bs", "width", "gate_phases")} == dict(phases=[1], steps=[4000], bs=8, width=48, gate_phases=[]), got["e271"]
    assert got["e273"]["steps"] == [QGT.STEPS[k] for k in range(2, 8)] and got["e273"]["gate_phases"] == [] and got["e273"]["soft_nms"] is None and got["e273"]["resume_from"] is None
    assert got["e273"]["head"] == got["e292"]["head"] == "runs/E1.a_s1/stage0/e271/model.pt" and got["e292"]["resume_from"] == "runs/E1.a_s1/stage0/e273/model.pt"
    assert {k: got["e292"][k] for k in ("phases", "steps", "bs", "gate_phases", "gate_node_prec", "gate_node_rec", "soft_nms", "name", "seed")} == dict(
        phases=[3, 4, 5, 6, 9], steps=[3000, 2500, 1000, 750, 1000], bs=4, gate_phases=[3], gate_node_prec=0.75, gate_node_rec=0.5, soft_nms=["mnms", 1.75, 0.1],
        name="E1.a_s1/stage0/e292", seed=1)
    assert JLT.B_ARGS == dict(width=got["e292"]["width"], soft_nms=got["e292"]["soft_nms"]), "the B' that the one-run trainer builds is the champion's B' of stage 0 (E292 a)"
    assert parsed(cfg, "stage1")["ident"] == "runs/E1.a_s1/tokens" and LT.tokens_b(cfg) == "runs/E1.a_s1/stage0"
    assert LT.tokens_b(dict(cfg, stage0=BASE["stage0"])) == "runs/e292_a_s1", "tokens without stage 0: the stored B' of stage 1's ident"
    for stage in ("stage0", "tokens"):                                                         # the base config: both off, the steps refuse
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "c.json")
            json.dump(cfg_of(), open(p, "w", encoding="utf-8"))
            refused(lambda: LT.main([stage, p]), "enabled is 0")


def test_recipe():
    run = os.path.join(BP.RUNS, REF)
    if not os.path.isdir(run):
        print(f"part 3 skipped: {run} is not on this machine (the recipe of the base config is not compared with a trained run)")
        return False
    recipe = {"stage1": lambda c: parsed(c, "stage1"),       # jtoken_train.train stores these as the run's args (it changes only a smoke run's steps)
              "stage2": lambda c: JLT.resolve(JLT.parse_args(LT.stage_args(c, "stage2")), BP.RUNS)}
    check = {"stage1": JKT.check_start, "stage2": JLT.check_start}
    # REF was trained before D167 and D182: the delivered steps and the two losses of D182 off (no run is trained from the base config of D182 yet)
    cfg = with_block(cfg_of(REF, 0), "stage2", output_snap=None, deliver_nms=None, node_pos=None, curve_weight=None)
    for stage, change in (("stage1", dict(none_weight=1.0)), ("stage2", dict(b_weight=0.0))):
        check[stage](recipe[stage](cfg), os.path.join(run, stage))
        refused(lambda: check[stage](recipe[stage](with_block(cfg, stage, **change)), os.path.join(run, stage)), "of another run")
    return True


if __name__ == "__main__":
    test_argv()
    test_from_run()
    test_random_head()
    test_one_run()
    test_proposal2()
    test_keys()
    test_stage0_tokens()
    print("test_lane_train ok: the argv of the base config, every key of a block reaches its option, from_run, the random head of E456, the one run of E457, the arm of E469; keys = options; stage 0 = the recipes of B', tokens; "
          + ("the recipe of " + REF if test_recipe() else "NO recipe check"))
