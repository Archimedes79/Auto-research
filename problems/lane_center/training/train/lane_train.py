"""The training stages of a lane run, from the run's config (the worker composes it): stage 0 trains the lane head B' (qgraph_train: the parts
STAGE0, the blocks of `stage0`; only with stage0.enabled; `stage0.e271_from` = a finished E271 head in place of the run's own first part; `stage0.e292_from` = a
finished B' (E292 a) in place of the parts e271 - e292, so that only e293 runs: the part after e292, the sigma chain's pyramid (PLAN_sigma_chain.md), skipped
while its `phases` are empty; the run's gt_splits and gt_table reach the parts after e271), the step `tokens` builds the token cache of the run's B' into <run>/tokens (TRAIN and VAL,
`lane_tokcache.build`; only with tokens.enabled; B' = the run's stage 0, else the stored runs/<stage1.ident>_s<seed>), stage 1 trains the token head
on the frozen B' from the token cache (jtoken_train; with tokens.enabled its ident is the run's own cache, runs/<run>/tokens, which stage 2, the
predict step and the evaluation then read with the B' it was made from), stage 2 trains the head and B''s node head together (jlive_train). Each
stage writes its own folder below the run (<run>/stage0 with a folder per part, <run>/tokens, <run>/stage1, <run>/stage2), stage 0's last part's
model.pt is copied to <run>/stage0/model.pt, and stage 2's model.pt, byte for byte, into the run's folder, where the step `predict` reads it.
With both blocks off (the base config) the run uses the stored B' and its stored cache.
THE ROAD HEAD (D199; block `road`, off in the base config): a second output, the road-level graph, trained on a lane network that stays as it is
(road_train). With road.base null it follows stage 2 on the run's own network; with road.base (a model.pt, e.g. the champion's) the step `road` trains it
on that one. Either way the run's model.pt holds both.

    python -P -m lane_center.training.train.lane_train stage0|tokens|stage1|stage2|road <the run's config.json>

THE SKETCH'S CONTEXT (D200; PLAN_road_tokens.md; keys `ctx`, `ctx_rounds`, `road_weight`, `ctx_lr_mult`, `ctx_init` of the block `stage2` and the block `phase_r`, all off in the base config): stage 2 of a run
with `stage2.ctx` "road" and `phase_r.steps` > 0 first trains the road tokens alone (phase R, `ctx_pretrain`, folder <run>/phase_r, a step of the same worker slot: the worker's CONTROL stops it
too) and starts the joint training from them (`ctx_init` = <run>/phase_r). Without `phase_r.steps` the road tokens start at random (or from `stage2.ctx_init`, a run set by hand).

Config: the blocks `stage1` and `stage2` are the options of the two trainers, key by key (`options`: --<key with dashes> <value>; null = the
trainer's own default; a text may hold {seed}), so an arm of a card sets every one of them through the base config. What the run gives is in
no block: --name (<run>/<stage>), --seed, stage 1's --head-seed (seed + `head_seed_offset`: the champion's 2 / 3 for seeds 0 / 1) and stage
2's --head-run where its block leaves it null (`source`: the stage 1 of `from_run`, else the run's own). `from_run` (a card's `needs`) = a
run below the run root whose finished stage 1 this run starts from instead of training one. With stage2.head_init "random" (E456) stage 2
starts from no stage 1: its head is a seeded random init (stage2.head_seed, else the run's seed) that learns on the live tokens, its --none-weight is the
block's, its cache (--ident) the one stage 1 reads (`cache_ident`) unless the block names one; from_run is refused. With stage2.b_init "e271" (E457: one run from the E271 grid head
`stage2.e271_from`, the pyramid and the node head trained with the head: b_init, e271_from, pixel_weight, token_ramp, pyr_shield, `jlive_train`) stage 2 is the whole training: no stage 0, no token
cache of its own (stage0.enabled and tokens.enabled 0), no stage 1; it needs head_init "random", train_pyr 1 and no head_run / b_run / from_run. b_init "random" (E467): the same without
e271_from, the pyramid from its seeded init: no stored network. Such a one run takes the run's gt_splits / gt_table as it is (no token cache: it learns the
labels in its only stage). A stop request of the worker ends a stage only
through its exit (the trainers watch their own folder); a stage that is complete is not run again. Test: net/tests/test_lane_train.py"""
import argparse
import json
import os
import shutil
import sys

from lane_center.training import bflc_paths as BP

# the parts of stage 0 in order (blocks of stage0): the E271 grid head, B (E273 p: phases 2 - 7), B' (E292 a), E293 (the pyramid's additions of the sigma chain, then
# the E292 recipe on the changed maps; `runs_part`: off while its phases are empty)
STAGE0 = ("e271", "e273", "e292", "e293")


def options(block, seed):
    """a config block as a trainer's options: every key becomes --<key with dashes> <value>; a list --<key> <its values> (an empty one: the option alone);
    null is not passed (the trainer's own default); a text may hold {seed}"""
    argv = []
    for key, value in block.items():
        if value is None:
            continue
        values = value if isinstance(value, list) else [value]
        if any(isinstance(v, bool) or not isinstance(v, (int, float, str)) for v in values):
            raise SystemExit(f"config key {key!r}: {value!r} is no value of an option (a number, a text, a list of them or null)")
        argv += ["--" + key.replace("_", "-")] + [v.format(seed=seed) if isinstance(v, str) else str(v) for v in values]
    return argv


def source(cfg):
    """the run, as a path below the run root, whose stage 1 this run starts from: `from_run`, else the run itself"""
    if not cfg["from_run"]:
        return cfg["name"]
    rel = os.path.relpath(BP.resolve(cfg["from_run"].replace("{seed}", str(cfg["seed"]))), BP.RUNS).replace(os.sep, "/")       # a card's `runs/E9.b_s{seed}`
    if rel == "." or rel.startswith(".."):
        raise SystemExit(f"from_run {cfg['from_run']} is not a run below the run root {BP.RUNS}")
    return rel


def gt_splits(cfg):
    """D188: where the GT's splits and merges lie in this run ("joint": as stored; "parting": `lane_parting.parted`). A run with its own value trains every
    stage it reads on that GT: it needs its own token cache (stage 1 learns the cache's labels) and its own stage 1 (no from_run, no stage2.head_run). Its
    stage 0, when it trains one (stage0.enabled), learns the same labels (phases 2 - 9); without one it reads the stored B', which learned the stored GT"""
    s = cfg.get("gt_splits") or "joint"
    if s != "joint":
        own_labels(cfg, f"gt_splits {s}")
    return s


def gt_table(cfg):
    """D198: "refined" gives a run on the stored lane GT the refined training table (`lane_table`; the parted GT has it always), else None. As gt_splits, it
    needs its own token cache and stage 1, and stage 0 learns it too"""
    t = cfg.get("gt_table") or None
    if t:
        own_labels(cfg, f"gt_table {t}")
    return t


def own_labels(cfg, what):
    """a run with labels of its own trains every stage it reads on them: refused otherwise, `what` names the setting. The one run (stage2.b_init, E457 / E467)
    makes and reads no token cache: it trains B' and the head on the run's labels in its only stage (of a stored cache it takes the frames' order alone)"""
    if not (cfg.get("stage2") or {}).get("b_init") and not enabled(cfg, "tokens"):
        raise SystemExit(f"{what}: stage 1 would learn the labels of the stored cache (the stored GT, its table): set tokens.enabled 1")
    if cfg.get("from_run") or (cfg.get("stage2") or {}).get("head_run"):
        raise SystemExit(f"{what}: the head of from_run / stage2.head_run learned another GT: leave both empty")


def gt_intersections(cfg):
    """D221: where stop / exit and the intersection areas of the labels come from: "map" (the stored GT, the default), "outline" (the guessed outlines) or
    "outline_mapnodes" (E476: the outlines', the nodes placed by the map's intersections). Built for the one run only (stage2.b_init), which makes its labels
    itself; refused for the chain of stages"""
    s = cfg.get("gt_intersections") or "map"
    if s != "map" and not (cfg.get("stage2") or {}).get("b_init"):
        raise SystemExit(f"gt_intersections {s}: built for the one run only (stage2.b_init)")
    return s


def stage_args(cfg, stage):
    """the argv of a stage's trainer: what the run gives (module docstring), then the stage's config block (`options`)"""
    block = dict(cfg[stage])
    own = ["--name", f"{cfg['name']}/{stage}", "--seed", str(cfg["seed"])]
    if stage == "stage2" and gt_splits(cfg) != "joint":
        own += ["--gt-splits", gt_splits(cfg)]
    if stage == "stage2" and gt_table(cfg):
        own += ["--gt-table", gt_table(cfg)]
    if stage == "stage2" and gt_intersections(cfg) != "map":
        own += ["--gt-intersections", gt_intersections(cfg)]
    if stage == "stage1":
        gt_splits(cfg), gt_table(cfg)
        own += ["--head-seed", str(cfg["seed"] + int(block.pop("head_seed_offset")))]
        block["ident"] = cache_ident(cfg)
    elif block.get("head_init") == "random":                      # E456 (a base config of before it: off): no stage 1 to start from; the cache is the one stage 1 reads
        if cfg["from_run"]:
            raise SystemExit(f"stage2.head_init random starts from no stage 1, from_run {cfg['from_run']} names one: set one of them")
        block["ident"] = block.get("ident") or cache_ident(cfg)
        for part in ("stage0", "tokens"):                           # E457: the one run builds B' itself and makes no token cache of its own: the frames' order is the stored cache's
            if block.get("b_init") and enabled(cfg, part):
                raise SystemExit(f"stage2.b_init {block['b_init']} trains no stage 0 and makes no token cache: {part}.enabled must be 0 (B' is built by the run itself; the live loader reads the stored cache's frames.json for the frames' order)")
    elif block["head_run"] is None:
        block["head_run"] = f"{source(cfg)}/stage1"
    elif cfg["from_run"]:
        raise SystemExit(f"stage2.head_run {block['head_run']} and from_run {cfg['from_run']} both name the head of stage 1: set one")
    return own + options(block, cfg["seed"])


def enabled(cfg, block):
    """is the block `stage0` / `tokens` switched on (a config without the block: off)"""
    return bool((cfg.get(block) or {}).get("enabled", 0))


def own_tokens(cfg):
    """the folder of the run's own token cache (the step `tokens`), in the form stage 1 takes as its `ident`"""
    return f"runs/{cfg['name']}/tokens"


def cache_ident(cfg):
    """the token cache stage 1 reads: the run's own (the step `tokens`) in place of the stored one of the block stage1's `ident`"""
    return own_tokens(cfg) if enabled(cfg, "tokens") else cfg["stage1"].get("ident")


def tokens_b(cfg):
    """the B' of the step `tokens`: the run's own stage 0 when it trains one, else the B' of stage 1's ident (`lane_ptok_data.b_run`: runs/<ident>_s<seed>, or
    the B' of a cache folder)"""
    from lane_center.net.prep import lane_ptok_data as LP
    return f"runs/{cfg['name']}/stage0" if enabled(cfg, "stage0") else LP.b_run(cfg["stage1"]["ident"], cfg["seed"])


def e271_from(cfg):
    """`stage0.e271_from`: a finished E271 grid head (a run folder, a text that may hold {seed}) that the run's stage 0 starts from instead of training one (its
    grid head reads the old graph GT of B123, which the labels of the run do not touch); None: the run trains its own"""
    src = (cfg.get("stage0") or {}).get("e271_from")
    return src.format(seed=cfg["seed"]) if src else None


def e271_head(cfg):
    """the E271 head's model.pt that the B' parts of stage 0 start from"""
    return f"{e271_from(cfg)}/model.pt" if e271_from(cfg) else f"runs/{cfg['name']}/stage0/{STAGE0[0]}/model.pt"


def e292_from(cfg):
    """`stage0.e292_from`: a B' (a run folder with its model.pt, a text that may hold {seed}, e.g. runs/e292_a_s{seed}) that the run's stage 0 starts e293 from
    instead of training the parts e271 - e292; None: the run trains its own"""
    src = (cfg.get("stage0") or {}).get("e292_from")
    return src.format(seed=cfg["seed"]) if src else None


def runs_part(cfg, part):
    """does `part` of stage 0 run in this config: e271 unless a finished E271 head (`e271_from`) or B' (`e292_from`) stands in for it, e273 and e292 unless
    `e292_from` does, e293 when its `phases` are not empty (the base config: off)"""
    if part == "e271":
        return not (e271_from(cfg) or e292_from(cfg))
    if part in ("e273", "e292"):
        return not e292_from(cfg)
    return bool(((cfg.get("stage0") or {}).get(part) or {}).get("phases"))


def part_before(cfg, part):
    """the folder of the model a B' part resumes from: the part before it in the run's stage 0; for e293 the finished B' of `e292_from` when it is set"""
    if part == "e293" and e292_from(cfg):
        return e292_from(cfg)
    return f"runs/{cfg['name']}/stage0/{STAGE0[STAGE0.index(part) - 1]}"


def finished(folder):
    """a trainer's folder that has ended: a model.pt and a `.done`, or (the runs of v1, which have none) the status.json state 'done'"""
    if not os.path.isfile(os.path.join(folder, "model.pt")):
        return False
    if os.path.isfile(os.path.join(folder, ".done")):
        return True
    try:
        with open(os.path.join(folder, "status.json"), encoding="utf-8") as fh:
            return json.load(fh).get("state") == "done"
    except (OSError, ValueError):
        return False


def stage0_args(cfg, part):
    """the argv of a part of stage 0 (STAGE0): the part's block (`options`) and what the run gives: --name <run>/stage0/<part>, --seed, the E271 head of the run
    (--head, every part after e271: the run's own, or the finished one `stage0.e271_from` names) and the model of the part before (--resume-from, every part
    after the first B' part: `part_before`), and the run's labels (--gt-splits, --gt-table: every part after e271, whose grid head reads the old graph GT)"""
    own = ["--name", f"{cfg['name']}/stage0/{part}", "--seed", str(cfg["seed"])]
    i = STAGE0.index(part)
    if i > 0:
        own += ["--head", e271_head(cfg)]
        if gt_splits(cfg) != "joint":
            own += ["--gt-splits", gt_splits(cfg)]
        if gt_table(cfg):
            own += ["--gt-table", gt_table(cfg)]
    if i > 1:
        own += ["--resume-from", f"{part_before(cfg, part)}/model.pt"]
    return own + options(cfg["stage0"][part], cfg["seed"])


def phase_r_args(cfg, control_dir):
    """the argv of phase R (`ctx_pretrain`): the block `phase_r` as options, what the run gives (--name <run>/phase_r, --seed, --ident of stage 1's cache, --ctx-rounds of stage 2) and the folder whose CONTROL stops it"""
    block = {k: v for k, v in cfg["phase_r"].items() if k != "enabled"}
    rounds = cfg["stage2"].get("ctx_rounds")
    return ["--name", f"{cfg['name']}/phase_r", "--seed", str(cfg["seed"]), "--ident", cfg["stage1"]["ident"], "--control-dir", control_dir] \
        + (["--ctx-rounds", str(rounds)] if rounds else []) + options(block, cfg["seed"])


def road_args(cfg, base, control_dir=None):
    """the argv of the road head's trainer (road_train): the block `road` but `enabled` and `base`, on the network `base`, written into the run's model.pt;
    control_dir: the folder whose CONTROL stops it (None: its own)"""
    block = {k: v for k, v in cfg["road"].items() if k not in ("enabled", "base")}
    own = ["--name", f"{cfg['name']}/road", "--seed", str(cfg["seed"]), "--base", base, "--out", f"runs/{cfg['name']}/model.pt"]
    return own + (["--control-dir", control_dir] if control_dir else []) + options(block, cfg["seed"])


def main(argv):
    stage, cfg = argv[0], json.load(open(argv[1], encoding="utf-8"))
    if os.path.normpath(cfg["out_root"]) != os.path.normpath(BP.RUNS):
        raise SystemExit(f"the run's out_root {cfg['out_root']} is not the problem's run root {BP.RUNS}")
    gt_intersections(cfg)                                              # every step: the chain of stages would train on the map's labels unseen
    run_dir = os.path.join(BP.RUNS, cfg["name"])
    # the trainer's flag: a model.pt alone may be unchecked (a failed export)
    complete = lambda run, s: os.path.isfile(os.path.join(BP.RUNS, run, s, ".done"))
    if stage == "stage0":
        if not enabled(cfg, "stage0"):
            raise SystemExit("stage0.enabled is 0: the run uses the stored B' (set it to 1 to train one)")
        from trainkit import control
        from lane_center.training.train import qgraph_train
        # a bad config is refused before any part trains (the E271 part would run 4000 steps before e273's argv is made)
        gt_splits(cfg), gt_table(cfg)
        if e271_from(cfg) and not finished(os.path.dirname(BP.resolve(e271_head(cfg)))):
            raise SystemExit(f"stage0.e271_from: no finished E271 head at {e271_from(cfg)} (a model.pt and a .done, or the status 'done' of the runs of v1)")
        if e292_from(cfg):
            if not e271_from(cfg):
                raise SystemExit("stage0.e292_from needs stage0.e271_from: the gates of e293 read the E271 head")
            if not runs_part(cfg, "e293"):
                raise SystemExit("stage0.e292_from: the part e293 has no phases, nothing would run (e292_from replaces the parts e271 - e292 for e293)")
            # a model.pt is enough: the stored B' runs (runs/e292_a_s0, _s1) predate both markers (.done, status.json); the B' is named by its sha256 in the
            # trainers that read it (jlive_train b_sha256), so the folder's marker adds nothing here. e271_from keeps `finished`
            if not os.path.isfile(os.path.join(BP.resolve(e292_from(cfg)), "model.pt")):
                raise SystemExit(f"stage0.e292_from: no B' (a model.pt) at {e292_from(cfg)}")
        step_dir = os.path.join(run_dir, "stage0")
        os.makedirs(step_dir, exist_ok=True)
        # once, before the parts: a stop request during one of them is obeyed by the next
        control.clear_stale(step_dir)
        parts = [p for p in STAGE0 if runs_part(cfg, p)]
        for part in parts:
            if not complete(cfg["name"], f"stage0/{part}"):
                qgraph_train.main(stage0_args(cfg, part), step_dir=step_dir)
        last = os.path.join(run_dir, "stage0", parts[-1], "model.pt")
        shutil.copyfile(last, os.path.join(run_dir, "stage0", "model.pt.part"))
        os.replace(os.path.join(run_dir, "stage0", "model.pt.part"), os.path.join(run_dir, "stage0", "model.pt"))
        open(os.path.join(run_dir, "stage0", ".done"), "w").close()
        return 0
    if stage == "tokens":
        if not enabled(cfg, "tokens"):
            raise SystemExit("tokens.enabled is 0: stage 1 reads the stored token cache (set it to 1 for the run's own)")
        b = tokens_b(cfg)
        if enabled(cfg, "stage0") and not complete(cfg["name"], "stage0"):
            raise SystemExit(f"the run's stage 0 is not complete: no B' for its tokens ({b})")
        from lane_center.net.model import jtok as JT
        from lane_center.net.model import lane_net as LN
        from lane_center.net.prep import lane_tokcache as LC
        t = cfg["tokens"]
        for split in ("train", "val"):                                                 # TRAIN and VAL only: the holdout rows never
            a = argparse.Namespace(run=b, split=split, K=int(t["K"]), f2=bool(t["f2"]), limit=0, workers=int(t["workers"]), out=own_tokens(cfg), gt_splits=gt_splits(cfg), gt_table=gt_table(cfg))
            LC.build(a, lambda run, dev: LN.LaneNet(LN.load_b(run, dev), K=a.K), JT.pair_geometry)
        return 0
    if stage == "stage1":
        src = source(cfg)
        if complete(src, "stage1"):
            print(f"stage 1 of {src} is complete")
            return 0
        if src != cfg["name"]:
            raise SystemExit(f"from_run {src}: its stage 1 is not complete")
        from lane_center.training.train import jtoken_train
        return jtoken_train.main(stage_args(cfg, "stage1")) or 0
    if stage == "stage2":
        if enabled(cfg, "road") and cfg["road"].get("base"):
            raise SystemExit("road.base with stage 2: a run that trains its lanes trains the road head on its own network (set road.base null); a road "
                             "head on a stored network is the step road")
        if not complete(cfg["name"], "stage2"):
            from lane_center.training.train import jlive_train
            cfg2, phase_r = cfg, (cfg.get("phase_r") or {}).get("steps")
            if phase_r and cfg["stage2"].get("ctx") != "road":
                raise SystemExit(f"phase_r.steps {phase_r} needs stage2.ctx 'road' (the road tokens): it is {cfg['stage2'].get('ctx')!r}")
            if phase_r:                                                                             # D200: phase R first, the joint training starts from its road tokens
                if cfg["stage2"].get("ctx_init"):
                    raise SystemExit(f"stage2.ctx_init {cfg['stage2']['ctx_init']} and phase_r.steps both name the start of the context module: set one")
                from trainkit import control
                from lane_center.training.train import ctx_pretrain
                os.makedirs(os.path.join(run_dir, "stage2"), exist_ok=True)
                control.clear_stale(os.path.join(run_dir, "stage2"))                                # once, as stage 0 does: a stale request is moved aside, SIGTERM stops (a preemption resumes from the checkpoint)
                code = ctx_pretrain.main(phase_r_args(cfg, os.path.join(run_dir, "stage2"))) or 0
                if code:
                    return code
                cfg2 = dict(cfg, stage2=dict(cfg["stage2"], ctx_init=f"{cfg['name']}/phase_r"))
            code = jlive_train.main(stage_args(cfg2, "stage2")) or 0
            if code:
                return code
        shutil.copyfile(os.path.join(run_dir, "stage2", "model.pt"), os.path.join(run_dir, "model.pt.part"))
        os.replace(os.path.join(run_dir, "model.pt.part"), os.path.join(run_dir, "model.pt"))
        if enabled(cfg, "road"):                                      # the road head on the network just made; the step's CONTROL stops it
            from lane_center.training.train import road_train
            step_dir = os.path.join(run_dir, "stage2")
            return road_train.main(road_args(cfg, os.path.join(step_dir, "model.pt"), step_dir)) or 0
        return 0
    if stage == "road":
        if not enabled(cfg, "road") or not cfg["road"].get("base"):
            raise SystemExit("the step road needs road.enabled 1 and road.base, the lane network's model.pt (without a base the road head is trained "
                             "after stage 2, on the run's own network)")
        from lane_center.training.train import road_train
        return road_train.main(road_args(cfg, cfg["road"]["base"])) or 0
    raise SystemExit(f"stage {stage!r}: stage0, tokens, stage1, stage2 or road")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
