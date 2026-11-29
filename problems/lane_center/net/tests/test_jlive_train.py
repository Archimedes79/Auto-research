"""Tests of the S4 joint trainer (`train/jlive_train.py`, E372) on the CPU: a toy `QGraph` as B' (a run folder with its model.pt, as the selftest of test_lane_net.py builds it), a small `JTokenHead` past the key-weight switch as the champion, frames whose GT tables are
made of the toy's own tokens, K 64; no cache, no GPU.

    python -P -m lane_center.net.tests.test_jlive_train            # the selftest, the real-data check (the E365 cache; skipped with the reason when it is missing), then the hand mutants of jlive_train.py ONE AT A TIME (a shared box): each must make the selftest fail
    python -P -m lane_center.net.tests.test_jlive_train selftests  # the selftest and the real-data check only

The rules by hand (the kill rules on records, AdamW's step against torch's, the shares on a known case); one step by hand in each arm (the loss as defined); 2-step runs through `train` in each arm (what moves and what does not, the per-group clip between two spy hooks,
the logged numbers, the frames, model.pt read back, the export check); every kill; a step skipped by LabelOverflow = the run without it; the resume bit for bit and flagged, the roll-back flagged, every recipe key refused at a resume.
A mutant = one textual change of jlive_train.py; the mutated copy is loaded in place of the file (`one <path>`); KILLED = the child failed with an AssertionError or a `Kill` (its last line is printed).
"""
import copy
import json
import math
import os
import subprocess
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""                                                      # the CPU only: `train` takes the GPU when it sees one (before the first CUDA call)
from torch.optim.optimizer import register_optimizer_step_pre_hook  # noqa: E402

from lane_center.training import bflc_paths as BP  # noqa: E402
from lane_center.net.prep import lane_live_data as LLD  # noqa: E402
from lane_center.net.model import lane_net as LN  # noqa: E402
from lane_center.net.prep import lane_tokcache as LC  # noqa: E402
from lane_center.net.loss import loss_qgraph as LQG  # noqa: E402
from lane_center.net.tests import mutant as MU  # noqa: E402
from lane_center.net.tests import test_lane_net as TLN  # noqa: E402  (its toy GT table)

os.makedirs(BP.SCRATCH, exist_ok=True)                                                       # the temporary folders of the test live below the problem's scratch
TRAIN = os.path.join(BP.ROOT, "training", "train", "jlive_train.py")
ENV = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", CUDA_VISIBLE_DEVICES="")      # a shared box: 2 threads, one child at a time, no GPU
SOFT = ["mnms", 1.75, 0.1]
KT = 64                                                                                      # tokens per frame of the toy (the trainer's K = 512 is checked, then patched)

MUTANTS = [
    ("the head's live_inputs is not checked", "        if m.head.live_inputs != live:\n", "        if False:\n"),
    ("a zero gradient of the head's loss on the node head is accepted in s4", "            if not n_h > 0:\n", "            if False:\n"),
    ("one joint clip over both groups", "nh, nn_, np_ = (torch.nn.utils.clip_grad_norm_([p for p in ps if p.grad is not None], CLIP) for ps in (self.heads, self.nodes, self.pyrs))",
     "nh = nn_ = np_ = torch.nn.utils.clip_grad_norm_([p for p in self.heads + self.nodes + self.pyrs if p.grad is not None], CLIP)"),
    ("the node head is not clipped", "for ps in (self.heads, self.nodes, self.pyrs))", "for ps in (self.heads, [], self.pyrs))"),
    ("the pyramid is not clipped on its own (E393)", "for ps in (self.heads, self.nodes, self.pyrs))", "for ps in (self.heads, self.nodes + self.pyrs, []))"),
    ("fit's joint clip is on", "clip=0, ckpt_every=ckpt_every", "clip=CLIP, ckpt_every=ckpt_every"),
    ("the frozen check is skipped", "            if held:\n", "            if False:\n"),
    ("the learning check is skipped", "            if not (math.isfinite(u) and u > 0):\n", "            if False:\n"),
    ("a LabelOverflow step is not counted", "            m.rec[\"overflow\"].append(i)\n", "            pass\n"),
    ("a LabelOverflow step is trained", "            return torch.full((), float(\"nan\")), dict(", "            return 0.0 * sum(p.sum() for p in m.head.parameters()), dict("),
    ("the overflow kill is off", "    if done >= OVERFLOW_FROM and n > OVERFLOW_MAX * done:\n", "    if False:\n"),
    ("the overflow kill acts before step 100", "    if done >= OVERFLOW_FROM and n > OVERFLOW_MAX * done:\n", "    if n > OVERFLOW_MAX * done:\n"),
    ("the B-rise kill reads the whole curve", "_mean(b[-WIN:]) > B_RISE * _mean(b[:WIN])", "_mean(b) > B_RISE * _mean(b[:WIN])"),
    ("the B-rise kill acts in z", "    if b_rise and done > WIN and", "    if done > WIN and"),
    ("the B-rise kill acts where B''s loss is not in the loss (E393 n / e)", "    b_rise = tn and w > 0 ", "    b_rise = tn "),
    ("the head-rise kill reads the last 200 steps", "_mean(h[lo - 1:hi]) > H_RISE * _mean(h[:WIN])", "_mean(h[-WIN:]) > H_RISE * _mean(h[:WIN])"),
    ("the head-rise kill is off", "    if done >= hi and", "    if False and"),
    ("B's loss is not in the loss of s4", "        loss = loss_h + w * loss_b if b_rise else loss_h ", "        loss = loss_h "),
    ("B's loss is in the loss of z", "        loss = loss_h + w * loss_b if b_rise else loss_h ", "        loss = loss_h + w * loss_b "),
    ("B's loss (weight 0) stays in the backward of e (E393)", "        loss = loss_h + w * loss_b if b_rise else loss_h ", "        loss = loss_h + w * loss_b if tn else loss_h "),
    ("the pyramid check counts B''s loss as the head's (E393)", "gp = torch.autograd.grad(loss_h, pyrs,", "gp = torch.autograd.grad(loss_h + loss_b, pyrs,"),
    ("the active-cell count is the capped valid count (E393)", "        m.rec[\"nact\"].append(float(n_act))\n", "        m.rec[\"nact\"].append(win[-1][4] / win[-1][5])\n"),
    ("B' trains in z", "head, K, train_nodes=bool(args[\"train_nodes\"]),", "head, K, train_nodes=True,"),
    ("the head run's none weight is ignored", "if h.get(\"none_weight\") is None else h[\"none_weight\"],", "if h.get(\"none_weight\") is None else 1.0,"),
    ("the data order is B''s seed", "seed=args[\"head_seed\"], args=args,", "seed=a.seed, args=args,"),
    ("no share at the last step", "if tn and (i % SHARE_EVERY == 0 or i == steps):", "if tn and i % SHARE_EVERY == 0:"),
    ("the share takes the clipped gradient", "        if cur.get(\"gb\") is not None:\n            sh = shares(", "        nh, nn_ = (torch.nn.utils.clip_grad_norm_([p for p in ps if p.grad is not None], CLIP) for ps in (self.heads, self.nodes))\n        if cur.get(\"gb\") is not None:\n            sh = shares("),
    ("the share counts B''s gradient as the head's", "        hd = p.grad - b\n", "        hd = p.grad\n"),
    ("a non-finite loss is not a kill", "        if not (math.isfinite(float(loss_h)) and math.isfinite(float(loss_b))):\n", "        if False:\n"),
    ("the frames are not logged", "        if i <= FRAMES_LOGGED:\n", "        if False:\n"),
    ("a resume is not flagged", "        if st[\"last\"] is None and i > 1:\n", "        if False:\n"),
    ("a roll-back is not flagged", "        elif st[\"last\"] is not None and i <= st[\"last\"]:\n", "        elif False:\n"),
    ("the record is not checkpointed", "    def get_extra_state(self):\n        return {k: list(v) for k, v in self.rec.items()}", "    def get_extra_state(self):\n        return dict(b=[], h=[], overflow=[])"),
    ("model.pt holds the start B'", "b_state=joint.b.state_dict(), b_args=b_args", "b_state=start, b_args=b_args"),
    ("the export does not check the frozen tensors", "        assert not moved, f\"model.pt: B''s", "        assert True, f\"model.pt: B''s"),
    ("an export failure keeps .done", "            os.replace(run.path(\".done\"), run.path(\".done.FALSE\"))", "            pass"),
    ("AdamW's step without the bias correction of m", "return group[\"lr\"] / (1 - b1 ** t) * m", "return group[\"lr\"] * m"),
    ("K is 384", "K = 512 ", "K = 384 "),
    ("the recipe lacks b_weight", "\"live_inputs\", \"b_weight\", \"none_weight\"", "\"live_inputs\", \"none_weight\""),
    ("g_b is the head's gradient (the share inverted)", "gb = torch.autograd.grad(w * loss_b, nodes,", "gb = torch.autograd.grad(loss_h, nodes,"),
    ("an export failure leaves the state done", "        run.status(state=\"failed\", error=repr(e))\n", "        pass\n"),
    ("a kill writes no KILLED file", "        with open(run.path(\"KILLED\"), \"w\", encoding=\"utf-8\") as fh:\n            fh.write(str(e) + \"\\n\")\n", "        pass\n"),
    ("a killed folder is resumed", "    assert not os.path.exists(killed), f\"{folder} was stopped", "    assert True, f\"{folder} was stopped"),
    ("the moving labels of one batch", "collections.deque(maxlen=LOG_EVERY), dict(last=None, checked=False)", "collections.deque(maxlen=1), dict(last=None, checked=False)"),
    ("nn_min counts a token with itself", " & ~torch.eye(v.shape[1], dtype=torch.bool, device=v.device)", ""),
    ("pos_grad_max is never set", "                tk[\"pos\"].register_hook(", "                (lambda f_: None)("),
    ("a head-run option stored as None is kept", "LN.ARCH_DEFAULTS[\"none_weight\"] if h.get(\"none_weight\") is None else h[\"none_weight\"]", "h.get(\"none_weight\", LN.ARCH_DEFAULTS[\"none_weight\"])"),
    ("a head run of a removed option is trained without it", "    LN.check_removed(h, f\"the head run {a.head_run}\")\n", ""),
    ("a stored run of a removed option is resumed", "        LN.check_removed(c.get(\"args\") or {}, folder)\n", ""),
    ("the removed arm b (--train-nodes 1 --live-inputs 0) is accepted", "    assert a.live_inputs or not a.train_nodes,", "    assert True,"),
    ("a config of before E393 does not resume", "RECIPE_DEFAULTS.get(k, LN.ARCH_DEFAULTS.get(k))", "LN.ARCH_DEFAULTS.get(k)"),
    ("the recipe lacks the E393 keys", ",\n          \"b_state_from\", \"b_state_sha256\", \"train_pyr\", \"pyr_lr_mult\", \"output_layers\")", ",\n          \"output_layers\")"),
    ("the recipe lacks the output layers (E425)", "\"pyr_lr_mult\", \"output_layers\")", "\"pyr_lr_mult\")"),
    ("the output layers are not passed to the head (E425)", "**(LN.JK.OUTPUT_LAYERS[a.output_layers] if a.output_layers else {}), ", ""),
    ("the start state is not loaded (E393)", "        joint.b.load_state_dict(LN.load_checkpoint(p)[\"b_state\"])\n", "        pass\n"),
    ("the start run's base B' file is not checked (E393)", "        assert s[\"args\"].get(\"b_sha256\") == b_sha,", "        assert True,"),
    ("the start file is not re-checked at the build (E393)", "        assert BP.file_sha256(p) == args[\"b_state_sha256\"],", "        assert True,"),
    ("the pyramid trains in every arm with a node head (E393)", "train_pyr=bool(args.get(\"train_pyr\")),", "train_pyr=bool(args[\"train_nodes\"]),"),
    ("the training thinning is not applied", "            tk = QTH.random_thin(tk, b[\"token\"], thin, args[\"head_seed\"], i)\n", "            pass\n"),
    ("the thinned labels are not bridged", "                tables = LLD.assigned_tables(LLD.host_tokens(tk), b[\"table\"], m.K)", "                tables = b[\"table\"]"),
    ("the training thinning draws the same in every step", "thin, args[\"head_seed\"], i)", "thin, args[\"head_seed\"], 0)"),
    ("the reachability loss is not added", "            loss = loss + reach * loss_r\n", "            pass\n"),
    ("the assignment loss does not reach the loss (D172)", "            loss = loss + loss_a\n", "            pass\n"),
    ("the map encoder does not start as B''s (D172)", "        joint.head.amap_enc.load_state_dict(joint.b.menc.state_dict())\n", "        pass\n"),
    ("the curve loss does not reach the loss (D177)", "            loss = loss + curve_w * loss_c\n", "            pass\n"),
    ("the links' assignment is not used (D177)", "            if alevel == \"link\":", "            if False:"),
    ("the curve loss reads the detached positions (D177)", "LCV.curve_loss(out, tk[\"pos\"], tk[\"dirv\"], b[\"lines\"])", "LCV.curve_loss(out, tk[\"pos\"].detach(), tk[\"dirv\"], b[\"lines\"])"),
    ("the lateral node position loss does not reach the loss (D172)", "LQG.node_loss(no, b[\"targets\"], pos=node_pos) if node_pos else", "LQG.node_loss(no, b[\"targets\"]) if node_pos else"),
    ("the fork loss does not reach the loss (E437)","base = JKT.make_loss(run, none_weight=args[\"none_weight\"], fork=fork)", "base = JKT.make_loss(run, none_weight=args[\"none_weight\"])"),
    ("the close-token step does not reach the trained network", "nms=args.get(\"token_nms\"), out_snap", "nms=None, out_snap"),
    ("the output snap is not kept in the model", "output_snap=QS.PRESETS[a.output_snap] if a.output_snap else None", "output_snap=None"),
    ("the recipe lacks the thinning", "(\"thin_max\", \"token_nms\",", "(\"token_nms\","),
    ("the delivered step is lost in the model", "kept = dict(args, token_nms=args[\"deliver_nms\"]) if args.get(\"deliver_nms\") else args", "kept = args"),
    ("the delivered step trains", "nms=args.get(\"token_nms\"), out_snap", "nms=args.get(\"token_nms\") or args.get(\"deliver_nms\"), out_snap"),
    ("both close-token options are accepted", "    assert not (a.token_nms and a.deliver_nms),", "    assert True,"),
    ("the pyramid's lr multiplier is not passed (E393)", "dict(params=joint.pyr_params(), lr_mult=a.pyr_lr_mult)", "dict(params=joint.pyr_params())"),
    ("the pyramid-gradient check is skipped (E393)", "                if not (math.isfinite(n_p) and n_p > 0):\n", "                if False:\n"),
    ("the export lets the pyramid move in every arm (E393)", " and not (args.get(\"train_pyr\") and k.startswith(\"pyr.\"))]", " and not k.startswith(\"pyr.\")]"),
    ("the coverage kill is off (E393)", "    if len(cov) > WIN and", "    if False and"),
    ("the coverage kill reads the whole curve (E393)", "_mean(cov[-WIN:]) < COV_DROP", "_mean(cov) < COV_DROP"),
    ("the token-count kill is off (E393)", "    if len(na) > WIN and", "    if False and"),
    ("the coverage of a step is not recorded (E393)", "        m.rec[\"cov\"].append(win[-1][2] / win[-1][3] if win[-1][3] > 0 else float(\"nan\"))\n", "        pass\n"),
    ("a skipped step leaves no NaN in cov / nact (E393)", "            for k in (\"b\", \"h\", \"cov\", \"nact\"):\n", "            for k in (\"b\", \"h\"):\n"),
    ("--train-pyr is accepted without a trained node head (E393)", "    assert not a.train_pyr or a.train_nodes,", "    assert True,"),
]


def _reach_by_hand():
    """`reach.reach_loss` on a hand-made frame: a straight lane of tokens 0 - 5 (their own nodes) with a stop line at node 2 and its exit at node 3, a second
    exit at node 6 (tokens 6 - 8 beside the lane) that the truth does not connect: source 0, targets 5 and 8"""
    import numpy as np
    import torch
    from lane_center.net.loss import reach as LR
    K = 9
    pos = np.array([[2.0 * i, 0.0] for i in range(6)] + [[6.0, 4.0], [8.0, 4.0], [10.0, 4.0]])
    flags = np.zeros((K, 8), bool)
    flags[2, LR.STOP] = flags[3, LR.EXIT] = flags[6, LR.EXIT] = True
    table = TLN.toy_table(pos, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (6, 7), (7, 8)], [False] * 7, flags)
    tn = dict(pos=pos, dirv=np.tile([1.0, 0.0], (K, 1)), valid=np.ones(K, bool))
    batch = dict(tokens_np=[tn])
    a, fl = LLD.assigned_graph(tn, table, K)
    assert np.array_equal(fl, flags) and sorted(zip(*np.nonzero(a))) == [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (6, 7), (7, 8)]
    src, tgt, con, off = LR.truth(a, fl, ~np.eye(K, dtype=bool), 12)
    assert src.tolist() == [0] and tgt.tolist() == [5, 8] and con.tolist() == [[True, False]] and off.tolist() == [[False, True]], (src, tgt, con, off)
    assert np.flatnonzero(LR.steps(a.T, 2, 5)).tolist() == [0], "a chain that ends earlier gives its end"
    cut = ~np.eye(K, dtype=bool)
    cut[3, 4] = False
    _, _, con_, off_ = LR.truth(a, fl, cut, 12)
    assert not con_.any() and off_.tolist() == [[False, True]], "a pair connected only over a cut link is neither"
    half = dict(tn, pos=np.delete(pos, 4, 0), dirv=tn["dirv"][:8], valid=tn["valid"][:8])
    a2, _ = LLD.assigned_graph(half, table, 8)
    assert bool(a2[3, 4]), "a node without a token is bridged"
    cand = torch.zeros(1, 2, K, K, dtype=torch.bool)
    cand[:, 0] = ~torch.eye(K, dtype=torch.bool)

    def out_of(links, c=cand):
        z = torch.full((1, 2, K, K + 1), -14.0)
        z[..., K] = 0.0                                                      # none, unless a link says otherwise
        for k, i, j, v in links:
            z[0, k, i, j] = v
        z = z.requires_grad_(True)
        lp = torch.cat([z[..., :K].masked_fill(~c, -1e4), z[..., K:]], -1).log_softmax(-1)
        return dict(logp=lp, cand=c), z

    way = [(0, 0, 1, 9.0), (0, 1, 2, 9.0), (0, 3, 4, 9.0), (0, 4, 5, 9.0), (0, 6, 7, 9.0), (0, 7, 8, 9.0)]
    good, bad = out_of(way + [(0, 2, 3, 9.0)]), out_of(way + [(0, 2, 3, 5.0), (0, 2, 6, 9.0)])
    (lg, ig), (lb, ib) = (LR.reach_loss(o, batch, [table]) for o, _ in (good, bad))
    assert ig["pairs"] == 1 and ig["reach_hit"] > 0.95 and ig["reach_false"] < 0.02 and float(lg) < 0.1, ig
    assert ib["reach_hit"] < 0.05 and ib["reach_false"] > 0.9 and float(lb) > 5.0, ib
    lb.backward()
    g = bad[1].grad[0, 0]
    assert float(g[2, 6]) > 0 and float(g[2, 3]) < 0 and float(g[3, 4]) < 0, "the loss lowers the wrong turn and raises the way through the junction"
    two = cand.clone()
    two[0, 0, 2, 6], two[0, 1, 2, 6] = False, True                           # the wrong turn as a link of the other class: a fork that splits nothing
    both = out_of(way + [(0, 2, 3, 9.0), (1, 2, 6, 9.0)], two)
    i2 = LR.reach_loss(both[0], batch, [table])[1]
    assert i2["reach_hit"] > 0.95 and i2["reach_false"] > 0.95, ("a fork keeps both branches", i2)
    l0, i0 = LR.reach_loss(good[0], batch, [TLN.toy_table(pos, [(0, 1)], [False])])
    assert float(l0) == 0.0 and i0["pairs"] == 0.0, "a frame without a junction adds nothing"


def _bridge_by_hand():
    """`lane_live_data.assigned_tables`: a chain of four nodes 2 m apart; token 0 between the first two (assigned the first), token 1 at the third. The
    plain labels give token 0 no successor (the second node is within its reach, but it has no token of its own); contracted, token 0 leads to token 1"""
    import numpy as np
    import torch
    K = 3
    pos = torch.tensor([[[0.9, 0.0], [4.0, 0.0], [20.0, 0.0]]])
    tk = dict(pos=pos, dirv=torch.tensor([[[1.0, 0.0]] * 3]), valid=torch.tensor([[True, True, False]]), e_p=torch.tensor([[0.9, 0.8, 0.0]]), cell=torch.zeros(1, 3, dtype=torch.int16),
              flags_p=torch.zeros(1, 3, 8), s_p=torch.zeros(1, 3))
    table = TLN.toy_table([[0.0, 0.0], [2.0, 0.0], [4.0, 0.0], [6.0, 0.0]], [(0, 1), (1, 2), (2, 3)], [False, False, False])
    plain = LLD.label_batch(tk, [table], ["a"], [0], K)[0]
    assert not bool(plain["y"][0, 0].any()), "the case no longer shows the false end"
    sub = LLD.assigned_tables(LLD.host_tokens(tk), [table], K)
    assert sub[0]["pos"][:, 0].tolist() == [0.0, 4.0] and len(sub[0]["src"]) == 1, sub
    got = LLD.label_batch(tk, sub, ["a"], [0], K)[0]
    assert np.flatnonzero(got["y"][0, 0].numpy()).tolist() == [1] and not bool(got["y"][0, 1].any()), got["y"]


def load_b(run, tmp):
    """B' of the model.pt of a stage-2 run as the network's loader builds it (`lane_net.LaneNet.from_checkpoint`)"""
    return LN.LaneNet.from_checkpoint(os.path.join(tmp, run, "model.pt"))[0].b


def kills(fn, text):
    """fn must stop with `Kill` (a RuntimeError) whose message holds `text`"""
    try:
        fn()
    except RuntimeError as e:
        assert type(e).__name__ == "Kill" and text in str(e), (text, repr(e))
        return
    raise AssertionError(f"not killed although it must be ({text})")


def refuses(fn, text):
    try:
        fn()
    except AssertionError as e:
        assert text in str(e), (text, str(e))
        return
    raise AssertionError(f"accepted although it must be refused ({text})")


class NoRun:
    """the stand-in of `trainer.Run` for the direct calls: the log lines and the status"""

    def __init__(self):
        self.lines, self._status = [], {}

    def log(self, *a):
        self.lines.append(" ".join(str(x) for x in a))

    def status(self, **kw):
        self._status.update(kw)


# ------------------------------------------------------------------------------------------------------------------------------ the toy world
def world(tmp):
    """a toy B' run (tmp/b), a head run tmp/h (seed 0, none weight 0.25, head seed 2, past the switch), batches A (2 frames, GT tables without links) and B (2 frames, a linked GT pair on the toy's own tokens) -> dict"""
    import numpy as np
    import torch
    from lane_center.net.model import jtok as JT
    from lane_center.net.model import jtoken as JK
    from lane_center.net.loss import loss_jtoken as LJK  # noqa: E402
    from lane_center.net.model import qgraph as QG
    torch.manual_seed(0)
    m = QG.QGraph(width=16, soft_nms=SOFT)
    with torch.no_grad():
        m.nodes.head1.bias[0] = 3.0                                                         # many valid tokens (as the selftest of test_lane_net.py)
    os.makedirs(os.path.join(tmp, "b"))
    torch.save(dict(state=m.state_dict(), args=dict(width=16, soft_nms=SOFT)), os.path.join(tmp, "b", "model.pt"))
    head = JK.JTokenHead()
    head.set_step(12000)
    os.makedirs(os.path.join(tmp, "h"))
    torch.save(dict(state=head.state_dict(), args=dict(seed=0, ident="e292_a", none_weight=0.25, head_seed=2, teacher="none"), steps=12000), os.path.join(tmp, "h", "model.pt"))
    g = torch.Generator().manual_seed(1)
    xs = [torch.randn(39, 200, 200, generator=g).half() for _ in range(4)]
    with torch.no_grad():
        tk = LN.LaneNet(m, K=KT).eval().tokens(torch.stack(xs))[1]
    allowed = JT.pair_geometry(tk["pos"], tk["dirv"], tk["valid"])[1]
    items = []
    for f in range(4):
        if f < 2:
            t = TLN.toy_table(np.zeros((0, 2)), [], [])
        else:
            i, j = [int(v) for v in allowed[f].nonzero()[0]]
            t = TLN.toy_table(tk["pos"][f][[i, j]].double().numpy(), [(0, 1)], [False])
            t["dirv"] = tk["dirv"][f][[i, j]].double().numpy()
        items.append(dict(x=xs[f], token=f"f{f}", row=f, table=t))
    st = {k: v.clone() for k, v in m.state_dict().items()}                                  # E393: a start run "bst" (a jlive model.pt) whose b_state differs from the B' file in the node head AND the pyramid
    with torch.no_grad():
        for k in st:
            if (k.startswith("nodes.") or k.startswith("pyr.")) and st[k].is_floating_point() and st[k].dim() > 1:
                st[k] += 0.01 * torch.randn(st[k].shape, generator=g)
    os.makedirs(os.path.join(tmp, "bst"))
    torch.save(dict(state=head.state_dict(), args=dict(seed=0, b_sha256=BP.file_sha256(os.path.join(tmp, "b", "model.pt"))), b_state=st, b_args=dict(width=16, soft_nms=SOFT)), os.path.join(tmp, "bst", "model.pt"))
    return dict(b_dir=os.path.join(tmp, "b"), A=LLD.collate(items[:2]), B=LLD.collate(items[2:]), st=st, items=items)


def cli(w, name, train_nodes, live=1, steps=2, extra=()):
    return ["--name", name, "--seed", "0", "--head-run", "h", "--b-run", w["b_dir"], "--train-nodes", str(train_nodes), "--live-inputs", str(live), "--steps", str(steps), "--bs", "2", "--workers", "0"] + list(extra)


class Built:
    """inside the block `T.batches` hands out `batches` and `T.build` records the Joint it builds"""

    def __init__(self, T, batches):
        self.T, self.batches, self.joints = T, batches, []

    def __enter__(self):
        self.old = self.T.batches, self.T.build
        self.T.batches = lambda *a, **k: self.batches

        def build(args, runs):
            j, ba = self.old[1](args, runs)
            self.joints.append(j)
            return j, ba
        self.T.build = build
        return self

    def __exit__(self, *a):
        self.T.batches, self.T.build = self.old


def direct(T, w, tmp, train_nodes, live=1, steps=1, head="h"):
    """the Joint, the loss of one step and the hook of an arm, built as `train` builds them (no fit); --steps 1: step 1 is the last, a logged and (s4) a share step"""
    args = T.resolve(T.parse_args(cli(w, "d", train_nodes, live, steps=steps, extra=["--head-run", head])), tmp)
    joint = T.build(args, tmp)[0]
    run = NoRun()
    hook = T.StepHook(run, joint)
    joint.train()
    return joint, T.make_loss(run, joint, args, hook), hook, run, args


# ------------------------------------------------------------------------------------------------------------------------------ the rules by hand
def rules(T):
    import numpy as np
    import torch
    nan = float("nan")
    rec = lambda b, h=None, ov=(): dict(b=list(b), h=list(h if h is not None else [1.0] * len(b)), overflow=list(ov))  # noqa: E731
    says = lambda v, text: v is not None and text in v  # noqa: E731
    assert T.verdict(rec([1.0] * 99, ov=range(5)), True) is None, "overflow: judged from step 100 on"
    assert T.verdict(rec([1.0] * 100, ov=[3]), True) is None and says(T.verdict(rec([1.0] * 100, ov=[3, 4]), True), "LabelOverflow"), "overflow: 2 of 100 > 1 %"
    assert T.verdict(rec([1.0] * 200, ov=[1, 2]), False) is None and says(T.verdict(rec([1.0] * 200, ov=[1, 2, 3]), False), "LabelOverflow")
    assert T.verdict(rec([1.0] * 200 + [1.19] * 200), True) is None and says(T.verdict(rec([1.0] * 200 + [1.21] * 200), True), "B''s node loss rose"), "B rise: above 1.2 x the start mean"
    assert says(T.verdict(rec([1.0] * 200 + [2.0] * 50), True), "B''s node loss rose"), "B rise: any window of the most recent 200 steps after step 200 (here steps 51 - 250)"
    assert T.verdict(rec([1.0] * 200 + [2.0] * 50), False) is None, "B rise: not in z (B' frozen)"
    assert says(T.verdict(rec([1.0] * 199 + [nan] + [1.25] * 199 + [nan]), True), "B''s node loss rose"), "B rise: a skipped step (NaN) is left out of the means"
    late = lambda tail: [1.0] * 1499 + tail  # noqa: E731
    assert T.verdict(rec([1.0] * 2000, late([1.09] * 501)), True) is None and says(T.verdict(rec([1.0] * 2000, late([1.11] * 501)), True), "the head's loss"), "head rise: steps 1500 - 2000 above 1.10 x steps 1 - 200"
    assert T.verdict(rec([1.0] * 2000, late([1.0] * 301 + [1.25] * 200)), True) is None, "head rise: the window is steps 1500 - 2000, not the last 200"
    assert T.verdict(rec([1.0] * 1999, late([1.5] * 500)), True) is None, "head rise: judged once step 2000 is done"
    # E393: the coverage and token-count kills (every arm, any 200 steps after step 200 against steps 1 - 200; NaN left out); the B-rise kill only where B's loss is in the loss
    cv = lambda cov, na=None: dict(rec([1.0] * len(cov)), cov=list(cov), nact=list(na if na is not None else [445.0] * len(cov)))  # noqa: E731
    for br in (True, False):
        assert T.verdict(cv([0.98] * 200 + [0.932] * 200), br) is None and says(T.verdict(cv([0.98] * 200 + [0.93] * 200), br), "coverage fell"), "coverage: below 0.95 x the start mean"
        assert says(T.verdict(cv([0.98] * 200 + [0.98] * 150 + [0.5] * 50), br), "coverage fell") and T.verdict(cv([0.98] * 199 + [0.5]), br) is None, "coverage: the last 200 steps, after step 200"
        assert says(T.verdict(cv([0.98] * 199 + [nan] + [0.9] * 199 + [nan]), br), "coverage fell"), "coverage: a NaN step is left out"
        assert T.verdict(cv([0.9] * 400, [445.0] * 200 + [556.0] * 200), br) is None and says(T.verdict(cv([0.9] * 400, [445.0] * 200 + [556.5] * 200), br), "token set blew up"), "active cells: above 1.25 x the start mean (S4's start ~445, uncapped: above K 512)"
        assert T.verdict(cv([0.9] * 400, [445.0] * 200 + [200.0] * 200), br) is None, "active cells: a fall is no kill"
    assert T.verdict(dict(rec([1.0] * 200 + [2.0] * 50)), False) is None and T.verdict(rec([1.0] * 250), True) is None, "a record of before cov / nact (no keys): judged without them"
    assert T.COV_DROP == 0.95 and T.NACT_RISE == 1.25
    # AdamW's step, by hand, against torch's (weight decay 0): the first step (no state) and the second
    p = torch.tensor([0.3, -1.2, 2.0], requires_grad=True)
    opt = torch.optim.AdamW([p], lr=0.01, betas=(0.9, 0.98), eps=1e-6, weight_decay=0.0)
    for g in (torch.tensor([1.0, -2.0, 0.5]), torch.tensor([0.2, 0.3, -4.0])):
        p.grad = g
        u = T.adam_update(g, opt.state.get(p, {}), opt.param_groups[0])
        before = p.detach().clone()
        opt.step()
        assert torch.allclose(before - p.detach(), u, atol=1e-7, rtol=1e-5), (before - p.detach(), u)
    # the shares on a known case: after one step with gradient (1, 2) v_hat = (1, 4); full gradient (3, 4), B's part (1, 0): head part (2, 4) -> preconditioned (2, 2), B (1, 0): ushare = 2.828 / 3.828; gshare = 4.472 / 5.472
    q = torch.zeros(2, requires_grad=True)
    oq = torch.optim.AdamW([q], lr=0.1, betas=(0.9, 0.98), eps=1e-6, weight_decay=0.0)
    q.grad = torch.tensor([1.0, 2.0])
    nostate = T.shares([q], [torch.tensor([1.0, 0.0])], oq)
    assert math.isnan(nostate["ushare"]) and abs(nostate["gshare"] - 2 / 3) < 1e-6, nostate                                    # head part (0, 2), B's (1, 0), no state: no ushare
    oq.step()
    q.grad = torch.tensor([3.0, 4.0])
    s = T.shares([q], [torch.tensor([1.0, 0.0])], oq)
    assert abs(s["ushare"] - math.sqrt(8) / (math.sqrt(8) + 1)) < 1e-5 and abs(s["gshare"] - math.sqrt(20) / (math.sqrt(20) + 1)) < 1e-6, s
    assert T.K == 512 and T.CLIP == 3.0 and T.WIN == 200 and T.B_RISE == 1.2 and T.H_LATE == (1500, 2000) and T.H_RISE == 1.10 and T.SHARE_EVERY == 200 and T.LOG_EVERY == 100 and np.isclose(T.OVERFLOW_MAX, 0.01)


# ------------------------------------------------------------------------------------------------------------------------------ one step by hand, the kills, the flags
def steps_by_hand(T, w, tmp):
    import numpy as np
    import torch
    from lane_center.net.loss import loss_jtoken as LJK  # noqa: E402
    B = w["B"]
    for tn, live in ((1, 1), (0, 1), (0, 0)):
        joint, lf, hook, run, args = direct(T, w, tmp, tn, live)
        ref = copy.deepcopy(joint)
        loss, info = lf(joint, B)
        no, tk = ref.tokens(B["x"])
        lbatch = ref.labelled(tk, B["table"], B["token"], B["row"], gate=False)
        lh, _ = LJK.jtoken_loss(ref.head(LLD.head_inputs(tk)), lbatch, none_weight=0.25)
        lb, _ = LQG.node_loss(no, B["targets"])
        want = lh + lb if tn else lh
        assert abs(float(loss) - float(want)) < 1e-6 and abs(info["head"] - float(lh)) < 1e-6 and abs(info["b_loss"] - float(lb)) < 1e-6, f"arm {T.arm(tn)}: the loss of a step is not the head's loss {'+ B''s' if tn else 'alone'} ({float(loss)} {float(want)})"
        assert loss.requires_grad and (not tn or any("> 0: s4" in x for x in run.lines)), (T.arm(tn), run.lines)
        assert hook.cur["i"] == 1 and hook.cur["info"] is info and hook.cur["logged"] and any("step 1 frames ['f2', 'f3']" in x for x in run.lines)
        if tn and live:                                                                     # the share step: the gradient handed to the hook is B''s (b_weight 1) on the node head, not the head's
            want_gb = torch.autograd.grad(lb, ref.trainable(), retain_graph=True, allow_unused=True)
            assert hook.cur["gb"] is not None and len(hook.cur["gb"]) == len(want_gb), "s4: no g_b at the last step (a share step)"
            assert all((x is None and y is None) or torch.allclose(x, y, rtol=1e-5, atol=1e-7) for x, y in zip(hook.cur["gb"], want_gb)), "the hook's g_b is not the gradient of B''s loss"
        else:
            assert hook.cur["gb"] is None
        # the hazards of the step: nn_min by hand (exact pairwise distances); pos_grad_max NaN until the backward, then the head's largest |gradient| on the positions (s4; NaN in z)
        want_nn = min(float(torch.cdist(p_, p_, compute_mode="donot_use_mm_for_euclid_dist").add(torch.eye(len(p_), dtype=torch.float64) * 1e9).min()) for p_ in (tk["pos"][f][tk["valid"][f].bool()].detach().double() for f in range(2)))
        assert abs(info["nn_min"] - want_nn) < 1e-9 and want_nn > 0 and math.isnan(info["pos_grad_max"]), (info["nn_min"], want_nn)
        want_pg = float(torch.autograd.grad(lh, tk["pos"], retain_graph=True)[0].abs().max()) if tn and live else float("nan")
        loss.backward()
        assert abs(info["pos_grad_max"] - want_pg) < 1e-5 * max(1.0, want_pg) if tn and live else math.isnan(info["pos_grad_max"]), (T.arm(tn), info["pos_grad_max"], want_pg)
        # the moving labels over the last 100 steps of the process: B, then A (no GT; A alone would give pair_cov = gt_cov = 0)
        lab = lbatch["lab"]
        lab_a = ref.labelled(ref.tokens(w["A"]["x"])[1], w["A"]["table"], w["A"]["token"], w["A"]["row"], gate=False)["lab"]
        info2 = lf(joint, w["A"])[1]
        assert info2["gt_cov"] == sum(float(x["n_gt_assigned"]) for x in lab + lab_a) / max(sum(float(x["n_gt"]) for x in lab + lab_a), 1.0) > 0 and info2["pair_cov"] == info["pos_pairs"] / max(info["gt_links"], 1.0) > 0, (info2, info)
        assert info2["n_valid"] == float(np.mean([x["n_valid"] for x in lab + lab_a])) and info["overflow"] == 0.0
        assert len(joint.rec["b"]) == 2 and abs(joint.rec["h"][0] - float(lh)) < 1e-6
        cov_b = sum(float(x["n_gt_assigned"]) for x in lab) / sum(float(x["n_gt"]) for x in lab)
        act = [float((ref.tokens(bb["x"])[0]["e"].detach().float().flatten(1).sigmoid() > LC.P_ACTIVE).sum(1).float().mean()) for bb in (B, w["A"])]
        assert len(joint.rec["cov"]) == len(joint.rec["nact"]) == 2, joint.rec
        assert joint.rec["cov"][0] == cov_b > 0 and math.isnan(joint.rec["cov"][1]) and joint.rec["nact"] == act, (joint.rec["cov"], joint.rec["nact"], act)   # A has no GT: NaN
        assert act[0] > T.K and act[0] > float(np.mean([x["n_valid"] for x in lab])), "the toy must have more active cells than K (the count is uncapped, the valid tokens are not)"
    # a head-run option stored as None means the default (as `jtoken_train.arch` reads it)
    ck = torch.load(os.path.join(tmp, "h", "model.pt"), weights_only=False)
    os.makedirs(os.path.join(tmp, "hn"))
    torch.save(dict(ck, args=dict(ck["args"], none_weight=None)), os.path.join(tmp, "hn", "model.pt"))
    an = T.resolve(T.parse_args(["--name", "x", "--seed", "0", "--head-run", "hn", "--b-run", w["b_dir"], "--train-nodes", "1"]), tmp)
    assert an["none_weight"] == 1.0 and not {"pos_loss", "rounds", "wire_weight", "msg", "K", "cache"} & set(an), an          # (a new run names no removed option)
    # a head run of a removed option (D117: E377's near weight, the c-rule teacher; the tag v1: E392's rounds, E395's position head, E383's K, E376's pos_loss) is refused by name and tag, not trained without it (`check_removed`)
    d117 = "archive/jtoken-before-simplify-2026-11-17"
    for n_, extra, tag in (("hr1", dict(none_weight_near=0.73), d117), ("hr2", dict(teacher="rule"), d117), ("hr3", dict(rounds=1), "v1"), ("hr4", dict(pos_head=True), "v1"), ("hr5", dict(K=384), "v1"), ("hr6", dict(pos_loss="max"), "v1")):
        os.makedirs(os.path.join(tmp, n_))
        torch.save(dict(ck, args=dict(ck["args"], **extra)), os.path.join(tmp, n_, "model.pt"))
        refuses(lambda: T.resolve(T.parse_args(["--name", "x", "--seed", "0", "--head-run", n_, "--b-run", w["b_dir"], "--train-nodes", "1"]), tmp), f"{extra}: options that no longer exist (the tag {tag} keeps them)")
    os.makedirs(os.path.join(tmp, "hoff"))                                                  # the off values of the removed options (a head run of before 2026-11-28 stores them): the same run
    torch.save(dict(ck, args=dict(ck["args"], pos_loss="sum", rounds=0, wire_weight=0.0, msg="real", pos_head=False, K=None, cache=None)), os.path.join(tmp, "hoff", "model.pt"))
    assert T.resolve(T.parse_args(["--name", "x", "--seed", "0", "--head-run", "hoff", "--b-run", w["b_dir"], "--train-nodes", "1"]), tmp)["none_weight"] == 0.25
    # the live check every step: s4 with a head that cuts its inputs, z (--live-inputs 0) with a live head
    joint, lf, *_ = direct(T, w, tmp, 1, 1)
    joint.head.live_inputs = False
    kills(lambda: lf(joint, B), "live_inputs")
    joint, lf, *_ = direct(T, w, tmp, 0, 0)
    joint.head.live_inputs = True
    kills(lambda: lf(joint, B), "live_inputs")
    # the start check: s4 whose head's loss does not reach B (the tokens cut before the head)
    old = LLD.head_inputs
    LLD.head_inputs = lambda tk: {k: v.detach() for k, v in old(tk).items()}
    try:
        joint, lf, *_ = direct(T, w, tmp, 1, 1)
        kills(lambda: lf(joint, B), "refused at the start")
    finally:
        LLD.head_inputs = old
    # the hook: a frozen tensor of B' with a gradient at the first update (z: the node head), a zero head update on a logged step
    joint, lf, hook, run, _ = direct(T, w, tmp, 0, 1)
    opt = torch.optim.AdamW(list(joint.head.parameters()), lr=1e-4)
    for p in joint.head.parameters():
        p.grad = torch.ones_like(p)
    nd = next(joint.b.nodes.parameters())
    nd.grad = torch.ones_like(nd)
    kills(lambda: hook(opt, (), {}), "hold a gradient")
    nd.grad = None
    hook(opt, (), {})                                                                       # nothing held: passes, the check is done once
    for p in joint.head.parameters():
        p.grad = torch.zeros_like(p)
    hook.cur = dict(i=100, info={}, gb=None, logged=True)
    kills(lambda: hook(opt, (), {}), "not learning")
    # LabelOverflow: the step returns a NaN loss (fit's skip: no optimiser step) and is counted; the kill above 1 % from step 100 on
    pmax, LC.PMAX = LC.PMAX, 0
    try:
        joint, lf, _, run, _ = direct(T, w, tmp, 1, 1)
        loss, info = lf(joint, B)
        assert math.isnan(float(loss)) and joint.rec["overflow"] == [1] and math.isnan(joint.rec["b"][0]) and info["overflow"] == 1.0 and any("LabelOverflow" in x for x in run.lines)
        assert [len(joint.rec[k]) for k in ("b", "h", "cov", "nact")] == [1] * 4 and all(math.isnan(joint.rec[k][0]) for k in ("cov", "nact")), joint.rec   # E393: NaN in cov / nact too
        joint.rec = dict(b=[1.0] * 200, h=[1.0] * 200, overflow=[7], cov=[], nact=[])
        assert math.isnan(float(lf(joint, B)[0])) and joint.rec["overflow"] == [7, 201], "2 of 201 steps: no kill"
        joint.rec = dict(b=[1.0] * 100, h=[1.0] * 100, overflow=[7], cov=[], nact=[])
        kills(lambda: lf(joint, B), "LabelOverflow")
    finally:
        LC.PMAX = pmax
    # a loss that is not finite stops the run (fit alone would skip the step): B''s loss NaN, in z too
    ob = LQG.node_loss
    LQG.node_loss = lambda no, tg: (torch.tensor(float("nan")), {})
    try:
        for tn in (1, 0):
            joint, lf, *_ = direct(T, w, tmp, tn, 1)
            kills(lambda: lf(joint, B), "not finite")
    finally:
        LQG.node_loss = ob
    # the B-rise kill through the step (s4: B's loss of the toy is far above 1.2 x a start mean of 1), not in z
    joint, lf, *_ = direct(T, w, tmp, 1, 1)
    joint.rec = dict(b=[1.0] * 399, h=[1.0] * 399, overflow=[], cov=[], nact=[])
    kills(lambda: lf(joint, B), "B''s node loss rose")
    joint, lf, *_ = direct(T, w, tmp, 0, 1)
    joint.rec = dict(b=[1.0] * 399, h=[1.0] * 399, overflow=[], cov=[], nact=[])
    lf(joint, B)
    # the flags: the first step of a process after step 5 is a resume, a step number that does not grow a roll-back (both in status)
    joint, lf, _, run, _ = direct(T, w, tmp, 0, 1)
    joint.rec = dict(b=[1.0] * 5, h=[1.0] * 5, overflow=[], cov=[], nact=[])
    lf(joint, B)
    joint.rec = dict(b=[1.0] * 5, h=[1.0] * 5, overflow=[], cov=[], nact=[])
    lf(joint, B)
    assert run._status == dict(resumed_at=[5], rollbacks_at=[5]) and any("RESUMED at step 5" in x for x in run.lines) and any("ROLL-BACK to step 5" in x for x in run.lines), (run._status, run.lines)


# ------------------------------------------------------------------------------------------------------------------------------ runs through train
def runs(T, w, tmp):
    import torch
    from lane_center.training import trainer
    seen, real_fit = {}, trainer.fit
    rd = lambda n: [json.loads(x) for x in open(os.path.join(tmp, n, "log.jsonl"))]  # noqa: E731
    text = lambda n: open(os.path.join(tmp, n, "train.log"), encoding="utf-8").read()  # noqa: E731
    start = torch.load(os.path.join(w["b_dir"], "model.pt"))["state"]
    h0 = torch.load(os.path.join(tmp, "h", "model.pt"))["state"]
    # s4: two steps on batch B; two global pre-step hooks around the trainer's: `before` sees the gradients of fit's backward (fit's clip off), `after` those after the trainer's per-group clip
    seen.update(before=[], after=[])
    with Built(T, [w["B"]]) as bt:
        state = {}

        def before(opt, a, k):
            if "n" in state:
                seen["before"].append(state["n"]())

        hb = register_optimizer_step_pre_hook(before)

        def fit(model, loss_fn, run, **kw):
            groups = dict(head=list(model.head.parameters()), nodes=model.trainable())
            state["n"] = lambda: {g: math.sqrt(sum(float(p.grad.double().square().sum()) for p in ps if p.grad is not None)) for g, ps in groups.items()}
            ha = register_optimizer_step_pre_hook(lambda opt, a, k: seen["after"].append(state["n"]()))
            try:
                seen["fit_kw"] = kw
                return real_fit(model, loss_fn, run, **kw)
            finally:
                ha.remove()
        T.T.fit = fit
        try:
            T.train(T.parse_args(cli(w, "s4", 1)), runs=tmp, ckpt_every=500)
        finally:
            T.T.fit = real_fit
            hb.remove()
        j4 = bt.joints[0]
    assert len(seen["before"]) == len(seen["after"]) == 2, seen
    for bf, af in zip(seen["before"], seen["after"]):
        assert bf["nodes"] > T.CLIP and math.hypot(bf["head"], bf["nodes"]) > T.CLIP, f"the test needs the clip active on the node head and fit's own clip off: {bf}"
        for g in ("head", "nodes"):
            assert abs(af[g] - min(bf[g], T.CLIP * bf[g] / (bf[g] + 1e-6))) < 1e-4 * max(bf[g], 1e-3), f"the {g} group is not clipped on its own: before {bf} after {af}"
    rows = rd("s4")
    last = rows[-1]
    assert last["step"] == 2 and abs(last["clip_nodes"] - min(1.0, T.CLIP / (seen["before"][-1]["nodes"] + 1e-6))) < 1e-5 and abs(last["clip_head"] - min(1.0, T.CLIP / (seen["before"][-1]["head"] + 1e-6))) < 1e-5, last
    assert abs(last["grad_norm"] - math.hypot(seen["before"][-1]["head"], seen["before"][-1]["nodes"])) < 1e-3 * last["grad_norm"], "fit measures the joint norm (its clip off)"
    for k in ("head", "b_loss", "b_e", "b_mean", "label_s", "overflow", "pair_cov", "n_valid", "gt_cov", "upd_head", "nll_s", "ce1"):
        assert k in last and math.isfinite(last[k]), (k, last)
    assert "ushare" in last and "gshare" in last, "s4: the shares at the last step"
    assert 0 < last["ushare"] < 1 and 0 < last["gshare"] < 0.1 and last["upd_head"] > 0 and last["overflow"] == 0, last                    # the toy's B loss dominates the node head's gradient
    assert last["nn_min"] > 0 and last["pos_grad_max"] > 0 and math.isfinite(last["pos_grad_max"]), last
    cfg = json.load(open(os.path.join(tmp, "s4", "config.json")))
    assert cfg["design"] == "jlive" and cfg["seed"] == 2 and cfg["clip"] == 0 and cfg["clip_per_group"] == 3.0 and cfg["args"]["none_weight"] == 0.25 and "pos_loss" not in cfg["args"] and cfg["args"]["head_seed"] == 2, cfg
    assert [id(p) for p in seen["fit_kw"]["params"]] == [id(p) for p in list(j4.head.parameters()) + j4.trainable()] and seen["fit_kw"]["sched"] == "cosine" and seen["fit_kw"]["lr"] == 1e-4, "fit optimises the head and the node head, nothing frozen"
    tx = text("s4")
    assert "jlive arm s4" in tx and "live_inputs True" in tx and "head h" in tx and w["b_dir"] in tx and "step 1 frames ['f2', 'f3']" in tx and "step 2 frames ['f2', 'f3']" in tx and "> 0: s4" in tx and "step 2: update share" in tx, tx[-1500:]
    # model.pt: the live head in jtoken_train's format, B' as trained; what moved per arm
    ck = torch.load(os.path.join(tmp, "s4", "model.pt"), weights_only=False)
    assert ck["args"]["live_inputs"] == 1 and ck["args"]["train_nodes"] == 1 and ck["args"]["head_run"] == "h" and ck["args"]["b_run"] == w["b_dir"] and ck["b_args"]["soft_nms"] == SOFT and ck["rec"]["overflow"] == [] and len(ck["rec"]["b"]) == 2
    hm, _ = LN.load_head("s4", "cpu", tmp)
    assert hm.live_inputs and all(torch.equal(hm.state_dict()[k], j4.head.state_dict()[k].cpu()) for k in hm.state_dict())

    def moved(run):
        b = load_b(run, tmp).state_dict()
        h = LN.load_head(run, "cpu", tmp)[0].state_dict()
        return sorted({k.split(".")[0] for k in b if not torch.equal(b[k], start[k])}), any(not torch.equal(h[k], h0[k]) for k in h if k != "step")
    assert moved("s4") == (["nodes"], True), moved("s4")
    with Built(T, [w["B"]]) as bt:
        T.train(T.parse_args(cli(w, "z", 0)), runs=tmp, ckpt_every=500)
    assert moved("z") == ([], True), moved("z")
    assert "ushare" not in rd("z")[-1] and rd("z")[-1]["b_loss"] > 0 and "jlive arm z" in text("z"), "z: no share; B''s loss logged"
    # B''s stored args (`qgraph.from_args`): the removed loss switches and the end head at their off values (the args of the stored B' runs) load, another value is refused by name with the tag
    from lane_center.net.model import qgraph as QG
    os.makedirs(os.path.join(tmp, "bx"))
    for extra, why in ((dict(QG.REMOVED), None), (dict(ends=True), "{'ends': True}: options of the lane head that no longer exist (the tag v1 keeps them)"), (dict(node_loss="zone"), "{'node_loss': 'zone'}"),
                       (dict(tier_w=[1.0, 0.5, 0.2]), "'tier_w'"), (dict(soft_nms=[1.5, 0.1, 3]), "E277 (radius, tau, passes) no longer exists (the tag v1 keeps it)")):
        torch.save(dict(ck, b_args=dict(ck["b_args"], **extra)), os.path.join(tmp, "bx", "model.pt"))
        if why is None:
            assert all(torch.equal(v, ck["b_state"][k]) for k, v in load_b("bx", tmp).state_dict().items()), "B' with the removed options at their off values is not the stored B'"
        else:
            refuses(lambda: load_b("bx", tmp), why)
    # the stage of a research run: a name with a folder ("<run>/stage2", `lane_train.py`) is exported and read back too
    with Built(T, [w["B"]]):
        T.train(T.parse_args(cli(w, "nest/stage2", 1, steps=1)), runs=tmp, ckpt_every=500)
    nest = os.path.join(tmp, "nest", "stage2")
    assert LN.load_head("nest/stage2", "cpu", tmp)[0].live_inputs and not os.path.exists(os.path.join(nest, ".done.FALSE")), os.listdir(nest)
    # the export check: a frozen tensor of B' that moved (here: a start that differs) is refused and fit's .done becomes .done.FALSE
    jz = bt.joints[0]
    st = {k: v.clone() for k, v in start.items()}
    st[next(k for k in st if k.startswith("pyr.") and st[k].is_floating_point())] += 1.0
    run_z = trainer.Run("z", root=tmp)
    refuses(lambda: T.export(run_z, jz, json.load(open(os.path.join(tmp, "z", "config.json")))["args"], {"width": 16, "soft_nms": SOFT}, st), "must stay as at the start")
    sz = json.load(open(os.path.join(tmp, "z", "status.json")))
    assert os.path.exists(os.path.join(tmp, "z", ".done.FALSE")) and not os.path.exists(os.path.join(tmp, "z", ".done")) and sz["state"] == "failed" and "must stay as at the start" in sz["error"], sz
    # a kill survives a resume: the reason in KILLED and status.json, the folder is refused at the next start
    ob = LQG.node_loss
    LQG.node_loss = lambda no, tg: (torch.tensor(float("nan")), {})
    try:
        with Built(T, [w["B"]]):
            kills(lambda: T.train(T.parse_args(cli(w, "kd", 1)), runs=tmp, ckpt_every=500), "not finite")
    finally:
        LQG.node_loss = ob
    assert os.path.exists(os.path.join(tmp, "kd", "KILLED")), "a kill wrote no KILLED file"
    assert "not finite" in open(os.path.join(tmp, "kd", "KILLED")).read() and "not finite" in json.load(open(os.path.join(tmp, "kd", "status.json")))["killed"]
    with Built(T, [w["B"]]):
        refuses(lambda: T.train(T.parse_args(cli(w, "kd", 1)), runs=tmp, ckpt_every=500), "stopped by a kill rule")
    # a step skipped by LabelOverflow is the run without it: [A, B] with B over PMAX = the one-step run on [A] (all but the head's forward counter)
    pmax, LC.PMAX = LC.PMAX, 0
    try:
        with Built(T, [w["A"], w["B"]]):
            T.train(T.parse_args(cli(w, "ov", 1)), runs=tmp, ckpt_every=500)
        with Built(T, [w["A"]]):
            T.train(T.parse_args(cli(w, "one", 1, steps=1)), runs=tmp, ckpt_every=500)
    finally:
        LC.PMAX = pmax
    ov, one = (torch.load(os.path.join(tmp, n, "model.pt"), weights_only=False) for n in ("ov", "one"))
    assert ov["rec"]["overflow"] == [2] and math.isnan(ov["rec"]["b"][1]) and json.load(open(os.path.join(tmp, "ov", "status.json")))["updates"] == 1
    assert all(torch.equal(ov["b_state"][k], one["b_state"][k]) for k in one["b_state"]) and all(torch.equal(ov["state"][k], one["state"][k]) for k in one["state"] if k != "step"), "the skipped step changed a weight"
    # the resume: killed at step 3, resumed from the checkpoint of step 2 = the straight 4-step run, bit for bit; flagged in the log and in status.json
    with Built(T, [w["B"]]):
        T.train(T.parse_args(cli(w, "st", 1, steps=4)), runs=tmp, ckpt_every=2)
        real_make, n = T.make_loss, [0]

        def flaky(run, joint, args, hook):
            f = real_make(run, joint, args, hook)

            def g(m, b):
                n[0] += 1
                if n[0] == 3:
                    raise RuntimeError("killed")
                return f(m, b)
            return g
        T.make_loss = flaky
        try:
            try:
                T.train(T.parse_args(cli(w, "rs", 1, steps=4)), runs=tmp, ckpt_every=2)
                raise AssertionError("the run was not killed")
            except RuntimeError as e:
                assert "killed" in str(e), e
            T.make_loss = real_make
            T.train(T.parse_args(cli(w, "rs", 1, steps=4)), runs=tmp, ckpt_every=2)
        finally:
            T.make_loss = real_make
    a_, b_ = (torch.load(os.path.join(tmp, n_, "model.pt"), weights_only=False) for n_ in ("st", "rs"))
    for k in ("state", "b_state"):
        assert all(torch.equal(a_[k][x], b_[k][x]) for x in a_[k]), f"the resumed run is not the straight run ({k})"
    assert a_["rec"] == b_["rec"] and len(a_["rec"]["b"]) == 4, (a_["rec"], b_["rec"])
    assert json.load(open(os.path.join(tmp, "rs", "status.json")))["resumed_at"] == [2] and "RESUMED at step 2" in text("rs") and "resumed_at" not in json.load(open(os.path.join(tmp, "st", "status.json")))
    # a resume with another recipe is refused (every recipe key)
    cfg, folder = json.load(open(os.path.join(tmp, "st", "config.json")))["args"], os.path.join(tmp, "st")
    T.check_start(cfg, folder)
    ch = dict(seed=lambda v: v + 1, head_run=lambda v: v + "x", head_sha256=lambda v: "0" * 64, b_run=lambda v: v + "x", b_sha256=lambda v: "0" * 64, train_nodes=lambda v: 1 - v, live_inputs=lambda v: 1 - v, b_weight=lambda v: v * 2,
              none_weight=lambda v: v * 2, head_seed=lambda v: v + 1, bs=lambda v: v + 1, steps=lambda v: v + 1, lr=lambda v: v * 2,
              b_state_from=lambda v: "bst", b_state_sha256=lambda v: "0" * 64, train_pyr=lambda v: 1 - v, pyr_lr_mult=lambda v: v * 2, output_layers=lambda v: "soft_output",
              thin_max=lambda v: v + 1.0, token_nms=lambda v: {"along": 1.0}, output_snap=lambda v: {"chord": 0.0}, reach_weight=lambda v: v + 1.0, pix=lambda v: v + 16,
              deliver_nms=lambda v: {"along": 1.0}, fork_loss=lambda v: "all", node_pos=lambda v: "lateral", assign_map=lambda v: 1 - v,
              curve_weight=lambda v: v + 1.0, assign_level=lambda v: "link")
    assert set(ch) == set(T.RECIPE), f"a recipe key without a refusal test: {set(ch) ^ set(T.RECIPE)}"
    for k in ch:
        refuses(lambda: T.check_start(dict(cfg, **{k: ch[k](cfg[k])}), folder), "of another run")
    # a stored config of before E393's four keys resumes as their defaults; one that names removed options at their off values too (every run of before 2026-11-28); at another value it is refused by name and tag
    old = {k: v for k, v in cfg.items() if k not in T.RECIPE_DEFAULTS}
    os.makedirs(os.path.join(tmp, "oldcfg"))
    for extra, why in ((dict(pos_loss="sum", rounds=0, wire_weight=0.0, msg="real", K=512, cache=None), None), (dict(rounds=1), "{'rounds': 1}: options that no longer exist (the tag v1 keeps them)")):
        json.dump(dict(design="jlive", args=dict(old, **extra)), open(os.path.join(tmp, "oldcfg", "config.json"), "w"))
        if why is None:
            T.check_start(cfg, os.path.join(tmp, "oldcfg"))
        else:
            refuses(lambda: T.check_start(cfg, os.path.join(tmp, "oldcfg")), why)
    # E425: --output-layers trains the head WITH the soft output layers in its forward: two steps, finite losses, another first loss than without them, and the model keeps the layers' settings (build_head builds them)
    from lane_center.net.model import jtoken as JK
    with Built(T, [w["B"]]):
        T.train(T.parse_args(cli(w, "ol", 1, steps=2, extra=["--output-layers", "soft_output"])), runs=tmp, ckpt_every=500)
    m_ol = torch.load(os.path.join(tmp, "ol", "model.pt"), weights_only=False)
    layers = JK.OUTPUT_LAYERS["soft_output"]
    assert m_ol["args"]["output_layers"] == "soft_output" and all(m_ol["args"].get(k) == v for k, v in layers.items()), m_ol["args"]
    assert all(math.isfinite(x) for x in m_ol["rec"]["h"]) and m_ol["rec"]["h"][0] != a_["rec"]["h"][0], ("the loss is read after the layers", m_ol["rec"]["h"], a_["rec"]["h"])
    head = LN.build_head(m_ol["args"])
    assert head.skip == layers["skip_suppress"] and head.gap == layers["close_gaps"] and head.fork == layers["fork_gate"] and head.refine == layers["refine_positions"]
    # steps 2 - 4: the thinning, the close-token step, the output snap and the reachability loss through two steps: finite, another run than without them,
    # the thinning draws per step, the model keeps the settings (`from_checkpoint` builds them)
    from lane_center.net.model import qsnap as QS
    from lane_center.net.model import qthin as QTH
    seen, calls = [], dict(nms=0, bridge=0)
    real_thin, real_nms, real_bridge, real_reach = QTH.random_thin, QTH.soft_nms, LLD.assigned_tables, T.LR.reach_loss
    QTH.random_thin = lambda tk, token, rmax, seed, step: seen.append((rmax, seed, step, int(tk["valid"].sum()))) or real_thin(tk, token, rmax, seed, step)
    QTH.soft_nms = lambda tk, cfg: calls.__setitem__("nms", calls["nms"] + 1) or real_nms(tk, cfg)
    LLD.assigned_tables = lambda tn, tables, K: calls.__setitem__("bridge", calls["bridge"] + 1) or real_bridge(tn, tables, K)
    # a path loss of exactly 7 that carries the graph: the toy tables have no junction, so its share of the step's loss is read from the log
    T.LR.reach_loss = lambda out, lb, tables: (out["logp"].sum() * 0.0 + 7.0, real_reach(out, lb, tables)[1])
    try:
        with Built(T, [w["B"]]):
            T.train(T.parse_args(cli(w, "st4", 1, steps=2, extra=["--thin-max", "3.0", "--token-nms", "dir14", "--output-snap", "map", "--reach-weight", "1.0"])), runs=tmp, ckpt_every=500)
    finally:
        QTH.random_thin, QTH.soft_nms, LLD.assigned_tables, T.LR.reach_loss = real_thin, real_nms, real_bridge, real_reach
    assert calls["bridge"] == 2 and calls["nms"] >= 2, ("the labels of every thinned step are bridged, the network runs the close-token step", calls)
    m4 = torch.load(os.path.join(tmp, "st4", "model.pt"), weights_only=False)
    assert [s[:3] for s in seen] == [(3.0, m4["args"]["head_seed"], 1), (3.0, m4["args"]["head_seed"], 2)], ("the thinning of every step", seen)
    assert all(math.isfinite(x) for x in m4["rec"]["h"]) and m4["rec"]["h"][0] != a_["rec"]["h"][0], (m4["rec"]["h"], a_["rec"]["h"])
    rows = [json.loads(x) for x in open(os.path.join(tmp, "st4", "log.jsonl"))]
    assert "reach_pos" in rows[-1] and "pairs" in rows[-1], rows[-1]
    r, rec = rows[-1], m4["rec"]                                           # total = the mean loss of both steps, rec = the head and B' loss of each
    want = sum(rec["h"]) / 2 + m4["args"]["b_weight"] * sum(rec["b"]) / 2 + 7.0
    assert abs(r["total"] - want) < 1e-2, ("every step's loss holds the path loss at its weight 1", r["total"], want)
    net = LN.LaneNet.from_checkpoint(os.path.join(tmp, "st4", "model.pt"))[0]
    assert net.nms == QTH.PRESETS["dir14"] and net.out_snap == QS.PRESETS["map"] and net.snap is None, "the model keeps the steps"
    # D167: --deliver-nms keeps the close-token step in the model and trains without it: the plain run's weights bit for bit, the step never called
    refuses(lambda: T.parse_args(cli(w, "x", 1, extra=["--token-nms", "dir14", "--deliver-nms", "dir14"])), "give one")
    called, real_nms = [], QTH.soft_nms
    QTH.soft_nms = lambda tk, cfg: called.append(1) or real_nms(tk, cfg)
    try:
        with Built(T, [w["B"]]):
            T.train(T.parse_args(cli(w, "dn", 1, steps=len(a_["rec"]["h"]), extra=["--deliver-nms", "dir14", "--output-snap", "map"])), runs=tmp, ckpt_every=500)
    finally:
        QTH.soft_nms = real_nms
    mdn = torch.load(os.path.join(tmp, "dn", "model.pt"), weights_only=False)
    assert not called and all(torch.equal(a_[k][x], mdn[k][x]) for k in ("state", "b_state") for x in a_[k]), "delivering with the step changes the training"
    assert mdn["args"]["token_nms"] == QTH.PRESETS["dir14"] and LN.LaneNet.from_checkpoint(os.path.join(tmp, "dn", "model.pt"))[0].nms == QTH.PRESETS["dir14"], "the model delivers with the step"
    _reach_by_hand()
    # E437: --fork-loss all: the live labels carry the successor groups, the loss reads fork='all', two finite steps, the model's args keep the option; a
    # run without it builds no groups
    from lane_center.net.loss import loss_jtoken as LJ
    grouped, forks, real_lb, real_jl = [], [], LLD.label_batch, LJ.jtoken_loss
    LLD.label_batch = lambda *a, **k: grouped.append(a[6] if len(a) > 6 else k.get("groups", False)) or real_lb(*a, **k)
    LJ.jtoken_loss = lambda *a, **k: forks.append(k.get("fork", "any")) or real_jl(*a, **k)
    try:
        with Built(T, [w["B"]]):
            T.train(T.parse_args(cli(w, "fk", 1, steps=2, extra=["--fork-loss", "all"])), runs=tmp, ckpt_every=500)
        assert grouped == [True, True] and forks == ["all", "all"], (grouped, forks)
        del grouped[:], forks[:]
        with Built(T, [w["B"]]):
            T.train(T.parse_args(cli(w, "fk0", 1, steps=1)), runs=tmp, ckpt_every=500)
        assert grouped == [False] and forks == ["any"], (grouped, forks)
    finally:
        LLD.label_batch, LJ.jtoken_loss = real_lb, real_jl
    mfk = torch.load(os.path.join(tmp, "fk", "model.pt"), weights_only=False)
    assert mfk["args"]["fork_loss"] == "all" and all(math.isfinite(x) for x in mfk["rec"]["h"]), mfk["args"].get("fork_loss")
    # D172: --node-pos lateral: B''s node loss is called with pos='lateral' in every step, the model's args keep the option; a run without it calls the default
    seen_pos, real_nl = [], T.LQG.node_loss
    T.LQG.node_loss = lambda no, tg, **k: seen_pos.append(k.get("pos", "l1")) or real_nl(no, tg, **k)
    try:
        with Built(T, [w["B"]]):
            T.train(T.parse_args(cli(w, "np", 1, steps=2, extra=["--node-pos", "lateral"])), runs=tmp, ckpt_every=500)
        assert seen_pos == ["lateral", "lateral"], seen_pos
        del seen_pos[:]
        with Built(T, [w["B"]]):
            T.train(T.parse_args(cli(w, "np0", 1, steps=1)), runs=tmp, ckpt_every=500)
        assert seen_pos == ["l1"], seen_pos
    finally:
        T.LQG.node_loss = real_nl
    assert torch.load(os.path.join(tmp, "np", "model.pt"), weights_only=False)["args"]["node_pos"] == "lateral"
    # D172: --assign-map 1: the items carry a map, the head's assignment and its loss run in every step (finite, logged), the model keeps the option and the
    # assignment's weights; the map encoder starts as B''s
    import numpy as np
    from lane_center.net.prep import map_sim as MS
    from lane_center.net.prep import map_store as MST
    from lane_center.net.prep import qtargets as QT
    mitems = []
    for it in w["items"][2:]:
        p = np.asarray(it["table"]["pos"], float)
        g = dict(pieces=[QT._piece("A", np.linspace(p[0], p[1], 9))], events=[], sample=it["token"])
        mitems.append(dict(it, **MST.map_item(g, MS.make_map(g, "exact"))))
    # an assignment loss of exactly 7 that carries the graph of the head's distribution (the real one is checked by hand in test_lane_net): its share of the
    # step's loss is read from the log
    seen_a, real_nll = [], T.LJ.assign_nll
    T.LJ.assign_nll = lambda P, tgt, dust, wl: (seen_a.append(tuple(P.shape)) or (P.sum() * 0.0 + 7.0), 0.5)
    try:
        with Built(T, [LLD.collate(mitems)]):
            T.train(T.parse_args(cli(w, "am", 1, steps=2, extra=["--assign-map", "1"])), runs=tmp, ckpt_every=500)
    finally:
        T.LJ.assign_nll = real_nll
    assert len(seen_a) == 2 and seen_a[0][:2] == (2, KT), seen_a
    ma = torch.load(os.path.join(tmp, "am", "model.pt"), weights_only=False)
    assert ma["args"]["assign_map"] == 1 and any(k.startswith("amap_asg.") for k in ma["state"]), ma["args"].get("assign_map")
    last = [json.loads(x) for x in open(os.path.join(tmp, "am", "log.jsonl"))][-1]
    want = sum(ma["rec"]["h"]) / 2 + ma["args"]["b_weight"] * sum(ma["rec"]["b"]) / 2 + 7.0
    assert abs(last["total"] - want) < 1e-2 and last["asg"] == 7.0 and last["asg_acc"] == 0.5, ("every step's loss holds the assignment loss at weight 1", last["total"], want)
    j0, _ = T.build(T.resolve(T.parse_args(cli(w, "am0", 1, extra=["--assign-map", "1"])), tmp), tmp)
    assert all(torch.equal(v, j0.b.menc.state_dict()[k]) for k, v in j0.head.amap_enc.state_dict().items()), "the map encoder does not start as B''s"
    # D177: --assign-level link: the links (per source and class the TOP successors) are assigned, not the tokens; the model keeps the option; without
    # --assign-map it is refused
    seen_a[:] = []
    T.LJ.assign_nll = lambda P, tgt, dust, wl: (seen_a.append(tuple(P.shape)) or (P.sum() * 0.0 + 7.0), 0.5)
    try:
        with Built(T, [LLD.collate(mitems)]):
            T.train(T.parse_args(cli(w, "al", 1, steps=2, extra=["--assign-map", "1", "--assign-level", "link"])), runs=tmp, ckpt_every=500)
    finally:
        T.LJ.assign_nll = real_nll
    assert len(seen_a) == 2 and seen_a[0][:2] == (2, 2 * KT * T.LCV.TOP), seen_a
    assert torch.load(os.path.join(tmp, "al", "model.pt"), weights_only=False)["args"]["assign_level"] == "link"
    refuses(lambda: T.parse_args(cli(w, "al0", 1, extra=["--assign-level", "link"])), "needs --assign-map 1")
    # D177: --curve-weight W with --node-pos none: the items carry their GT centre lines, the curve loss runs in every step on the live tokens (a stub of
    # exactly 5 that carries the graph of the positions: its share of the step's loss is read from the log), B''s node loss has no position term
    citems = []
    for it in w["items"][2:]:
        p = np.asarray(it["table"]["pos"], float)
        d = (p[-1] - p[0]) / max(np.linalg.norm(p[-1] - p[0]), 1e-9)
        citems.append(dict(it, g05=np.linspace(p[0], p[-1], 40).astype(np.float32), t05=np.tile(d, (40, 1)).astype(np.float32)))
    cb = LLD.collate(citems)
    assert len(cb["lines"]) == 2 and cb["lines"][0][0].shape == (40, 2)
    seen_c, seen_pos, real_cl = [], [], T.LCV.curve_loss
    T.LCV.curve_loss = lambda out, pos, dirv, lines: (seen_c.append((tuple(pos.shape), pos.requires_grad, len(lines))) or (pos.sum() * 0.0 + 5.0, dict(curve=5.0)))
    T.LQG.node_loss = lambda no, tg, **k: seen_pos.append(k.get("pos", "l1")) or real_nl(no, tg, **k)
    try:
        with Built(T, [cb]):
            T.train(T.parse_args(cli(w, "cv", 1, steps=2, extra=["--curve-weight", "2", "--node-pos", "none"])), runs=tmp, ckpt_every=500)
    finally:
        T.LCV.curve_loss, T.LQG.node_loss = real_cl, real_nl
    assert seen_pos == ["none", "none"] and len(seen_c) == 2 and seen_c[0] == ((2, KT, 2), True, 2), (seen_pos, seen_c)
    mc = torch.load(os.path.join(tmp, "cv", "model.pt"), weights_only=False)
    last = [json.loads(x) for x in open(os.path.join(tmp, "cv", "log.jsonl"))][-1]
    want = sum(mc["rec"]["h"]) / 2 + mc["args"]["b_weight"] * sum(mc["rec"]["b"]) / 2 + 2 * 5.0
    assert abs(last["total"] - want) < 1e-2 and last["curve"] == 5.0 and mc["args"]["curve_weight"] == 2.0, ("every step's loss holds the curve loss at its weight", last["total"], want)
    assert last["b_off"] == 0.0, last["b_off"]
    # step 5: --pix 1 starts the new parts of the head at zero (the first step's loss is the run's without it), trains them, and the model builds them
    with Built(T, [w["B"]]):
        T.train(T.parse_args(cli(w, "px", 1, steps=2, extra=["--pix", "1"])), runs=tmp, ckpt_every=500)
    mp = torch.load(os.path.join(tmp, "px", "model.pt"), weights_only=False)
    new = [k for k in mp["state"] if k.startswith(("pixin.", "curve."))]
    assert new and abs(mp["rec"]["h"][0] - a_["rec"]["h"][0]) < 1e-5 and mp["rec"]["h"][1] != a_["rec"]["h"][1], (mp["rec"]["h"], a_["rec"]["h"])
    assert float(mp["state"]["pixin.2.weight"].abs().sum()) > 0 and float(mp["state"]["curve.2.weight"].abs().sum()) > 0, "the new parts train"
    assert mp["args"]["pix"] == 16 and LN.LaneNet.from_checkpoint(os.path.join(tmp, "px", "model.pt"))[0].head.pix == 16, "the model builds the head with the map reads, as wide as its B'"
    _bridge_by_hand()


def pyr_arms(T, w, tmp):
    """E393 through the trainer: the CLI refusals; --b-state-from loads the start run's b_state bit for bit (its file sha in the recipe; another base B' file, no b_state, a changed file refused); arm p (pyramid trainable at lr x 0.1, the node anchor
    on) two steps through `train` between spy hooks: two AdamW groups, the pyramid's rate 0.1 x the head's in every step, the three groups clipped each on its own, the pyramid and the node head moved from the START state, the logged numbers, the
    log lines; c (pyramid frozen) and e (b_weight 0) from the same start: c moves only the node head; the pyramid-gradient kill, the frozen pyramid in c, the B-rise kill only with the anchor; p resumed = p straight, bit for bit"""
    import torch
    from lane_center.training import trainer
    st, B = w["st"], w["B"]
    rd = lambda n: [json.loads(x) for x in open(os.path.join(tmp, n, "log.jsonl"))]  # noqa: E731
    text = lambda n: open(os.path.join(tmp, n, "train.log"), encoding="utf-8").read()  # noqa: E731
    P = ["--b-state-from", "bst", "--train-pyr", "1", "--pyr-lr-mult", "0.1"]
    refuses(lambda: T.parse_args(cli(w, "x", 0, extra=["--train-pyr", "1"])), "needs --train-nodes 1")
    refuses(lambda: T.parse_args(cli(w, "x", 1, live=0)), "E372's control arm b: B''s node head on its own loss only) no longer exists (the tag v1 keeps it)")
    refuses(lambda: T.parse_args(cli(w, "x", 1, extra=["--pyr-lr-mult", "0.1"])), "only with --train-pyr 1")
    # the start state
    a = T.resolve(T.parse_args(cli(w, "x", 1, extra=["--b-state-from", "bst"])), tmp)
    assert a["b_state_from"] == "bst" and a["b_state_sha256"] == BP.file_sha256(os.path.join(tmp, "bst", "model.pt")) and a["train_pyr"] == 0 and a["pyr_lr_mult"] == 1.0, a
    j = T.build(a, tmp)[0]
    assert all(torch.equal(j.b.state_dict()[k], st[k]) for k in st), "the start B' is not the b_state of --b-state-from"
    a0 = T.resolve(T.parse_args(cli(w, "x", 1)), tmp)
    assert a0["b_state_from"] is None and a0["b_state_sha256"] is None and not all(torch.equal(T.build(a0, tmp)[0].b.state_dict()[k], st[k]) for k in st), "without --b-state-from: the B' file's state"
    ck = torch.load(os.path.join(tmp, "bst", "model.pt"), weights_only=False)
    for n_, c_ in (("bst_other", dict(ck, args=dict(ck["args"], b_sha256="0" * 64))), ("bst_none", {k: v for k, v in ck.items() if k != "b_state"})):
        os.makedirs(os.path.join(tmp, n_))
        torch.save(c_, os.path.join(tmp, n_, "model.pt"))
    refuses(lambda: T.resolve(T.parse_args(cli(w, "x", 1, extra=["--b-state-from", "bst_other"])), tmp), "is not --b-run")
    refuses(lambda: T.resolve(T.parse_args(cli(w, "x", 1, extra=["--b-state-from", "bst_none"])), tmp), "carries no b_state")
    refuses(lambda: T.build(dict(a, b_state_sha256="0" * 64), tmp), "changed since")
    # arm p through `train`, between spy hooks (as `runs`)
    seen, real_fit = dict(before=[], after=[], lr=[]), trainer.fit
    with Built(T, [B]) as bt:
        state = {}
        hb = register_optimizer_step_pre_hook(lambda opt, a_, k_: seen["before"].append(state["n"]()) if "n" in state else None)

        def fit(model, loss_fn, run, **kw):
            groups = dict(head=list(model.head.parameters()), nodes=model.node_params(), pyr=model.pyr_params())
            state["n"] = lambda: {g: math.sqrt(sum(float(p.grad.double().square().sum()) for p in ps if p.grad is not None)) for g, ps in groups.items()}

            def after(opt, a_, k_):
                seen["after"].append(state["n"]())
                seen["lr"].append([g["lr"] for g in opt.param_groups])
            ha = register_optimizer_step_pre_hook(after)
            try:
                seen["fit_kw"] = kw
                return real_fit(model, loss_fn, run, **kw)
            finally:
                ha.remove()
        T.T.fit = fit
        try:
            T.train(T.parse_args(cli(w, "p", 1, extra=P)), runs=tmp, ckpt_every=500)
        finally:
            T.T.fit = real_fit
            hb.remove()
        jp = bt.joints[0]
    assert len(seen["before"]) == len(seen["after"]) == 2 and all(bf["pyr"] > 0 for bf in seen["before"]), seen["before"]
    for bf, af in zip(seen["before"], seen["after"]):
        for g in ("head", "nodes", "pyr"):
            assert abs(af[g] - min(bf[g], T.CLIP * bf[g] / (bf[g] + 1e-6))) < 1e-4 * max(bf[g], 1e-3), f"the {g} group is not clipped on its own: before {bf} after {af}"
    assert any(bf["pyr"] > T.CLIP or bf["nodes"] > T.CLIP for bf in seen["before"]), f"the test needs an active clip on a B' group: {seen['before']}"
    assert all(len(l_) == 2 and l_[0] > 0 and abs(l_[1] - 0.1 * l_[0]) < 1e-15 for l_ in seen["lr"]), f"the pyramid's rate is not 0.1 x the head's: {seen['lr']}"
    g0, g1 = seen["fit_kw"]["params"]
    assert [id(p) for p in g0["params"]] == [id(p) for p in list(jp.head.parameters()) + jp.node_params()] and [id(p) for p in g1["params"]] == [id(p) for p in jp.pyr_params()] and g1["lr_mult"] == 0.1 and "lr_mult" not in g0
    last = rd("p")[-1]
    for k in ("gn_head", "gn_nodes", "gn_pyr", "pshare", "clip_pyr", "upd_nodes", "upd_pyr", "upd_head", "cov_mean", "nact_mean", "b_loss"):
        assert k in last and math.isfinite(last[k]), (k, last)
    assert last["gn_pyr"] > 0 and 0 < last["pshare"] < 1 and last["upd_pyr"] > 0 and abs(last["gn_pyr"] - seen["before"][-1]["pyr"]) < 1e-4 * last["gn_pyr"], last
    tx = text("p")
    assert "jlive arm s4 + pyramid" in tx and "its state from bst" in tx and "lr x 0.1" in tx and "gives B''s pyramid a gradient of norm" in tx and "'lines05.weight', 'lines05.bias'" in tx, tx[-2000:]
    cfg = json.load(open(os.path.join(tmp, "p", "config.json")))["args"]
    assert cfg["train_pyr"] == 1 and cfg["pyr_lr_mult"] == 0.1 and cfg["b_state_from"] == "bst"
    T.check_start(cfg, os.path.join(tmp, "p"))

    def moved(run):                                                                         # against the START state (st), not the B' file
        b = load_b(run, tmp).state_dict()
        return sorted({k.split(".")[0] for k in b if not torch.equal(b[k], st[k])})
    assert moved("p") == ["nodes", "pyr"] and all(torch.equal(load_b("p", tmp).state_dict()[k], jp.b.state_dict()[k]) for k in st), moved("p")
    with Built(T, [B]):
        T.train(T.parse_args(cli(w, "c", 1, extra=["--b-state-from", "bst"])), runs=tmp, ckpt_every=500)
        T.train(T.parse_args(cli(w, "e", 1, extra=P + ["--b-weight", "0"])), runs=tmp, ckpt_every=500)
    assert moved("c") == ["nodes"] and moved("e") == ["nodes", "pyr"], (moved("c"), moved("e"))
    assert "gives B''s pyramid" not in text("c") and "gn_pyr" not in rd("c")[-1] and "gn_pyr" in rd("e")[-1]
    # the kills: the pyramid without a gradient (its outputs cut), a pyramid gradient in c, the B-rise kill with the anchor only

    def built(extra):
        args = T.resolve(T.parse_args(cli(w, "d", 1, steps=1, extra=extra)), tmp)
        joint = T.build(args, tmp)[0]
        run = NoRun()
        hook = T.StepHook(run, joint)
        joint.train()
        return joint, T.make_loss(run, joint, args, hook), hook, run
    ob = LQG.node_loss
    joint, lf, _, _ = built(P)
    fw = joint.b.pyr.forward
    joint.b.pyr.forward = lambda x: {k: v.detach() for k, v in fw(x).items()}
    pp0 = next(joint.b.pyr.parameters())
    LQG.node_loss = lambda no, tg: (lambda r: (r[0] + 1e-3 * pp0.sum(), r[1]))(ob(no, tg))   # only B''s loss reaches the pyramid: the check reads the head's loss alone
    try:
        kills(lambda: lf(joint, B), "gives B''s pyramid no gradient")
    finally:
        LQG.node_loss = ob
    # e (b_weight 0): B''s loss stays out of the backward: a B' loss with a finite value and an infinite gradient leaves the step's gradients finite
    joint, lf, _, _ = built(P + ["--b-weight", "0"])

    def bad(no, tg):
        loss, info = ob(no, tg)
        x = no["e"].float().flatten()[0]
        return loss + (x - x.detach()).abs().sqrt(), info
    LQG.node_loss = bad
    try:
        loss, info = lf(joint, B)
    finally:
        LQG.node_loss = ob
    loss.backward()
    assert loss.item() == info["head"] and all(bool(torch.isfinite(p.grad).all()) for p in joint.trainable() if p.grad is not None), "e: B''s loss reached the backward"
    joint, lf, hook, _ = built(["--b-state-from", "bst"])
    opt = torch.optim.AdamW(list(joint.head.parameters()), lr=1e-4)
    for p in joint.head.parameters():
        p.grad = torch.ones_like(p)
    pp = next(joint.b.pyr.parameters())
    pp.grad = torch.ones_like(pp)
    kills(lambda: hook(opt, (), {}), "hold a gradient")
    for extra, killed in ((P, True), (P + ["--b-weight", "0"], False)):
        joint, lf, _, _ = built(extra)
        joint.rec = dict(b=[1.0] * 399, h=[1.0] * 399, overflow=[], cov=[], nact=[])
        if killed:
            kills(lambda: lf(joint, B), "B''s node loss rose")
        else:
            lf(joint, B)
    # p resumed after a crash at step 3 = p straight, bit for bit (the pyramid's group and its rate survive the checkpoint)
    with Built(T, [B]):
        T.train(T.parse_args(cli(w, "pst", 1, steps=4, extra=P)), runs=tmp, ckpt_every=2)
        real_make, n = T.make_loss, [0]

        def flaky(run, joint, args, hook):
            f = real_make(run, joint, args, hook)

            def g(m, b):
                n[0] += 1
                if n[0] == 3:
                    raise RuntimeError("killed")
                return f(m, b)
            return g
        T.make_loss = flaky
        try:
            try:
                T.train(T.parse_args(cli(w, "prs", 1, steps=4, extra=P)), runs=tmp, ckpt_every=2)
                raise AssertionError("the run was not killed")
            except RuntimeError as e:
                assert "killed" in str(e), e
            T.make_loss = real_make
            T.train(T.parse_args(cli(w, "prs", 1, steps=4, extra=P)), runs=tmp, ckpt_every=2)
        finally:
            T.make_loss = real_make
    a_, b_ = (torch.load(os.path.join(tmp, n_, "model.pt"), weights_only=False) for n_ in ("pst", "prs"))
    for k in ("state", "b_state"):
        assert all(torch.equal(a_[k][x], b_[k][x]) for x in a_[k]), f"p resumed is not p straight ({k})"
    assert a_["rec"] == b_["rec"] and len(a_["rec"]["cov"]) == 4, (a_["rec"], b_["rec"])
    print("E393 through jlive_train: --b-state-from = the start run's b_state bit for bit (refusals: another base file, no b_state, a changed file); arm p: two groups, the pyramid at 0.1 x the rate in every step, three clip groups, "
          f"pyramid + node head moved from the start, gn_pyr {last['gn_pyr']:.3g} (share {last['pshare']:.3f}); c moves the node head only, e both; the pyramid-gradient kill, the frozen pyramid in c, the B-rise kill with the anchor only; p resumed = p straight", flush=True)


def selftest(train_path=TRAIN):
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    assert not torch.cuda.is_available(), "the tests run on the CPU (CUDA_VISIBLE_DEVICES is set empty above)"
    T = MU.module("jlive_train_under_test", train_path)                                     # a module of its own (the toy patches its K), the file or a mutant of it
    rules(T)
    T.K = KT                                                                                # the toy's tokens per frame (the real K is checked in `rules`)
    with tempfile.TemporaryDirectory(dir=BP.SCRATCH) as tmp:
        w = world(tmp)
        steps_by_hand(T, w, tmp)
        runs(T, w, tmp)
        pyr_arms(T, w, tmp)
        import torch
        os.makedirs(os.path.join(tmp, "old"))                                                 # a checkpoint of before the network was one module is refused by name
        torch.save(dict(model={"src.model.pyr.w": torch.zeros(1)}), os.path.join(tmp, "old", "ckpt.pt"))
        refuses(lambda: T.check_start({}, os.path.join(tmp, "old")), "before the network became one module")
    print("jlive_train selftest ok", flush=True)


def real_check(train_path=TRAIN):
    """the real data (needs the E365 cache and the lane GT store): `batches` checks that the B' run is the checkpoint of the cache (seed 0's B' accepted, seed 1's refused) and hands out the live loader's batches (x, table, token, row, targets)"""
    from lane_center.net.prep import lane_ptok_data as LP
    T = MU.module("jlive_train_real", train_path)
    try:
        LP.cache_dir("train", 0, "e292_a")                                        # asserts unless the finished cache is there
    except AssertionError as e:
        if not str(e).startswith("no finished cache"):
            raise                                                                 # several caches match: a real problem, not a skip
        print(f"real check SKIPPED: no E365 TRAIN cache of B' seed 0 ({e})")
        return
    refuses(lambda: T.batches(0, 2, 0, "runs/e292_a_s1", "e292_a"), "is not the checkpoint that the cache")
    b = next(iter(T.batches(0, 2, 0, "runs/e292_a_s0", "e292_a")))
    assert sorted(b) == ["row", "table", "targets", "token", "x"] and b["x"].shape == (2, 39, 200, 200) and len(b["table"]) == 2, sorted(b)
    print("real check ok: the B' run is the cache's checkpoint, the live loader's batches")


def run_mutants():
    left = []
    with tempfile.TemporaryDirectory(dir=BP.SCRATCH) as tmp:
        src = open(TRAIN, encoding="utf-8").read()
        for k, (name, a, b) in enumerate(MUTANTS):
            if src.count(a) != 1:
                res = f"NOT APPLIED ({src.count(a)} matches)"
            else:
                p = os.path.join(tmp, f"m{k}.py")
                with open(p, "w", encoding="utf-8") as fh:
                    fh.write(src.replace(a, b))
                r = subprocess.run([sys.executable, "-P", "-m", "lane_center.net.tests.test_jlive_train", "one", p], capture_output=True, text=True, env=ENV)
                tail = ((r.stderr or r.stdout).strip().splitlines() or ["no output"])[-1][:150]
                res = "SURVIVED" if r.returncode == 0 else ("killed" if tail.startswith(("AssertionError", "Kill", "jlive_train_under_test.Kill")) else "CRASHED: " + tail)
            print(f"{res[:170]:<12} {name}", flush=True)
            if not res.startswith("killed"):
                left.append(name)
    print(f"{len(MUTANTS) - len(left)} of {len(MUTANTS)} killed", flush=True)
    return left


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "one":
        selftest(sys.argv[2])
        sys.exit(0)
    selftest()
    real_check()
    if len(sys.argv) < 2 or sys.argv[1] != "selftests":
        left = run_mutants()
        assert not left, f"mutants survived or crashed: {left}"
    print("test_jlive_train ok")
