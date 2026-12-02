"""Tests of the S4 joint trainer (`train/jlive_train.py`, E372) on the CPU: a toy `QGraph` as B' (a run folder with its model.pt, as the selftest of test_lane_net.py builds it), a small `JTokenHead` past the key-weight switch as the champion, frames whose GT tables are
made of the toy's own tokens, K 64; no cache, no GPU.

    python -P -m lane_center.net.tests.test_jlive_train            # the selftest, the real-data check (the E365 cache; skipped with the reason when it is missing), then the hand mutants of jlive_train.py, four children at a time with
                                                                   # one thread each (a shared box): each must make the selftest fail; left out when the same sources killed them all before (`mutant.unless_passed`, MUTANTS_FRESH=1 runs them)
    python -P -m lane_center.net.tests.test_jlive_train selftests  # the selftest and the real-data check only

The rules by hand (the kill rules on records, AdamW's step against torch's, the shares on a known case); one step by hand in each arm (the loss as defined); 2-step runs through `train` in each arm (what moves and what does not, the per-group clip between two spy hooks,
the logged numbers, the frames, model.pt read back, the export check); every kill; a step skipped by LabelOverflow = the run without it; the resume bit for bit and flagged, the roll-back flagged, every recipe key refused at a resume.
A mutant = one textual change of jlive_train.py; the mutated copy is loaded in place of the file (`one <path>`); KILLED = the child failed with an AssertionError or a `Kill` (its last line is printed). An unmutated copy runs
in a child beside the first mutants and must pass: else the launcher, not a mutant, would make the child fail (the mutants not started yet are then cancelled).
"""
import concurrent.futures as cf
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
from lane_center.net.model import qfuse as QF  # noqa: E402
from lane_center.net.prep import lane_tokcache as LC  # noqa: E402
from lane_center.net.loss import loss_qgraph as LQG  # noqa: E402
from lane_center.net.tests import mutant as MU  # noqa: E402
from lane_center.net.tests import test_lane_net as TLN  # noqa: E402  (its toy GT table)

os.makedirs(BP.SCRATCH, exist_ok=True)                                                       # the temporary folders of the test live below the problem's scratch
TRAIN = os.path.join(BP.ROOT, "training", "train", "jlive_train.py")
ENV = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")      # a shared box: one thread per child, four children at a time, no GPU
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
    ("the record is not checkpointed", "    def get_extra_state(self):\n        return {k: list(v) for k, v in self.rec.items()}", "    def get_extra_state(self):\n        return dict(b=[], h=[], overflow=[], cov=[], nact=[])"),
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
    ("the recipe lacks the E393 keys", "\"lr\",\n          \"b_state_from\", \"b_state_sha256\", \"train_pyr\", \"pyr_lr_mult\",\n", "\"lr\",\n"),
    ("the start state is not loaded (E393)", "        joint.b.load_state_dict(LN.load_checkpoint(p)[\"b_state\"])\n", "        pass\n"),
    ("the start run's base B' file is not checked (E393)", "        assert s[\"args\"].get(\"b_sha256\") == b_sha,", "        assert True,"),
    ("the start file is not re-checked at the build (E393)", "        assert BP.file_sha256(p) == args[\"b_state_sha256\"],", "        assert True,"),
    ("the pyramid trains in every arm with a node head (E393)", "train_pyr=bool(args.get(\"train_pyr\")),", "train_pyr=bool(args[\"train_nodes\"]),"),
    ("the assignment loss does not reach the loss (D172)", "            loss = loss + loss_a\n", "            pass\n"),
    ("the map encoder does not start as B''s (D172)", "        joint.head.amap_enc.load_state_dict(joint.b.menc.state_dict())\n", "        pass\n"),
    ("the curve loss does not reach the loss (D177)", "            loss = loss + curve_w * loss_c\n", "            pass\n"),
    ("the links' assignment is not used (D177)", "            if alevel == \"link\":", "            if False:"),
    ("the detached map modules are clipped with the head (D184)", "        self.heads = [p for p in joint.head.parameters() if id(p) not in apart]\n", "        self.heads = list(joint.head.parameters())\n"),
    ("--assign-detach without --assign-map is accepted (D184)", "    assert a.assign_map or not a.assign_detach,", "    assert True,"),
    ("the curve loss reads the detached positions (D177)", "LCV.curve_loss(out, tk[\"pos\"] if fz is None else fz[\"pos\"], tk[\"dirv\"]", "LCV.curve_loss(out, (tk[\"pos\"] if fz is None else fz[\"pos\"]).detach(), tk[\"dirv\"]"),
    ("the curve loss reads the unfused positions (sigma chain)", "LCV.curve_loss(out, tk[\"pos\"] if fz is None else fz[\"pos\"],", "LCV.curve_loss(out, tk[\"pos\"],"),
    ("the curve NLL is not asked for (sigma chain)", "sigma = dict(b=fz[\"b\"], common=out[\"bcommon\"], beta=nll_beta) if nll else None", "sigma = None"),
    ("the curve NLL reads the head's own scales (sigma chain)", "sigma = dict(b=fz[\"b\"],", "sigma = dict(b=fz[\"raw\"],"),
    ("the curve NLL has the wrong beta (sigma chain)", "common=out[\"bcommon\"], beta=nll_beta)", "common=out[\"bcommon\"], beta=0.5)"),
    ("the token anchor does not reach the loss (sigma chain)", "            loss = loss + anchor_w * loss_n\n", "            pass\n"),
    ("the token anchor ignores its weight (sigma chain)", "loss = loss + anchor_w * loss_n", "loss = loss + loss_n"),
    ("the token anchor does not train the scale (sigma chain)", "LCV.anchor_loss(out[\"btok\"], tk[\"pos\"],", "LCV.anchor_loss(out[\"btok\"].detach(), tk[\"pos\"],"),
    ("the token anchor reads the fused positions (sigma chain)", "LCV.anchor_loss(out[\"btok\"], tk[\"pos\"],", "LCV.anchor_loss(out[\"btok\"], fz[\"pos\"],"),
    ("the token anchor weighs by the none probability with a gradient (sigma chain)", "(1.0 - out[\"types\"].float().softmax(-1)[..., 0]).detach()", "(1.0 - out[\"types\"].float().softmax(-1)[..., 0])"),
    ("a non-finite token anchor is not a kill (sigma chain)", "            if not math.isfinite(float(loss_n)):\n", "            if False:\n"),
    ("the loader is not asked for the lines by the anchor (sigma chain)", "{\"lines\": True} if a.curve_weight or a.anchor_weight else {}", "{\"lines\": True} if a.curve_weight else {}"),
    ("the fusion's chain is not passed to the network (sigma chain)", "                  chain=LN.chain_of(args))", "                  chain=None)"),
    ("the new head tensors are not accepted as fresh (sigma chain)", " or (args.get(\"tok_sigma\") and k.startswith((\"sigma_head.\", \"sigma_common\")))", ""),
    ("the pixel scale of B''s pyramid is not read (sigma chain)", "int(bool((LN.load_checkpoint(os.path.join(_abs(b_run), \"model.pt\")).get(\"args\") or {}).get(\"pix_sigma\")) and a.tok_sigma_pix == 1)", "0"),
    ("--tok-sigma-pix 0 is ignored: the head reads B''s pixel scale (sigma chain)", " and a.tok_sigma_pix == 1)", ")"),
    ("--tok-sigma-pix 0 without --tok-sigma 1 is accepted", "    assert a.tok_sigma or a.tok_sigma_pix,", "    assert True,"),
    ("--tok-sigma-pix takes values other than 0 and 1", "\"--tok-sigma-pix\", type=int, choices=(0, 1), default=1,", "\"--tok-sigma-pix\", type=int, default=1,"),
    ("the scale's share at a bound counts the low side only (sigma chain)", "bhit=lo_share + hi_share", "bhit=lo_share"),
    ("the scale statistics count the tokens that are not kept (sigma chain)", "keep = out[\"valid\"] & (out[\"types\"].float().softmax(-1)[..., 0] < 0.5)\n        raw", "keep = out[\"valid\"]\n        raw"),
    ("the sigma-pinned kill is off", "    if len(bh) >= BHIT_FROM and", "    if False and"),
    ("the sigma-pinned kill acts before step 500", "BHIT_FROM, BHIT_MAX = 500, 0.5", "BHIT_FROM, BHIT_MAX = 0, 0.5"),
    ("the sigma-pinned kill reads the whole curve", "_mean(bh[-WIN:]) > BHIT_MAX", "_mean(bh) > BHIT_MAX"),
    ("a skipped step leaves no NaN in bhit (sigma chain)", "                m.rec.setdefault(\"bhit\", []).append(float(\"nan\"))\n", "                pass\n"),
    ("the share at a bound of a step is not recorded (sigma chain)", "            m.rec.setdefault(\"bhit\", []).append(stats[\"bhit\"])\n", "            pass\n"),
    ("--fuse, --nll or --anchor-weight without --tok-sigma is accepted", "    assert a.tok_sigma or not (a.fuse or a.nll or a.anchor_weight),", "    assert True,"),
    ("--nll without a curve loss is accepted", "    assert not a.nll or a.curve_weight > 0,", "    assert True,"),
    ("a fusion window of 0, a threshold of 1 or no round is accepted", "    assert a.fuse_window > 0 and 0 < a.fuse_thr < 1 and a.fuse_rounds >= 1,", "    assert True,"),
    ("a fusion threshold of 0 is accepted (every pair passes the link gate)", "0 < a.fuse_thr < 1", "0 <= a.fuse_thr < 1"),
    ("a negative beta or anchor weight is accepted", "    assert a.nll_beta >= 0 and a.anchor_weight >= 0,", "    assert True,"),
    ("the recipe lacks the sigma chain's keys", ",\n          \"tok_sigma\", \"fuse\", \"fuse_window\", \"fuse_thr\", \"fuse_rounds\", \"nll\", \"nll_beta\", \"anchor_weight\", \"tok_sigma_pix\")", ")"),
    ("the recipe lacks tok_sigma_pix: a resume with another value is not refused", ", \"tok_sigma_pix\")", ")"),
    ("a config of before the sigma chain does not resume", "nll=0, nll_beta=0.5, anchor_weight=0.0, tok_sigma_pix=1)", "nll=0, nll_beta=0.25, anchor_weight=0.0, tok_sigma_pix=1)"),
    ("a config of before --tok-sigma-pix does not resume", "anchor_weight=0.0, tok_sigma_pix=1)", "anchor_weight=0.0, tok_sigma_pix=0)"),
    ("the lateral node position loss does not reach the loss (D172)", "LQG.node_loss(no, b[\"targets\"], pos=node_pos) if node_pos else", "LQG.node_loss(no, b[\"targets\"]) if node_pos else"),
    ("the fork loss does not reach the loss (E437)","base = JKT.make_loss(run, none_weight=args[\"none_weight\"], fork=fork)", "base = JKT.make_loss(run, none_weight=args[\"none_weight\"])"),
    ("the close-token step does not reach the trained network", "nms=args.get(\"token_nms\"), out_snap", "nms=None, out_snap"),
    ("the output snap is not kept in the model", "output_snap=QS.PRESETS[a.output_snap] if a.output_snap else None", "output_snap=None"),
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


def curve_batch(w):
    """the batch B of the toy world with each item's GT centre line (`lines`: the straight line through its two GT nodes), as the curve loss and the token anchor read them"""
    import numpy as np
    citems = []
    for it in w["items"][2:]:
        p = np.asarray(it["table"]["pos"], float)
        d = (p[-1] - p[0]) / max(np.linalg.norm(p[-1] - p[0]), 1e-9)
        citems.append(dict(it, g05=np.linspace(p[0], p[-1], 40).astype(np.float32), t05=np.tile(d, (40, 1)).astype(np.float32)))
    return LLD.collate(citems)


def cli(w, name, train_nodes, live=1, steps=2, extra=()):
    return ["--name", name, "--seed", "0", "--head-run", "h", "--b-run", w["b_dir"], "--train-nodes", str(train_nodes), "--live-inputs", str(live), "--steps", str(steps), "--bs", "2", "--workers", "0"] + list(extra)


class Built:
    """inside the block `T.batches` hands out `batches` and `T.build` records the Joint it builds"""

    def __init__(self, T, batches):
        self.T, self.batches, self.joints, self.kw = T, batches, [], []              # kw: the keyword arguments of every `batches` call (what the loader was asked for)

    def __enter__(self):
        self.old = self.T.batches, self.T.build
        self.T.batches = lambda *a, **k: (self.kw.append(k), self.batches)[1]

        def build(args, runs):
            j, ba = self.old[1](args, runs)
            self.joints.append(j)
            return j, ba
        self.T.build = build
        return self

    def __exit__(self, *a):
        self.T.batches, self.T.build = self.old


def direct(T, w, tmp, train_nodes, live=1, steps=1, head="h", extra=()):
    """the Joint, the loss of one step and the hook of an arm, built as `train` builds them (no fit); --steps 1: step 1 is the last, a logged and (s4) a share step"""
    args = T.resolve(T.parse_args(cli(w, "d", train_nodes, live, steps=steps, extra=["--head-run", head] + list(extra))), tmp)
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
    rec = lambda b, h=None, ov=(): dict(b=list(b), h=list(h if h is not None else [1.0] * len(b)), overflow=list(ov), cov=[], nact=[])  # noqa: E731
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
    assert T.COV_DROP == 0.95 and T.NACT_RISE == 1.25
    # the sigma chain: the kill `sigma pinned` (a scale at a bound for more than half of the kept tokens: the mean of `bhit` over the last 200 steps, from step 500; NaN left out; a record without `bhit` never)
    pin = lambda bh: dict(rec([1.0] * len(bh)), bhit=list(bh))  # noqa: E731
    for br in (True, False):
        assert says(T.verdict(pin([0.6] * 500), br), "sigma pinned") and T.verdict(pin([0.6] * 499), br) is None and T.verdict(pin([0.4] * 600), br) is None, "pinned: above 0.5 from step 500"
        assert says(T.verdict(pin([0.0] * 300 + [0.6] * 200), br), "sigma pinned") and T.verdict(pin([0.6] * 300 + [0.0] * 200), br) is None, "pinned: the last 200 steps, not the whole curve"
        assert says(T.verdict(pin([0.9] * 400 + [nan] + [0.9] * 199), br), "sigma pinned"), "pinned: a skipped step is left out"
        assert T.verdict(rec([1.0] * 600), br) is None, "pinned: a run without a token scale has no record of it"
    assert T.BHIT_FROM == 500 and T.BHIT_MAX == 0.5 and T.BHIT_BANDS == (1.1, 0.97)
    # the scale's numbers of a step on the KEPT tokens (valid, p_none < 0.5): 6 tokens, the last invalid, the fifth called none
    btok = torch.tensor([[0.1, 0.105, 0.3, 3.95, 4.0, 0.1]])
    types = torch.zeros(1, 6, 7)
    types[0, 4, 0] = 9.0
    st = T.sigma_stats(dict(btok=btok, types=types, valid=torch.tensor([[True] * 5 + [False]])), dict(parent=torch.tensor([[1, -1, -1, -1, 1, 1]])))
    assert all(abs(st[k] - v) < 1e-6 for k, v in dict(btok_mean=(0.1 + 0.105 + 0.3 + 3.95) / 4, btok_lo=0.5, btok_hi=0.25, bhit=0.75, fuse_share=0.25).items()), st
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
              b_state_from=lambda v: "bst", b_state_sha256=lambda v: "0" * 64, train_pyr=lambda v: 1 - v, pyr_lr_mult=lambda v: v * 2,
              token_nms=lambda v: {"along": 1.0}, output_snap=lambda v: {"chord": 0.0},
              deliver_nms=lambda v: {"along": 1.0}, fork_loss=lambda v: "all", node_pos=lambda v: "lateral", assign_map=lambda v: 1 - v,
              curve_weight=lambda v: v + 1.0, assign_level=lambda v: "link", assign_detach=lambda v: 1 - v,
              ctx=lambda v: "attn", ctx_rounds=lambda v: v + 1, road_weight=lambda v: (v or 0.0) + 1.0, ctx_lr_mult=lambda v: (v or 1.0) * 2, ctx_init=lambda v: "ci",
              ctx_init_sha256=lambda v: "0" * 64, road_signature=lambda v: "other-r9",                       # D200: the sketch's context
              gt_splits=lambda v: "parting", gt_table=lambda v: "refined",
              tok_sigma=lambda v: 1 - v, fuse=lambda v: 1 - v, fuse_window=lambda v: v + 1.0, fuse_thr=lambda v: v + 0.1, fuse_rounds=lambda v: v + 1, nll=lambda v: 1 - v, nll_beta=lambda v: v + 0.25,
              anchor_weight=lambda v: v + 0.5, tok_sigma_pix=lambda v: 1 - v)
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
    # the close-token step in the training and the output snap through two steps: the step runs in the forward, finite losses, the model keeps the
    # settings (`from_checkpoint` builds them). The toy's tokens lie about 1.9 m apart, so the step takes none here (its effect: test_lane_net)
    from lane_center.net.model import qsnap as QS
    from lane_center.net.model import qthin as QTH
    calls, real_nms = [], QTH.soft_nms
    QTH.soft_nms = lambda tk, cfg: calls.append(1) or real_nms(tk, cfg)
    try:
        with Built(T, [w["B"]]):
            T.train(T.parse_args(cli(w, "st4", 1, steps=2, extra=["--token-nms", "dir14", "--output-snap", "map"])), runs=tmp, ckpt_every=500)
    finally:
        QTH.soft_nms = real_nms
    m4 = torch.load(os.path.join(tmp, "st4", "model.pt"), weights_only=False)
    assert len(calls) >= 2, ("the network runs the close-token step", calls)
    assert all(math.isfinite(x) for x in m4["rec"]["h"]), m4["rec"]["h"]
    net = LN.LaneNet.from_checkpoint(os.path.join(tmp, "st4", "model.pt"))[0]
    assert net.nms == QTH.PRESETS["dir14"] and net.out_snap == QS.PRESETS["map"], "the model keeps the steps"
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
    # D184: --assign-detach 1: the model keeps the option, its head cuts the assignment's inputs from their graph (test_lane_net) and the step hook clips
    # the map modules apart from the head; without --assign-map it is refused
    refuses(lambda: T.parse_args(cli(w, "ad0", 1, extra=["--assign-detach", "1"])), "needs --assign-map 1")
    seen_a[:] = []
    T.LJ.assign_nll = lambda P, tgt, dust, wl: (seen_a.append(tuple(P.shape)) or (P.sum() * 0.0 + 7.0), 0.5)
    try:
        with Built(T, [LLD.collate(mitems)]):
            T.train(T.parse_args(cli(w, "ad", 1, steps=2, extra=["--assign-map", "1", "--assign-detach", "1"])), runs=tmp, ckpt_every=500)
    finally:
        T.LJ.assign_nll = real_nll
    assert len(seen_a) == 2 and torch.load(os.path.join(tmp, "ad", "model.pt"), weights_only=False)["args"]["assign_detach"] == 1, seen_a
    j1, _ = T.build(T.resolve(T.parse_args(cli(w, "ad1", 1, extra=["--assign-map", "1", "--assign-detach", "1"])), tmp), tmp)
    h1, h0 = T.StepHook(None, j1), T.StepHook(None, j0)
    mine = {id(p) for n, p in j1.head.named_parameters() if n.startswith(("amap_enc.", "amap_asg."))}
    assert j1.head.amap_detach and not j0.head.amap_detach and mine and {id(p) for p in h1.maps} == mine and not mine & {id(p) for p in h1.heads}
    assert not h0.maps and len(h0.heads) == len(list(j0.head.parameters()))
    # ... and with the detached assignment the head and B' train bit for bit as without it (two steps, the real assignment loss on the same batch)
    for name, extra in (("pa0", []), ("pa1", ["--assign-map", "1", "--assign-detach", "1"])):
        with Built(T, [LLD.collate(mitems)]):
            T.train(T.parse_args(cli(w, name, 1, steps=2, extra=extra)), runs=tmp, ckpt_every=500)
    p0, p1 = (torch.load(os.path.join(tmp, n, "model.pt"), weights_only=False) for n in ("pa0", "pa1"))
    for k in ("state", "b_state"):
        assert all(torch.equal(v, p1[k][x]) for x, v in p0[k].items()), f"the detached assignment changes the training of the {k}"
    assert {x.split(".")[0] for x in set(p1["state"]) - set(p0["state"])} == {"amap_enc", "amap_asg"}
    last = [json.loads(x) for x in open(os.path.join(tmp, "pa1", "log.jsonl"))][-1]
    assert math.isfinite(last["asg"]) and last["asg"] > 0, ("the assignment was trained", last["asg"])
    # D177: --curve-weight W with --node-pos none: the items carry their GT centre lines, the curve loss runs in every step on the live tokens (a stub of
    # exactly 5 that carries the graph of the positions: its share of the step's loss is read from the log), B''s node loss has no position term
    cb = curve_batch(w)
    assert len(cb["lines"]) == 2 and cb["lines"][0][0].shape == (40, 2)
    seen_c, seen_pos, real_cl = [], [], T.LCV.curve_loss
    T.LCV.curve_loss = lambda out, pos, dirv, lines, sigma=None: (seen_c.append((tuple(pos.shape), pos.requires_grad, len(lines), sigma)) or (pos.sum() * 0.0 + 5.0, dict(curve=5.0)))
    T.LQG.node_loss = lambda no, tg, **k: seen_pos.append(k.get("pos", "l1")) or real_nl(no, tg, **k)
    try:
        with Built(T, [cb]):
            T.train(T.parse_args(cli(w, "cv", 1, steps=2, extra=["--curve-weight", "2", "--node-pos", "none"])), runs=tmp, ckpt_every=500)
    finally:
        T.LCV.curve_loss, T.LQG.node_loss = real_cl, real_nl
    assert seen_pos == ["none", "none"] and len(seen_c) == 2 and seen_c[0] == ((2, KT, 2), True, 2, None), (seen_pos, seen_c)      # (sigma None: the distance of D182)
    mc = torch.load(os.path.join(tmp, "cv", "model.pt"), weights_only=False)
    last = [json.loads(x) for x in open(os.path.join(tmp, "cv", "log.jsonl"))][-1]
    want = sum(mc["rec"]["h"]) / 2 + mc["args"]["b_weight"] * sum(mc["rec"]["b"]) / 2 + 2 * 5.0
    assert abs(last["total"] - want) < 1e-2 and last["curve"] == 5.0 and mc["args"]["curve_weight"] == 2.0, ("every step's loss holds the curve loss at its weight", last["total"], want)
    assert last["b_off"] == 0.0, last["b_off"]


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


def sigma_chain(T, w, tmp):
    """the sigma chain through the trainer (PLAN_sigma_chain.md 6.4): the eight options and their refusals; `resolve` derives `sigma_pix` from B''s args and `--tok-sigma-pix` (0: the head of a B' without the pixel scale on a B' with it); `build` gives the network its chain and the head
    its new tensors at their start (the head run holds none); the start of a chain run (a zero scale head, fusion on) has the loss of the run without it, bit for bit; with the scale head engaged the curve
    loss receives the FUSED positions, the fused scales, the head's common scale and the beta (the labels, nn_min and the anchor read the unfused tokens), the loss is the sum of its parts at their weights, the
    anchor term alone gives no position a gradient and the scale head one, its weights carry none; the numbers of the step are logged, a skipped step records NaN, an old record resumes; the kills `sigma
    pinned` and a non-finite anchor; a run through `train` ends with a model.pt that rebuilds the chain, asks the loader for the lines (also with the anchor alone) and resumes bit for bit"""
    import torch
    cb = curve_batch(w)
    CH = ["--tok-sigma", "1", "--fuse", "1", "--fuse-window", "3.0", "--fuse-thr", "0.05", "--fuse-rounds", "2", "--curve-weight", "1.0", "--nll", "1", "--nll-beta", "0.25", "--anchor-weight", "0.3"]
    keys = ("tok_sigma", "fuse", "fuse_window", "fuse_thr", "fuse_rounds", "nll", "nll_beta", "anchor_weight")
    a, d = T.parse_args(cli(w, "x", 1, extra=CH)), T.parse_args(cli(w, "x", 1))
    assert tuple(getattr(a, k) for k in keys) == (1, 1, 3.0, 0.05, 2, 1, 0.25, 0.3) and tuple(getattr(d, k) for k in keys) == (0, 0, 3.0, 0.3, 1, 0, 0.5, 0.0), "the options and their defaults (off)"
    assert a.tok_sigma_pix == d.tok_sigma_pix == 1 and T.parse_args(cli(w, "x", 1, extra=["--tok-sigma", "1", "--tok-sigma-pix", "0"])).tok_sigma_pix == 0, "--tok-sigma-pix: default 1, 0 given"
    try:
        T.parse_args(cli(w, "x", 1, extra=["--tok-sigma", "1", "--tok-sigma-pix", "2"]))
    except SystemExit as e:                                                              # argparse's refusal of a value outside its choices
        assert e.code == 2, e
    else:
        raise AssertionError("--tok-sigma-pix 2 is accepted")
    for extra, text in ((["--tok-sigma-pix", "0"], "needs --tok-sigma 1"), (["--fuse", "1"], "need --tok-sigma 1"), (["--nll", "1", "--curve-weight", "1"], "need --tok-sigma 1"), (["--anchor-weight", "0.3"], "need --tok-sigma 1"),
                        (["--tok-sigma", "1", "--nll", "1"], "--curve-weight > 0"), (["--tok-sigma", "1", "--fuse", "1", "--fuse-window", "0"], "--fuse-window"),
                        (["--tok-sigma", "1", "--fuse", "1", "--fuse-thr", "1"], "--fuse-window"), (["--tok-sigma", "1", "--fuse", "1", "--fuse-rounds", "0"], "--fuse-window"),
                        (["--tok-sigma", "1", "--fuse", "1", "--fuse-thr", "0"], "in (0, 1)"), (["--tok-sigma", "1", "--fuse", "1", "--fuse-thr", "-0.1"], "in (0, 1)"),
                        (["--tok-sigma", "1", "--fuse", "1", "--fuse-window", "-1"], "--fuse-window"),
                        (["--tok-sigma", "1", "--nll-beta", "-1"], "not negative"), (["--tok-sigma", "1", "--anchor-weight", "-1"], "not negative")):
        refuses(lambda: T.parse_args(cli(w, "x", 1, extra=extra)), text)
    # resolve and build
    assert T.resolve(a, tmp)["sigma_pix"] == 0 and "sigma_pix" not in T.resolve(d, tmp)
    os.makedirs(os.path.join(tmp, "bpix"))
    ck_b = torch.load(os.path.join(w["b_dir"], "model.pt"), weights_only=False)
    from lane_center.net.model import qgraph as QG
    pb = QG.QGraph(width=16, soft_nms=SOFT, pix_sigma=True)                              # the toy B' with the pyramid's pixel scale conv (a stage-0 file of `pix_sigma 1`: its weights, the conv at its start)
    got = pb.load_state_dict(ck_b["state"], strict=False)
    assert sorted(got.missing_keys) == ["pyr.logb1.bias", "pyr.logb1.weight"] and not got.unexpected_keys, got
    torch.save(dict(state=pb.state_dict(), args=dict(ck_b["args"], pix_sigma=1)), os.path.join(tmp, "bpix", "model.pt"))
    PIXB = ["--b-run", os.path.join(tmp, "bpix")]
    assert T.resolve(T.parse_args(cli(w, "x", 1, extra=CH + PIXB)), tmp)["sigma_pix"] == 1, "B''s pyramid with a pixel scale makes the head read it"
    assert T.resolve(T.parse_args(cli(w, "x", 1, extra=CH + PIXB + ["--tok-sigma-pix", "0"])), tmp)["sigma_pix"] == 0, "--tok-sigma-pix 0: the head does not read the pixel scale of a pyramid that has one"
    joint, lf, _, _, args = direct(T, w, tmp, 1, 1, extra=CH)
    h0 = torch.load(os.path.join(tmp, "h", "model.pt"), weights_only=False)["state"]
    hs = joint.head.state_dict()
    assert joint.chain == dict(window=3.0, thr=0.05, rounds=2) and joint.head.sigma == 1 and args["sigma_pix"] == 0 and sorted(set(hs) - set(h0)) == ["sigma_common", "sigma_head.bias", "sigma_head.weight"]
    assert all(torch.equal(hs[k], h0[k]) for k in h0) and not hs["sigma_head.weight"].any() and abs(hs["sigma_head.bias"].item() - QF.raw_of(QF.SIG_INIT)) < 1e-6 and abs(hs["sigma_common"].exp().item() - QF.COMMON_INIT) < 1e-7
    assert direct(T, w, tmp, 1, 1)[0].chain is None and direct(T, w, tmp, 1, 1, extra=["--tok-sigma", "1"])[0].chain is None and direct(T, w, tmp, 1, 1)[0].head.sigma == 0
    # the start of a chain run is the run without the chain: the loss, bit for bit (a zero scale head; fusion on: equal scales, nobody has a parent)
    j0, f0, *_ = direct(T, w, tmp, 1, 1, extra=["--curve-weight", "1.0"])
    l0, i0 = f0(j0, cb)
    same = ("head", "b_loss", "curve", "curve_lat", "curve_links", "nn_min", "gt_cov", "pair_cov", "n_valid")
    for extra in (["--tok-sigma", "1", "--curve-weight", "1.0"], ["--tok-sigma", "1", "--fuse", "1", "--fuse-thr", "0.05", "--fuse-rounds", "2", "--curve-weight", "1.0"]):
        j1, f1, *_ = direct(T, w, tmp, 1, 1, extra=extra)
        l1, i1 = f1(j1, cb)
        assert torch.equal(l0, l1) and all(i0[k] == i1[k] for k in same) and set(i1) - set(i0) == {"btok_mean", "btok_lo", "btok_hi", "bhit", "fuse_share"}, f"{extra}: the start is not the champion's loss"
        assert abs(i1["btok_mean"] - 0.3) < 1e-6 and i1["fuse_share"] == 0.0 and i1["bhit"] == 0.0 and j1.rec.get("bhit") == [0.0]
    # --tok-sigma-pix on a B' WITH the pixel scale: 0 = the head of a B' without it (sigma 1, 65 parameters, no pixel input: the pyramid's logb1 is not looked up, the start loss is the champion's), 1 = the head that reads it (sigma 2, 66)
    pix = {}
    for flag in (0, 1):
        jx, fx, _, _, ax = direct(T, w, tmp, 1, 1, extra=["--tok-sigma", "1", "--curve-weight", "1.0"] + PIXB + ["--tok-sigma-pix", str(flag)])
        tx, seen = jx.tokens, []
        jx.tokens = lambda x, *a_, tx=tx, seen=seen, **k: seen.append(tx(x, *a_, **k)) or seen[-1]
        lx, ix = fx(jx, cb)
        pix[flag] = (jx, ax, seen[0][1])
        assert torch.equal(lx, l0) and all(ix[k] == i0[k] for k in same), f"--tok-sigma-pix {flag}: the start is not the champion's loss"
    (j_0, a_0, tk_0), (j_1, a_1, tk_1) = pix[0], pix[1]
    assert j_0.b.pyr.logb1 is not None and a_0["sigma_pix"] == 0 and j_0.head.sigma == 1 and "logb_pix" not in tk_0 and a_1["sigma_pix"] == 1 and j_1.head.sigma == 2 and "logb_pix" in tk_1
    hp = j_0.head.state_dict()
    assert set(hp) == set(hs) and all(hp[k].shape == hs[k].shape for k in hs) and sorted(set(hp) - set(h0)) == ["sigma_common", "sigma_head.bias", "sigma_head.weight"], "the head of --tok-sigma-pix 0 is the head of a B' without the pixel scale"
    assert [sum(p.numel() for p in j.head.sigma_head.parameters()) for j in (j_0, j_1)] == [65, 66], "the pixel scale is one more input of the scale head"
    # the engaged chain: spies on the fusion, the tokens, the labels, the curve loss and the anchor
    real = dict(curve=T.LCV.curve_loss, anchor=T.LCV.anchor_loss)
    saw = dict(fused=[], tokens=[], labelled=[], curve=[], anchor=[])

    def spied(extra, body, engage=True):
        joint, lf, *_ = direct(T, w, tmp, 1, 1, extra=extra)
        if engage:                                                               # a scale head that gives the tokens different scales (else nobody has a parent)
            with torch.no_grad():
                joint.head.sigma_head.weight.copy_(0.5 * torch.randn(1, 64, generator=torch.Generator().manual_seed(4)))
        for k in saw:
            del saw[k][:]
        f, t, lb = joint.fused, joint.tokens, joint.labelled
        joint.fused = lambda tk, out: saw["fused"].append((tk, out, f(tk, out))) or saw["fused"][-1][2]
        joint.tokens = lambda x, *a, **k: saw["tokens"].append(t(x, *a, **k)) or saw["tokens"][-1]
        joint.labelled = lambda tk, *a, **k: saw["labelled"].append(tk) or lb(tk, *a, **k)
        T.LCV.curve_loss = lambda out, pos, dirv, lines, **k: saw["curve"].append((pos, dirv, k)) or real["curve"](out, pos, dirv, lines, **k)
        T.LCV.anchor_loss = lambda *a: saw["anchor"].append((a, real["anchor"](*a))) or saw["anchor"][-1][1]
        try:
            return body(joint, lf)
        finally:
            T.LCV.curve_loss, T.LCV.anchor_loss = real["curve"], real["anchor"]

    def full(joint, lf):
        loss, info = lf(joint, cb)
        tk0, (tk_f, out_f, fz) = saw["tokens"][0][1], saw["fused"][0]
        assert tk_f is tk0 and int((fz["parent"] >= 0).sum()) > 0 and float((fz["pos"] - tk0["pos"]).abs().max()) > 1e-4, "the toy's fusion moves nothing"
        pos_c, dirv_c, k = saw["curve"][0]
        sg = k["sigma"] or {}
        assert pos_c is fz["pos"] and dirv_c is tk0["dirv"] and sg.get("b") is fz["b"] and sg.get("common") is out_f["bcommon"] and sg.get("beta") == 0.25, "the curve loss reads the fused positions and scales"
        assert saw["labelled"][0] is tk0 and info["nn_min"] == T.nn_min(tk0["pos"], tk0["valid"]), "the labels and nn_min read the unfused tokens"
        (ba, pa, da, wa, la, ea), (loss_n, info_n) = saw["anchor"][0]
        pn = out_f["types"].float().softmax(-1)[..., 0]
        assert ba is out_f["btok"] and pa is tk0["pos"] and da is tk0["dirv"] and la is cb["lines"] and ea == 0.25 and not wa.requires_grad and torch.equal(wa, out_f["valid"].float() * (1 - pn.detach())), "the anchor's inputs"
        for k in ("anchor", "anchor_z", "curve_nll", "curve_b", "curve_z", "btok_mean", "bhit", "fuse_share"):
            assert k in info and math.isfinite(info[k]), (k, info)
        assert info["fuse_share"] > 0 and abs(float(loss) - (info["head"] + info["b_loss"] + info["curve"] + 0.3 * info["anchor"])) < 1e-5 * float(loss), "the loss is the head's + B''s + the curve + 0.3 x the anchor"
        g_typ = torch.autograd.grad(loss_n, out_f["types"], retain_graph=True, allow_unused=True)[0]
        assert g_typ is None or not bool(g_typ.ne(0).any()), "the anchor's weights (1 - p_none) carry a gradient"
        assert float(torch.autograd.grad(loss_n, joint.head.sigma_head.weight, retain_graph=True)[0].abs().sum()) > 0, "the anchor does not train the scale head"
        loss.backward()
        assert float(joint.head.sigma_head.weight.grad.abs().sum()) > 0 and all(bool(torch.isfinite(p.grad).all()) for p in joint.head.parameters() if p.grad is not None), "the step's gradients"
        return info
    spied(CH, full)

    def at_start(joint, lf):                                                     # the anchor alone at the start (a zero scale head): no gradient on a position, none on the none weights, a gradient on the scale head
        lf(joint, cb)
        tk0, out_f = saw["tokens"][0][1], saw["fused"][0][1]
        loss_n = saw["anchor"][0][1][0]
        g_pos = torch.autograd.grad(loss_n, tk0["pos"], retain_graph=True, allow_unused=True)[0]
        assert g_pos is None or not bool(g_pos.ne(0).any()), "the anchor gives a node position a gradient"
        assert all(float(torch.autograd.grad(loss_n, p, retain_graph=True)[0].abs().sum()) > 0 for p in (joint.head.sigma_head.weight, joint.head.sigma_head.bias)), "the anchor does not train the scale head"
        assert abs(float(loss_n) - saw["anchor"][0][1][1]["anchor"]) < 1e-6 * max(1.0, abs(float(loss_n))), "the anchor's own info is its loss"
    spied(CH, at_start, engage=False)

    def no_nll(joint, lf):                                                       # the fusion without the NLL: the D182 distance on the fused positions
        lf(joint, cb)
        pos_c, _, k = saw["curve"][0]
        assert pos_c is saw["fused"][0][2]["pos"] and k["sigma"] is None and not saw["anchor"] and int((saw["fused"][0][2]["parent"] >= 0).sum()) > 0, "fuse without nll"
    spied(["--tok-sigma", "1", "--fuse", "1", "--fuse-thr", "0.05", "--curve-weight", "1.0"], no_nll)
    # a skipped step records NaN in bhit, an old record (no bhit) resumes, the share at a bound drives the kill
    pmax, LC.PMAX = LC.PMAX, 0
    try:
        jo, fo, *_ = direct(T, w, tmp, 0, 1, extra=CH)
        fo(jo, cb)
        bh = jo.rec.get("bhit", [])
        assert jo.rec["overflow"] == [1] and len(bh) == 1 and math.isnan(bh[0]), jo.rec
    finally:
        LC.PMAX = pmax
    jr, fr, *_ = direct(T, w, tmp, 0, 1, extra=CH)
    jr.set_extra_state(dict(b=[], h=[], overflow=[], cov=[], nact=[]))
    fr(jr, cb)
    assert len(jr.rec.get("bhit", [])) == 1 and jr.get_extra_state().get("bhit") == jr.rec["bhit"] and "bhit" not in direct(T, w, tmp, 0, 1)[0].get_extra_state(), "bhit: an old record resumes; a run without a scale records none"
    for bhit, why in ((0.9, "sigma pinned"), (0.2, None)):
        jp, fp, *_ = direct(T, w, tmp, 0, 1, extra=CH)
        jp.rec = dict(b=[1.0] * 599, h=[1.0] * 599, overflow=[], cov=[], nact=[], bhit=[bhit] * 599)
        if why:
            kills(lambda: fp(jp, cb), why)
        else:
            fp(jp, cb)
    ja, fa, *_ = direct(T, w, tmp, 0, 1, extra=CH)
    T.LCV.anchor_loss = lambda *a: (torch.tensor(float("nan")), {})
    try:
        kills(lambda: fa(ja, cb), "token anchor is not finite")
    finally:
        T.LCV.anchor_loss = real["anchor"]
    # through `train`: the chain run ends with a model.pt that rebuilds the chain; the loader is asked for the lines (the anchor alone does too, a plain run does not)
    with Built(T, [cb]) as bt:
        T.train(T.parse_args(cli(w, "sg", 1, extra=CH)), runs=tmp, ckpt_every=500)
        T.train(T.parse_args(cli(w, "sgp", 1, extra=["--tok-sigma", "1", "--anchor-weight", "0.3"])), runs=tmp, ckpt_every=500)
        T.train(T.parse_args(cli(w, "sgx", 1)), runs=tmp, ckpt_every=500)
    assert [k.get("lines") for k in bt.kw] == [True, True, None], bt.kw
    mp = torch.load(os.path.join(tmp, "sg", "model.pt"), weights_only=False)
    assert tuple(mp["args"][k] for k in keys) == (1, 1, 3.0, 0.05, 2, 1, 0.25, 0.3) and mp["args"]["sigma_pix"] == 0 and len(mp["rec"].get("bhit", [])) == 2 and all(math.isfinite(x) for x in mp["rec"]["bhit"]), mp["rec"]
    assert "bhit" not in torch.load(os.path.join(tmp, "sgx", "model.pt"), weights_only=False)["rec"] and not set(keys) - set(json.load(open(os.path.join(tmp, "sgx", "config.json")))["args"]), "a plain run records no bhit"
    net = LN.LaneNet.from_checkpoint(os.path.join(tmp, "sg", "model.pt"))[0]
    assert net.chain == dict(window=3.0, thr=0.05, rounds=2) and net.head.sigma == 1 and bool(mp["state"]["sigma_head.weight"].any()), "the scale head trained"
    last = [json.loads(x) for x in open(os.path.join(tmp, "sg", "log.jsonl"))][-1]
    for k in ("btok_mean", "btok_lo", "btok_hi", "bhit", "fuse_share", "anchor", "anchor_z", "curve_nll", "curve_b", "curve_z"):
        assert k in last and math.isfinite(last[k]), (k, last)
    tx = open(os.path.join(tmp, "sg", "train.log"), encoding="utf-8").read()
    assert "the sigma chain" in tx and "window 3.0 m" in tx and "Laplace NLL (beta 0.25)" in tx and "0.3 x the token anchor" in tx, tx[-1500:]
    cfg = json.load(open(os.path.join(tmp, "sg", "config.json")))["args"]
    T.check_start(cfg, os.path.join(tmp, "sg"))
    refuses(lambda: T.check_start(dict(cfg, fuse_window=2.5), os.path.join(tmp, "sg")), "of another run")
    # a crash at step 3 and the resume = the straight run, bit for bit, the record of the scale's share included
    with Built(T, [cb]):
        T.train(T.parse_args(cli(w, "sgs", 1, steps=4, extra=CH)), runs=tmp, ckpt_every=2)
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
                T.train(T.parse_args(cli(w, "sgr", 1, steps=4, extra=CH)), runs=tmp, ckpt_every=2)
                raise AssertionError("the run was not killed")
            except RuntimeError as e:
                assert "killed" in str(e), e
            T.make_loss = real_make
            T.train(T.parse_args(cli(w, "sgr", 1, steps=4, extra=CH)), runs=tmp, ckpt_every=2)
        finally:
            T.make_loss = real_make
    s_, r_ = (torch.load(os.path.join(tmp, n_, "model.pt"), weights_only=False) for n_ in ("sgs", "sgr"))
    for k in ("state", "b_state"):
        assert all(torch.equal(s_[k][x], r_[k][x]) for x in s_[k]), f"the resumed chain run is not the straight run ({k})"
    assert s_["rec"] == r_["rec"] and len(s_["rec"].get("bhit", [])) == 4, (s_["rec"], r_["rec"])
    print(f"sigma chain through jlive_train: the options and refusals, sigma_pix from B''s args and --tok-sigma-pix (0 = the head of a B' without the pixel scale), the new head tensors fresh, the start = the champion's loss bit for bit, the curve loss on the fused positions with the fused scales "
          f"(unfused labels / nn_min / anchor), the anchor trains the scale only, the share at a bound logged and killed, a skipped step NaN, an old record resumes, model.pt rebuilds the chain, resume = straight", flush=True)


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
        sigma_chain(T, w, tmp)                                                              # before the long parts: the mutants of the chain die here
        runs(T, w, tmp)
        pyr_arms(T, w, tmp)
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


def one(args):
    """the selftest of the copy of jlive_train.py with `a` replaced by `b` (a = None: the unmutated copy) in a child -> (name, result)"""
    k, (name, a, b), src, tmp = args
    if a is not None and src.count(a) != 1:
        return name, f"NOT APPLIED ({src.count(a)} matches)"
    p = os.path.join(tmp, f"m{k}.py")
    with open(p, "w", encoding="utf-8") as fh:
        fh.write(src if a is None else src.replace(a, b))
    r = subprocess.run([sys.executable, "-P", "-m", "lane_center.net.tests.test_jlive_train", "one", p], capture_output=True, text=True, env=ENV)
    tail = ((r.stderr or r.stdout).strip().splitlines() or ["no output"])[-1][:150]
    return name, "SURVIVED" if r.returncode == 0 else ("killed" if tail.startswith(("AssertionError", "Kill", "jlive_train_under_test.Kill")) else "CRASHED: " + tail)


def run_mutants(workers=4):
    left = []
    with tempfile.TemporaryDirectory(dir=BP.SCRATCH) as tmp, cf.ThreadPoolExecutor(workers) as ex:
        src = open(TRAIN, encoding="utf-8").read()
        results = ex.map(one, [("same", ("the unmutated copy", None, None), src, tmp)] + [(k, m, src, tmp) for k, m in enumerate(MUTANTS)])
        name, res = next(results)
        if res != "SURVIVED":
            ex.shutdown(cancel_futures=True)                                                 # the mutants not started yet are not run
            raise AssertionError(f"{name}: {res}: the launcher, not a mutant, makes the child fail")
        for name, res in results:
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
        left = MU.unless_passed("test_jlive_train", len(MUTANTS), run_mutants)
        assert not left, f"mutants survived or crashed: {left}"
    print("test_jlive_train ok")
