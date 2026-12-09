"""Tests of the S4 joint trainer (`train/jlive_train.py`, E372) on the CPU: a toy `QGraph` as B' (a run folder with its model.pt, as the selftest of test_lane_net.py builds it), a small `JTokenHead` past the key-weight switch as the champion, frames whose GT tables are
made of the toy's own tokens, K 64; no cache, no GPU.

    python -P -m lane_center.net.tests.test_jlive_train            # the selftest, the real-data check (the E365 cache; skipped with the reason when it is missing), then the hand mutants of jlive_train.py, four children at a time with
                                                                   # one thread each (a shared box): each must make the selftest fail; left out when the same sources killed them all before (`mutant.unless_passed`, MUTANTS_FRESH=1 runs them)
    python -P -m lane_center.net.tests.test_jlive_train selftests  # the selftest and the real-data check only

The rules by hand (the kill rules on records, AdamW's step against torch's, the shares on a known case); one step by hand in each arm (the loss as defined); 2-step runs through `train` in each arm (what moves and what does not, the per-group clip between two spy hooks,
the logged numbers, the frames, model.pt read back, the export check); every kill; a step skipped by LabelOverflow = the run without it; the resume bit for bit and flagged, the roll-back flagged, every recipe key refused at a resume.
The options of E456 (`e456`, all off by default): the random head, the optimiser's groups, the curve ramp, the card's arm and its resume, and the default path against RECORDED numbers (W3).
The options of E457 (`e457`, all off by default; a toy E271 head and B' of the toy's width): the CLI's refusals, B' at the start (the E271 pyramid, the seeded rest), the loss of one seeded batch = the sum of the parts' losses (the stages' own functions), the ramp, the shield
(exactly 0 on the pyramid from the head's loss), the first-step checks that wait for a valid token, the kill rules, the gate, a run through `train` with its start file, model.pt accepted by the evaluation's `check_b`, the recipe and the resume; `real_check`: the live loader's pixel targets = QData's.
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
# W3 (E456): the default path of stage 2 against RECORDED numbers, recorded 2026-12-02 from jlive_train.py as it was at 6ff0efb1 (before the options of E456 and the road tokens of D200 existed; the tree merged with them on main 871aec8e reproduces the numbers; 2 threads, CPU; the same twice; one thread gives the same to 3.5e-7): 4 steps on the toy, bs 2, head seed 2:
# `plain` = `cli(w, name, 1, steps=4)` on batch B; `champ` = the champion's options (the snap and the close-token step delivered, no node position loss, the curve loss) on the batch with GT centre lines. h / b = the head's loss and B''s node loss of
# every step, total / curve = the last log row, head_abs / b_abs = the sum of |every float tensor| of the head's and B''s state after the run
RECORDED = dict(
    plain=dict(h=[4.223598003387451, 4.104799747467041, 3.963416337966919, 3.873290777206421], b=[1762.729248046875, 1748.7490234375, 1734.769287109375, 1724.2738037109375],
               total=1746.671630859375, head_abs=8239.752239238736, b_abs=25941.430917481306),
    champ=dict(extra=["--output-snap", "map", "--deliver-nms", "dir14", "--node-pos", "none", "--curve-weight", "1.0"],
               h=[4.223598003387451, 4.105099201202393, 3.9648277759552, 3.8723344802856445], b=[1762.729248046875, 1748.7320556640625, 1734.7542724609375, 1724.26171875],
               total=1748.7997741699219, curve=2.1501927375793457, head_abs=8239.772539585021, b_abs=25941.434565514362))

MUTANTS = [
    ("the head's live_inputs is not checked", "        if m.head.live_inputs != live:\n", "        if False:\n"),
    ("a zero gradient of the head's loss on the node head is accepted in s4", "            if not n_h > 0:\n", "            if False:\n"),
    ("one joint clip over both groups", "nh, nn_, np_ = (torch.nn.utils.clip_grad_norm_([p for p in ps if p.grad is not None], CLIP) for ps in (self.heads, self.nodes, self.pyrs))",
     "nh = nn_ = np_ = torch.nn.utils.clip_grad_norm_([p for p in self.heads + self.nodes + self.pyrs if p.grad is not None], CLIP)"),
    ("the node head is not clipped", "for ps in (self.heads, self.nodes, self.pyrs))", "for ps in (self.heads, [], self.pyrs))"),
    ("the pyramid is not clipped on its own (E393)", "for ps in (self.heads, self.nodes, self.pyrs))", "for ps in (self.heads, self.nodes + self.pyrs, []))"),
    ("fit's joint clip is on", "clip=0, ckpt_every=ckpt_every", "clip=CLIP, ckpt_every=ckpt_every"),
    ("the frozen check is skipped", "            if held:\n", "            if False:\n"),
    ("the learning check is skipped", "            if not (math.isfinite(u) and u > 0) and cur.get(\"tokens\", True):", "            if False:"),
    ("a LabelOverflow step is not counted", "            m.rec[\"overflow\"].append(i)\n", "            pass\n"),
    ("a LabelOverflow step is trained", "            return torch.full((), float(\"nan\")), dict(", "            return 0.0 * sum(p.sum() for p in m.head.parameters()), dict("),
    ("the overflow kill is off", "    elif done - start >= OVERFLOW_FROM and n > OVERFLOW_MAX * (done - start):\n", "    elif False:\n"),
    ("the overflow kill acts before step 100", "    elif done - start >= OVERFLOW_FROM and n > OVERFLOW_MAX * (done - start):\n", "    elif n > OVERFLOW_MAX * (done - start):\n"),
    ("the B-rise kill reads the whole curve", "_mean(b[-WIN:]) > B_RISE * _mean(b[:WIN])", "_mean(b) > B_RISE * _mean(b[:WIN])"),
    ("the B-rise kill acts in z", "    if b_rise and done > WIN and", "    if done > WIN and"),
    ("the B-rise kill acts where B''s loss is not in the loss (E393 n / e)", "    b_rise = tn and w > 0 ", "    b_rise = tn "),
    ("the head-rise kill reads the last 200 steps", "_mean(h[lo - 1:hi]) > H_RISE * _mean(h[:WIN])", "_mean(h[-WIN:]) > H_RISE * _mean(h[:WIN])"),
    ("the head-rise kill is off", "    if done >= hi and", "    if False and"),
    ("B's loss is not in the loss of s4", "        loss = hw * loss_h + w * loss_b if b_rise else hw * loss_h ", "        loss = hw * loss_h "),
    ("B's loss is in the loss of z", "        loss = hw * loss_h + w * loss_b if b_rise else hw * loss_h ", "        loss = hw * loss_h + w * loss_b "),
    ("B's loss (weight 0) stays in the backward of e (E393)", "        loss = hw * loss_h + w * loss_b if b_rise else hw * loss_h ", "        loss = hw * loss_h + w * loss_b if tn else hw * loss_h "),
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
    ("the moving labels of one batch", "collections.deque(maxlen=LOG_EVERY), dict(", "collections.deque(maxlen=1), dict("),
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
    ("the assignment loss does not reach the loss (D172)", "            loss = loss + hw * loss_a\n", "            pass\n"),
    ("the map encoder does not start as B''s (D172)", "        joint.head.amap_enc.load_state_dict(joint.b.menc.state_dict())\n", "        pass\n"),
    ("the curve loss does not reach the loss (D177)", "            loss = loss + hw * cw * loss_c\n", "            pass\n"),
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
    ("the recipe lacks the sigma chain's keys", ",\n          \"tok_sigma\", \"fuse\", \"fuse_window\", \"fuse_thr\", \"fuse_rounds\", \"nll\", \"nll_beta\", \"anchor_weight\", \"tok_sigma_pix\",", ","),
    ("the recipe lacks tok_sigma_pix: a resume with another value is not refused", ", \"tok_sigma_pix\",", ","),
    ("a config of before the sigma chain does not resume", "nll=0, nll_beta=0.5, anchor_weight=0.0, tok_sigma_pix=1,", "nll=0, nll_beta=0.25, anchor_weight=0.0, tok_sigma_pix=1,"),
    ("a config of before --tok-sigma-pix does not resume", "anchor_weight=0.0, tok_sigma_pix=1,", "anchor_weight=0.0, tok_sigma_pix=0,"),
    ("the lateral node position loss does not reach the loss (D172)", "LQG.node_loss(no_b, b[\"targets\"], pos=node_pos) if node_pos else", "LQG.node_loss(no_b, b[\"targets\"]) if node_pos else"),
    ("the fork loss does not reach the loss (E437)","base = JKT.make_loss(run, none_weight=args[\"none_weight\"], fork=fork)", "base = JKT.make_loss(run, none_weight=args[\"none_weight\"])"),
    ("the close-token step does not reach the trained network", "nms=args.get(\"token_nms\"), out_snap", "nms=None, out_snap"),
    ("the output snap is not kept in the model", "output_snap=QS.PRESETS[a.output_snap] if a.output_snap else None", "output_snap=None"),
    ("the delivered step is lost in the model", "kept = dict(args, token_nms=args[\"deliver_nms\"]) if args.get(\"deliver_nms\") else args", "kept = args"),
    ("the delivered step trains", "nms=args.get(\"token_nms\"), out_snap", "nms=args.get(\"token_nms\") or args.get(\"deliver_nms\"), out_snap"),
    ("both close-token options are accepted", "    assert not (a.token_nms and a.deliver_nms),", "    assert True,"),
    ("the learned step is on by default", "\"--token-nms-learn\", default=None", "\"--token-nms-learn\", default=\"dir14\""),
    ("the learned step and the fixed one are accepted together", "    assert not (a.token_nms_learn and a.token_nms),", "    assert True,"),
    ("the learned step and the delivered one are accepted together", "    assert not (a.token_nms_learn and a.deliver_nms),", "    assert True,"),
    ("the learned step's option reaches nothing", "token_nms_learn=QL.PRESETS[a.token_nms_learn] if a.token_nms_learn else None,", "token_nms_learn=None,"),
    ("the learned step is not a recipe key", "\"token_nms\", \"token_nms_learn\", \"output_snap\"", "\"token_nms\", \"output_snap\""),
    ("a config of before the learned step does not resume", "token_nms=None, token_nms_learn=None, output_snap=None", "token_nms=None, output_snap=None"),
    ("the learned step does not reach the trained network", "nms_learn=args.get(\"token_nms_learn\"),", "nms_learn=None,"),
    ("the learned step is lost in the Joint", "chain=chain, nms_learn=nms_learn)", "chain=chain)"),
    ("the learned step's start weights are not seeded", "        torch.manual_seed(int(args[\"head_seed\"]) + 4099)", "        pass"),
    ("the learned step's tensors are not optimised", "(joint.head_params() if a.ctx else list(joint.head.parameters())) + joint.nms_params()", "(joint.head_params() if a.ctx else list(joint.head.parameters()))"),
    ("the learned step is clipped with the head, not on its own", "self.nmss = joint.nms_params()", "self.nmss = []; self.heads = self.heads + joint.nms_params()"),
    ("the learned step is not clipped", "clip_grad_norm_([p for p in self.nmss if p.grad is not None], CLIP)", "clip_grad_norm_([p for p in self.nmss if p.grad is not None], 1e9)"),
    ("the learned step's clip is the head's norm", "clip_grad_norm_([p for p in self.nmss if p.grad is not None], CLIP)", "clip_grad_norm_([p for p in self.nmss + self.heads if p.grad is not None], CLIP)"),
    ("the log lacks the learned step's gradient norm", "gn_nms=float(nl), ", ""),
    ("the log lacks the learned step's clip factor", "clip_nms=min(1.0, CLIP / (float(nl) + 1e-6)), ", ""),
    ("the log lacks the learned step's norm", "nms_w=_norm([p.detach() for p in self.nmss]), ", ""),
    ("the log lacks the learned step's pair numbers", "**{\"nms_\" + k: float(v) for k, v in self.joint.nms_learn.stats.items()}", "**{}"),
    ("the log of the learned step is off", "            if self.nmss:   ", "            if False:   "),
    ("the learned step is not kept in model.pt", "**(dict(nms_state=joint.nms_learn.state_dict()) if joint.nms_learn is not None else {})", "**{}"),
    ("the export does not read the learned step back", "assert joint.nms_learn is None or (back.nms_learn is not None and same(back.nms_learn.state_dict(), joint.nms_learn.state_dict())),", "assert True,"),
    ("the delivered layers are lost in the model (D222)", "kept = dict(kept, **layers)", "kept = kept"),
    ("the delivered layers train (D222)", "head = LN.build_head(args, B_ARGS[\"width\"])", "head = LN.build_head(dict(args, **(args.get(\"deliver_layers\") or {})), B_ARGS[\"width\"])"),
    ("the delivered layers' option reaches nothing (D222)", "deliver_layers=JK.DELIVER_LAYERS[a.deliver_layers] if a.deliver_layers else None", "deliver_layers=None"),
    ("the pyramid's lr multiplier is not passed (E393)", "dict(params=joint.pyr_params(), lr_mult=a.pyr_lr_mult)", "dict(params=joint.pyr_params())"),
    ("the pyramid-gradient check is skipped (E393)", "                if not (math.isfinite(n_p) and n_p > 0):\n", "                if False:\n"),
    ("the export lets the pyramid move in every arm (E393)", " and not (args.get(\"train_pyr\") and k.startswith(\"pyr.\"))]", " and not k.startswith(\"pyr.\")]"),
    ("the coverage kill is off (E393)", "    if len(cov) > WIN and", "    if False and"),
    ("the coverage kill reads the whole curve (E393)", "_mean(cov[-WIN:]) < COV_DROP", "_mean(cov) < COV_DROP"),
    ("the token-count kill is off (E393)", "    if len(na) > WIN and", "    if False and"),
    ("the coverage of a step is not recorded (E393)", "        m.rec[\"cov\"].append(win[-1][2] / win[-1][3] if win[-1][3] > 0 else float(\"nan\"))\n", "        pass\n"),
    ("a skipped step leaves no NaN in cov / nact (E393)", "            for k in (\"b\", \"h\", \"cov\", \"nact\"):\n", "            for k in (\"b\", \"h\"):\n"),
    ("--train-pyr is accepted without a trained node head (E393)", "    assert not a.train_pyr or a.train_nodes,", "    assert True,"),
    ("a random head is not seeded (E456)", "        T.seed_all(args[\"head_seed\"])", "        pass"),
    ("a random head's default seed is the champion chain's (E456)", "(h[\"seed\"] if h.get(\"head_seed\") is None else h[\"head_seed\"])", "(2 if h.get(\"head_seed\") is None else h[\"head_seed\"])"),
    ("a random head has no none weight (E456)", "return dict(seed=a.seed, ident=a.ident, none_weight=a.none_weight)", "return dict(seed=a.seed, ident=a.ident)"),
    ("a random head with a head run is accepted (E456)", "    assert (a.head_init == \"random\") == (a.head_run is None),", "    assert True,"),
    ("--none-weight / --ident with a head run are accepted (E456)", "    assert a.head_init == \"random\" or (a.ident is None and a.none_weight is None),", "    assert True,"),
    ("a random head without a none weight is accepted (E456)", "    assert a.head_init == \"stage1\" or a.none_weight is not None,", "    assert True,"),
    ("the node head's lr multiplier is not passed (E456)", "dict(params=nodes, lr_mult=a.node_lr_mult)", "dict(params=nodes)"),
    ("--node-lr-mult is accepted without a trained node head (E456)", "    assert a.node_lr_mult > 0 and (a.train_nodes or a.node_lr_mult == 1.0),", "    assert True,"),
    ("the curve ramp is not applied (E456)", "            cw = curve_weight_at(i, curve_w, ramp)\n", "            cw = curve_w\n"),
    ("the curve ramp runs down (E456)", "return weight * min(1.0, step / ramp) if ramp else weight", "return weight * max(0.0, 1.0 - step / ramp) if ramp else weight"),
    ("the ramp's weight is not logged (E456)", "                info.update(curve_w=cw)\n", "                pass\n"),
    ("the recipe lacks the E456 keys", "          \"head_init\", \"ident\", \"node_lr_mult\", \"curve_ramp\", \"guard_ratio\",\n", ""),
    ("guard_ratio is not passed to fit (E456)", "**({\"guard_ratio\": a.guard_ratio} if a.guard_ratio else {}), ", ""),
    ("a guard ratio at or below 1 is accepted (E456)", "    assert a.guard_ratio is None or a.guard_ratio > 1.0,", "    assert True,"),
    ("a curve ramp longer than the run is accepted (E456)", "    assert 0 <= a.curve_ramp <= a.steps and", "    assert 0 <= a.curve_ramp and"),
    ("a random head with --ctx road is accepted (E456 with D200)", "    assert a.head_init == \"stage1\" or a.ctx in (None, \"attn\"),", "    assert True,"),
    ("the ctx modules are no group of their own (E456 with D200)", "        groups.append(dict(params=joint.ctx_params(), lr_mult=a.ctx_lr_mult))\n", "        pass\n"),
    ("the head's group keeps the ctx tensors (E456 with D200)", "    head = (joint.head_params() if a.ctx else list(joint.head.parameters())) + joint.nms_params()", "    head = list(joint.head.parameters()) + joint.nms_params()"),
    ("the recipe lacks the E457 keys", "          \"b_init\", \"e271_from\", \"e271_sha256\", \"pixel_weight\", \"token_ramp\", \"pyr_shield\", \"centre_width\")\n", "          \"centre_width\")\n"),
    ("the recipe lacks centre_width (E478)", "\"pyr_shield\", \"centre_width\")\n", "\"pyr_shield\")\n"),
    ("--centre-width does not reach the pixel loss (E478)", "centre_w = args.get(\"centre_width\")", "centre_w = None"),
    ("--centre-width without --pixel-weight is accepted (E478)", "    assert a.centre_width is None or (", "    assert True or ("),
    ("an unset --centre-width stays a key of the args (E478)", "        out.pop(\"centre_width\")\n", "        pass\n"),
    ("--pixel-weight / --token-ramp / --pyr-shield without --b-init are accepted (E457)", "    assert a.b_init or not (a.pixel_weight or a.token_ramp or a.pyr_shield),", "    assert True,"),
    ("--b-init with a head of stage 1 is accepted (E457)", "    assert not a.b_init or (a.head_init == \"random\" and", "    assert not a.b_init or (True and"),
    ("--tok-sigma 1 with --b-init is accepted (merge)", "    assert not (a.b_init and a.tok_sigma),", "    assert True,"),
    ("the splits are not passed to the loader (D188)", "**({\"splits\": a.gt_splits} if a.gt_splits != \"joint\" else {}), ", ""),
    ("the refined table is not passed to the loader (D198)", "**({\"table\": a.gt_table} if a.gt_table else {}), ", ""),
    ("the E271 pyramid is not loaded (E457)", "n_e271, want = b.pyr.load_e271(p), len(", "n_e271, want = len(LN.load_checkpoint(p)[\"state\"]) - 2, len("),
    ("B' is not seeded as stage 0 seeds it (E457)", "        T.seed_all(args[\"seed\"])\n        b_args, b = dict(one_b)", "        b_args, b = dict(one_b)"),
    ("the base B' file's sha256 stays a key of the one run's args (E457)", "        out.pop(\"b_sha256\")\n", "        pass\n"),
    ("the start file holds a part of the start state (E457)", "torch.save(dict(b_state=start, b_args=b_args,", "torch.save(dict(b_state={k: v for k, v in start.items() if not k.startswith(\"pyr.\")}, b_args=b_args,"),
    ("a start file of another start state is accepted at a resume (E457)", "        assert list(held) == list(start) and all(", "        assert True or list(held) == list(start) and all("),
    ("the pixel batch is not asked of the loader (E457)", "**({\"pixels\": True} if a.pixel_weight else {}))", ")"),
    ("the pixel loss does not reach the loss (E457)", "            loss = loss + pixel_w * loss_px\n", "            pass\n"),
    ("the pixel loss reads the detached pyramid (E457)", "LQG.pixel_loss(Pyr, b[\"pixels\"], centre_width=centre_w)", "LQG.pixel_loss({k: v.detach() for k, v in Pyr.items()}, b[\"pixels\"], centre_width=centre_w)"),
    ("the head's loss is not ramped (E457)", "        loss = hw * loss_h + w * loss_b if b_rise else hw * loss_h ", "        loss = loss_h + w * loss_b if b_rise else loss_h "),
    ("the head's curve loss is not ramped (E457)", "            loss = loss + hw * cw * loss_c\n", "            loss = loss + cw * loss_c\n"),
    ("the ramp is not read (E457)", "hw, shielded = curve_weight_at(i, 1.0, token_ramp),", "hw, shielded = curve_weight_at(i, 1.0, 0),"),
    ("the head's branch reads the attached pyramid in the shield (E457)", "P={k: v.detach() for k, v in Pyr.items()} if shielded else Pyr)", "P=Pyr)"),
    ("the shield ends one step late (E457)", "token_ramp), i <= shield_n", "token_ramp), i <= shield_n + (1 if shield_n else 0)"),
    ("the shield ends one step early (E457)", "token_ramp), i <= shield_n", "token_ramp), i < shield_n"),
    ("B''s node loss reads the detached pass in the shield (E457)", "        no_b = m.tokens(b[\"x\"], P=Pyr)[0] if shielded else no ", "        no_b = no "),
    ("the shield's zero gradient is not checked (E457)", "                    if n_p != 0.0:\n", "                    if False:\n"),
    ("the node loss's gradient on the pyramid is not checked (E457)", "                    if not (math.isfinite(n_b) and n_b > 0):\n", "                    if False:\n"),
    ("the relative kill rules stay on in the one-run mode (E457)", "    if not relative:", "    if False:"),
    ("the step does not tell the verdict the one-run mode (E457)", "        why = verdict(m.rec, b_rise, not one, token_ramp)\n        if why:\n            raise Kill(why)\n        why = road_verdict", "        why = verdict(m.rec, b_rise)\n        if why:\n            raise Kill(why)\n        why = road_verdict"),
    ("the overflow steps count from step 0 in the one-run mode (E457)", "len([s for s in rec[\"overflow\"] if s > start])", "len(rec[\"overflow\"])"),
    ("the gate is not read (E457)", "        gate = gate_row(m, args, run) if one and (i % GATE_EVERY == 0 or i == steps) else {} ", "        gate = {} "),
    ("the gate is not read at the last step (E457)", "if one and (i % GATE_EVERY == 0 or i == steps) else {}", "if one and i % GATE_EVERY == 0 else {}"),
    ("the gate numbers are not logged (E457)", "        info.update(gate, **", "        info.update(**"),
    ("the gate leaves the node head in eval mode (E457)", "    joint.train()\n    return {\"gate_\"", "    return {\"gate_\""),
    ("the gate moves the torch RNGs (E457)", "    with rng_kept(), torch.autocast(", "    with contextlib.nullcontext(), torch.autocast("),
    ("the gate runs in the trainer's autocast (E457)", "enabled=False):\n        res = QGt.gate(", "enabled=True):\n        res = QGt.gate("),
    ("a LabelOverflow step is skipped in the one-run mode (E457)", "            if own:\n                return sum(own), loss_own\n", "            if False:\n                return sum(own), loss_own\n"),
    ("a LabelOverflow step's B' loss is not recorded (E457)", "                m.rec[\"b\"][-1], m.rec[\"nact\"][-1] = float(loss_b), float(n_act)\n", "                pass\n"),
    ("the overflow branch does not tell the verdict the one-run mode (E457)", "            why = verdict(m.rec, b_rise, not one, token_ramp)\n            if why:\n                raise Kill(why)\n            if own:", "            why = verdict(m.rec, b_rise)\n            if why:\n                raise Kill(why)\n            if own:"),
    ("the overflow bound inside the ramp is the strict one (E457)", "    if done <= start:", "    if False:"),
    ("the overflow bound inside the ramp is 200 % (E457)", "OVERFLOW_RAMP_MAX = 0.20 ", "OVERFLOW_RAMP_MAX = 2.0 "),
    ("the no-token kill is off (E457)", "        if len(na) >= TOKENS_BY and not any(x > 0 for x in na[:TOKENS_BY]):\n", "        if False:\n"),
    ("the no-token kill reads the whole record (E457)", "not any(x > 0 for x in na[:TOKENS_BY])", "not any(x > 0 for x in na)"),
    ("the blow-up kill of B''s loss is off (E457)", "        if blow is not None and blow[0] > B_BLOW * blow[1]:\n", "        if False:\n"),
    ("the blow-up kill takes the windows from step 200 (E457)", "    first = max(B_BLOW_FROM, WIN)\n", "    first = WIN\n"),
    ("the blow-up kill is at 1.0 x (E457)", "B_BLOW, B_BLOW_FROM = 1.5, 400", "B_BLOW, B_BLOW_FROM = 1.0, 400"),
    ("the E271 tensors are not counted (E457)", "        assert n_e271 == want,", "        assert True,"),
    ("a random start reads an E271 file (E467)", "p = _abs(args[\"e271_from\"]) if args[\"b_init\"] == \"e271\" else None", "p = _abs(args[\"e271_from\"])"),
    ("the gate of a random start gets no NO_REF (E467)", "if args.get(\"e271_from\") else QGt.NO_REF", "if args.get(\"e271_from\") else None"),
    ("--b-init random with an E271 file is accepted (E467)", "    assert (a.b_init == \"e271\") == (a.e271_from is not None),", "    assert True,"),
    ("--curve-ramp with --token-ramp is accepted (E457)", "    assert not (a.b_init and a.curve_ramp and a.token_ramp),", "    assert True,"),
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


def cli(w, name, train_nodes, live=1, steps=2, extra=()):
    return ["--name", name, "--seed", "0", "--head-run", "h", "--b-run", w["b_dir"], "--train-nodes", str(train_nodes), "--live-inputs", str(live), "--steps", str(steps), "--bs", "2", "--workers", "0"] + list(extra)


def toy_pixels(seed, n_points):
    """synthetic pixel-stage targets of the real shapes, as `lane_gt_data.pixel_item` makes them: lines (3, 200, 200), the frame's n_points centre points and tangents, events (6, 100, 100), road / intersection (2, 50, 50)"""
    import torch
    g = torch.Generator().manual_seed(seed)
    return dict(lines_mask=(torch.rand(3, 200, 200, generator=g) > 0.97).float(), lines_dist=torch.rand(3, 200, 200, generator=g) * 2.0, g05=torch.rand(n_points, 2, generator=g) * 80 - 40,
                t05=torch.nn.functional.normalize(torch.randn(n_points, 2, generator=g), dim=1), events1=(torch.rand(6, 100, 100, generator=g) > 0.99).float(), road2=(torch.rand(2, 50, 50, generator=g) > 0.5).float())


def curve_batch(w, pixels=False):
    """the toy's linked frames with their GT centre lines (`lines`, as the live loader gives them with the curve loss on); pixels: + their pixel-stage targets (`pixels`, as the loader gives them with `LiveData(pixels=True)`; 30 and 20 centre points: the padding)"""
    import numpy as np
    items = []
    for k, it in enumerate(w["items"][2:]):
        p = np.asarray(it["table"]["pos"], float)
        d = (p[-1] - p[0]) / max(np.linalg.norm(p[-1] - p[0]), 1e-9)
        items.append(dict(it, g05=np.linspace(p[0], p[-1], 40).astype(np.float32), t05=np.tile(d, (40, 1)).astype(np.float32), **({"pix": toy_pixels(3 + k, 30 - 10 * k)} if pixels else {})))
    return LLD.collate(items)


class Built:
    """inside the block `T.batches` hands out `batches` (its calls are kept in `calls`) and `T.build` records the Joint it builds"""

    def __init__(self, T, batches, tokens=False):
        self.T, self.batches, self.joints, self.calls, self.tokens = T, batches, [], [], tokens
        self.kw = []                                                                # the keyword arguments of every `batches` call (what the loader was asked for)

    def __enter__(self):
        self.old = self.T.batches, self.T.build
        self.T.batches = lambda *a, **k: (self.calls.append((a, k)), self.kw.append(k), self.batches)[2]

        def build(args, runs):
            j, ba = self.old[1](args, runs)
            if self.tokens:
                plant_tokens(j)
            self.joints.append(j)
            return j, ba
        self.T.build = build
        return self

    def __exit__(self, *a):
        self.T.batches, self.T.build = self.old


def direct(T, w, tmp, train_nodes, live=1, steps=1, head="h", extra=()):
    """the Joint, the loss of one step and the hook of an arm, built as `train` builds them (no fit); --steps 1: step 1 is the last, a logged and (s4) a share step"""
    args = T.resolve(T.parse_args(cli(w, "d", train_nodes, live, steps=steps, extra=["--head-run", head, *extra])), tmp)
    joint = T.build(args, tmp)[0]
    run = NoRun()
    hook = T.StepHook(run, joint)
    joint.train()
    return joint, T.make_loss(run, joint, args, hook), hook, run, args


def one_cli(e271, name, steps=2, extra=()):
    """the argv of a one-run training (E457) on the toy: a random head, the pyramid and the node head trained, B' built here from the toy E271 head `e271` (no head run, no B' run)"""
    return ["--name", name, "--seed", "0", "--head-init", "random", "--none-weight", "0.25", "--train-nodes", "1", "--train-pyr", "1", "--b-init", "e271", "--e271-from", e271, "--steps", str(steps), "--bs", "2",
            "--workers", "0"] + list(extra)


def random_cli(e271, name, steps=2, extra=()):
    """E467: `one_cli` with the pyramid at its seeded init: --b-init random and no --e271-from"""
    argv = one_cli(e271, name, steps, extra)
    k = argv.index("--e271-from")
    argv = argv[:k] + argv[k + 2:]
    argv[argv.index("--b-init") + 1] = "random"
    return argv


def plant_tokens(joint):
    """the toy's node head made to hold valid tokens, as `world` does for its B' file (existence bias 3): a node head built as stage 0 builds it makes none (existence 0.018 under the bar 0.05)"""
    import torch
    with torch.no_grad():
        joint.b.nodes.head1.bias[0] = 3.0


def direct_one(T, tmp, argv, tokens=True):
    """`direct` of a one-run argv: the Joint, the loss of one step, the hook, the run and the args, built as `train` builds them (no fit); tokens: the node head holds valid tokens (`plant_tokens`)"""
    args = T.resolve(T.parse_args(argv), tmp)
    joint = T.build(args, tmp)[0]
    if tokens:
        plant_tokens(joint)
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
    assert T.GATE_EVERY == 1000 and T.GATE_N == 150 and T.B_ARGS == dict(width=48, soft_nms=["mnms", 1.75, 0.1]), "E457: the gate every 1000 steps on 150 VAL frames, B' as stage 0 builds the champion's"
    # E457 (the one-run mode): relative=False leaves out the four rules that compare with steps 1 - 200 (a random node head and a ramp move those numbers on purpose); the overflow steps count from `start` (the ramp's end) and are judged 100 steps after it
    for name, r_, text in (("B rise", rec([1.0] * 200 + [2.0] * 200), "B''s node loss rose"), ("coverage", cv([0.98] * 200 + [0.5] * 200), "coverage fell"), ("active cells", cv([0.9] * 400, [445.0] * 200 + [900.0] * 200), "token set blew up"),
                           ("head's late loss", rec([1.0] * 2000, late([1.5] * 501)), "the head's loss")):
        assert says(T.verdict(r_, True), text) and T.verdict(r_, True, relative=False) is None, f"{name}: a kill of the relative rules in the default mode, none in the one-run mode"
    ov = list(range(1, 11))
    assert says(T.verdict(rec([1.0] * 400, ov=ov), True, False), "LabelOverflow") and T.verdict(rec([1.0] * 400, ov=ov), True, False, start=150) is None, "the overflow steps before the ramp's end do not count"
    assert says(T.verdict(rec([1.0] * 400, ov=[200, 201, 202]), True, False, start=150), "3 of the 250 steps") and T.verdict(rec([1.0] * 249, ov=[200, 201, 202]), True, False, start=150) is None, "judged 100 steps after the ramp's end"
    # inside the ramp (done <= start) the bound is loose: 20 % of the steps since step 100, judged once 100 of them are done; after it 1 % of the steps since the ramp's end
    ramp = lambda n_, ov_, s_=1000: T.verdict(rec([1.0] * n_, ov=ov_), True, False, start=s_)  # noqa: E731
    assert ramp(400, range(101, 161)) is None and says(ramp(400, range(101, 162)), "inside the ramp") and ramp(400, range(101, 400, 10)) is None and says(T.verdict(rec([1.0] * 400, ov=range(101, 400, 10)), True, False), "LabelOverflow"), "inside the ramp: up to 20 % of 300 steps"
    assert ramp(199, range(101, 150)) is None and says(ramp(200, range(101, 162)), "inside the ramp"), "inside the ramp: judged once 100 steps after step 100 are done"
    assert says(ramp(1200, [1001, 1002, 1003]), "3 of the 200 steps hit LabelOverflow") and ramp(1200, list(range(101, 300)) + [1001, 1002]) is None, "after the ramp: 1 % of the steps since its end, the overflow steps inside it do not count"
    # the two rules of the one-run mode that are not relative to steps 1 - 200: no active cell in the first TOKENS_BY steps; B's loss above 1.5 x its lowest 200-step mean since step 400
    nan_ = float("nan")
    assert says(T.verdict(cv([0.9] * 1000, [0.0] * 1000), True, False), "no valid token in 1000 steps") and says(T.verdict(cv([0.9] * 1001, [0.0] * 1000 + [3.0]), True, False), "no valid token in 1000 steps"), "no active cell in steps 1 - 1000"
    assert T.verdict(cv([0.9] * 1000, [0.0] * 999 + [3.0]), True, False) is None and T.verdict(cv([0.9] * 999, [0.0] * 999), True, False) is None and says(T.verdict(cv([0.9] * 1000, [nan_] * 500 + [0.0] * 500), True, False), "no valid token"), "a token in step 1000 is enough; 999 steps are not judged; NaN steps have none"
    assert T.verdict(cv([0.9] * 1000, [0.0] * 1000), True) is None, "not a rule of the default mode"
    blow = lambda b_, rb=True: T.verdict(rec(b_), rb, False)  # noqa: E731
    assert says(blow([10.0] * 400 + [5.0] * 200 + [8.0] * 200), "B''s node loss blew up") and blow([5.0] * 600 + [7.4] * 200) is None and blow([10.0] * 400 + [5.0] * 200 + [8.0] * 200, False) is None, "8 > 1.5 x 5 but 7.4 is not; not where B's loss is out of the loss"
    assert blow([1.0] * 200 + [10.0] * 600) is None and blow([10.0] * 399) is None and says(blow([10.0] * 400 + [5.0] * 199 + [nan_] + [8.0] * 200), "blew up"), "windows end at step 400 or later (the low start does not count); NaN steps are left out"
    assert T.b_blow([1.0] * 399) is None and T.b_blow([2.0] * 400) == (2.0, 2.0) and T.b_blow([4.0] * 200 + [1.0] * 200 + [3.0] * 200) == (3.0, 1.0), "b_blow on known windows"
    assert T.verdict(rec([10.0] * 400 + [5.0] * 200 + [8.0] * 200), True) is None, "not a rule of the default mode"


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


# ------------------------------------------------------------------------------------------------------------------------------ the learned close-token step
def learned_nms(T, w, tmp):
    """the learned close-token step (card 02b, `qlearn`; its layer by hand is test_lane_net's `_t_learned_nms`): the options and their refusals, the layer in the Joint and in the head's optimiser group and clip group, at its start the run of the fixed
    step, the head's loss reaches it through the rewritten existence (B''s node loss does not: it reads the node stage before the step), a 2-step run trains it, model.pt holds its weights and settings, the loaded model is the trained one, a resume is the
    straight run, the export refuses a model that does not read back as trained; a run without it has none of it"""
    import torch
    from lane_center.training import trainer
    from lane_center.net.loss import loss_jtoken as LJK  # noqa: E402
    from lane_center.net.model import qlearn as QL
    P, B = QL.PRESETS["dir14"], w["B"]
    WIDE = dict(P, along=3.0, side=3.0, width=1.0, gamma=1.0, protect=0.0)                  # the toy's tokens lie about 1.9 m apart: dir14's sigmoid of width 0.02 is saturated there, this ellipse reaches them
    extra = ["--token-nms-learn", "dir14"]
    refuses(lambda: T.parse_args(cli(w, "x", 1, extra=extra + ["--token-nms", "dir14"])), "give one")
    refuses(lambda: T.parse_args(cli(w, "x", 1, extra=extra + ["--deliver-nms", "dir14"])), "give one")
    a = T.parse_args(cli(w, "x", 1, extra=extra))
    assert a.token_nms_learn == "dir14" and T.parse_args(cli(w, "x", 1)).token_nms_learn is None, "the option is off by default"
    assert T.resolve(a, tmp)["token_nms_learn"] == P and T.resolve(T.parse_args(cli(w, "x", 1)), tmp)["token_nms_learn"] is None, "resolve keeps the named settings"
    assert "token_nms_learn" in T.RECIPE and T.RECIPE_DEFAULTS.get("token_nms_learn", "missing") is None, "a recipe key: another value at a resume is refused, a config of before it resumes as off"
    # the layer in the Joint, its tensors in the head's group and the head's clip group, none of it without the option
    joint, lf, hook, run, args = direct(T, w, tmp, 1, 1, extra=extra)
    plain, lf0, hook0, *_ = direct(T, w, tmp, 1, 1)
    nms, ids = joint.nms_params(), lambda ps: [id(p) for p in ps]
    assert joint.nms_learn is not None and plain.nms_learn is None and not plain.nms_params() and sum(p.numel() for p in nms) == 385 and ids(nms) == ids(joint.nms_learn.parameters()), "the Joint builds the layer"
    assert all(p.requires_grad for p in nms) and [n for n, _ in joint.named_parameters()][-4:] == ["nms_learn.f.0.weight", "nms_learn.f.0.bias", "nms_learn.f.2.weight", "nms_learn.f.2.bias"]
    assert ids(T.param_groups(joint, a)) == ids(joint.head.parameters()) + ids(nms) + ids(joint.trainable()) and ids(T.param_groups(plain, T.parse_args(cli(w, "x", 1)))) == ids(plain.head.parameters()) + ids(plain.trainable()), \
        "one flat list: the head, the layer, B''s node head (the default path's list is the champion's)"
    a.node_lr_mult = 0.5
    groups = T.param_groups(joint, a)
    assert ids(groups[0]["params"]) == ids(joint.head.parameters()) + ids(nms) and groups[1]["lr_mult"] == 0.5 and not set(ids(nms)) & set(ids(groups[1]["params"])), "the layer is in the head's group, at its lr (not the node head's)"
    assert ids(hook.nmss) == ids(nms) and not set(ids(nms)) & (set(ids(hook.heads)) | set(ids(hook.nodes)) | hook.own) and not hook0.nmss, "the layer is a clip group of its own (not the head's, not the node head's); a run without it has none"
    assert not set(ids(plain.head.parameters())) ^ set(ids(hook0.heads)) and not set(ids(joint.head.parameters())) ^ set(ids(hook.heads)), "the head's group is the head's, with the layer or without"
    # the start weights of the layer are a function of the data seed alone (not of the process's random stream: a fresh process draws the same), another seed another weights; the last layer is zero in both
    again = direct(T, w, tmp, 1, 1, extra=extra)[0]
    torch.rand(5)
    other = direct(T, w, tmp, 1, 1, extra=extra + ["--head-seed", "3"])[0]
    s0, s1, s2 = (j_.nms_learn.state_dict() for j_ in (joint, again, other))
    assert all(torch.equal(s0[k], s1[k]) for k in s0) and not torch.equal(s0["f.0.weight"], s2["f.0.weight"]) and all(float(j_["f.2.weight"].abs().sum()) == 0 == float(j_["f.2.bias"].abs().sum()) for j_ in (s0, s2)), "the start weights"
    # at its start the run of the fixed step (the layer's last layer is zero): the loss of a step of the same head and B'
    fixed, lf_f, *_ = direct(T, w, tmp, 1, 1, extra=["--token-nms", "dir14"])
    l_l, l_f, l_p = (float(f(j, B)[0]) for f, j in ((lf, joint), (lf_f, fixed), (lf0, plain)))
    assert abs(l_l - l_f) < 1e-5 and abs(joint.rec["h"][0] - fixed.rec["h"][0]) < 1e-5 and abs(l_f - l_p) < 1e-3, f"the learned step at its start is the fixed step's run: {l_l} {l_f} {l_p}"
    # the loss path: an ellipse that reaches the toy's tokens; the head's loss reads the rewritten existence (`LN.head_batch` / `LLD.head_inputs`), so it reaches the layer, the last layer first; B''s node loss reads `no`, the node stage before the step
    QL.PRESETS["wide"] = WIDE
    try:
        wide, lf_w, hook_w, *_ = direct(T, w, tmp, 1, 1, extra=["--token-nms-learn", "wide"])
        wnms = wide.nms_params()
        no, tk = wide.tokens(B["x"])
        tk0 = plain.tokens(B["x"])[1]
        assert float((tk["e"] - tk0["e"]).detach().abs().max()) > 1.0 and bool((tk["e"] <= tk0["e"] + 1e-6).all()), "the wide ellipse lowers the existence of the toy's tokens"
        lbatch = wide.labelled(tk, B["table"], B["token"], B["row"], gate=False)
        lh = LJK.jtoken_loss(wide.head(LLD.head_inputs(tk)), lbatch, none_weight=0.25)[0]
        lb = LQG.node_loss(no, B["targets"])[0]
        g_h = torch.autograd.grad(lh, wnms, retain_graph=True, allow_unused=True)
        assert all(g is None for g in torch.autograd.grad(lb, wnms, allow_unused=True)), "B''s node loss reads the node stage before the step: no gradient to the layer"
        assert g_h[2] is not None and g_h[3] is not None and float(g_h[2].abs().sum()) > 0 and float(g_h[3].abs().sum()) > 0 and float(g_h[0].abs().sum()) == 0 == float(g_h[1].abs().sum()), \
            "the head's loss reaches the last layer of the layer and, behind the zero, not yet the first"
        loss, info = lf_w(wide, B)                                                           # the step as the trainer takes it
        loss.backward()
        assert all(p.grad is not None for p in wnms) and float(wnms[2].grad.abs().sum()) > 0, "the step's backward reaches the layer"
        # the layer's own clip group: its gradient made a spike (x 1e6 of CLIP) is clipped to CLIP on its own and leaves the head's step as it was; the logged numbers of the step (the layer's norm, its gradient's norm before the clip, the pair numbers)
        gn = lambda ps: math.sqrt(sum(float(p.grad.double().square().sum()) for p in ps))      # noqa: E731
        opt = torch.optim.AdamW(T.param_groups(wide, T.parse_args(cli(w, "x", 1, extra=["--token-nms-learn", "wide"]))), lr=1e-4)
        head_ps, w_before = [p for p in wide.head.parameters() if p.grad is not None], math.sqrt(sum(float(p.detach().double().square().sum()) for p in wnms))
        h0, n0 = gn(head_ps), gn(wnms)
        for p in wnms:
            p.grad.mul_(1e6 * T.CLIP / n0)
        hook_w(opt, (), {})
        assert abs(gn(head_ps) - h0 * min(1.0, T.CLIP / (h0 + 1e-6))) < 1e-4 * max(h0, 1e-3) and abs(gn(wnms) - T.CLIP) < 1e-3 * T.CLIP, "the layer's spike is clipped on its own, the head's clip is the head's alone"
        assert all(k in info for k in ("gn_nms", "clip_nms", "nms_w", "nms_pairs", "nms_near", "nms_shift")), f"the logged step lacks the layer's numbers: {sorted(info)}"
        assert abs(info["gn_nms"] - 1e6 * T.CLIP) < 1e-3 * 1e6 * T.CLIP and abs(info["clip_nms"] - T.CLIP / (1e6 * T.CLIP)) < 1e-9 and abs(info["nms_w"] - w_before) < 1e-9 * w_before and info["nms_w"] > 0, info
        assert info["nms_pairs"] > 0 and 0 <= info["nms_near"] <= info["nms_pairs"] and abs(info["nms_shift"]) < 1e-9 and info["upd_head"] > 0 and abs(info["clip_head"] - min(1.0, T.CLIP / (h0 + 1e-6))) < 1e-9, \
            "the logged numbers of the layer: the shift is 0 while the last layer is"
        # a 2-step run through train: the layer is in the optimiser's list, trains, rides in model.pt; the loaded model is the trained one
        real_fit, seen = T.T.fit, []

        def fit(model, loss_fn, run_, **kw):
            seen.append(kw["params"])
            return real_fit(model, loss_fn, run_, **kw)
        T.T.fit = fit
        try:
            with Built(T, [B]) as bt:
                T.train(T.parse_args(cli(w, "ln", 1, steps=2, extra=["--token-nms-learn", "wide"])), runs=tmp, ckpt_every=500)
            with Built(T, [B]):
                T.train(T.parse_args(cli(w, "ln0", 1, steps=1)), runs=tmp, ckpt_every=500)
        finally:
            T.T.fit = real_fit
        jl = bt.joints[0]
        assert ids(seen[0]) == ids(jl.head.parameters()) + ids(jl.nms_params()) + ids(jl.trainable()) and len(seen[1]) == len(seen[0]) - 4, "the optimiser gets the layer's tensors, a run without it none"
        m = torch.load(os.path.join(tmp, "ln", "model.pt"), weights_only=False)
        assert sorted(m["nms_state"]) == ["f.0.bias", "f.0.weight", "f.2.bias", "f.2.weight"] and m["args"]["token_nms_learn"] == WIDE and "nms_state" not in torch.load(os.path.join(tmp, "ln0", "model.pt"), weights_only=False), \
            "model.pt holds the layer's weights and settings, a run without it neither"
        assert float(m["nms_state"]["f.2.weight"].abs().sum()) > 0 and float(m["nms_state"]["f.2.bias"].abs()) > 0 and all(torch.equal(m["nms_state"][k], v) for k, v in jl.nms_learn.state_dict().items()), "the trained layer is saved"
        back = LN.LaneNet.from_checkpoint(os.path.join(tmp, "ln", "model.pt"))[0]
        assert back.nms_learn is not None and back.nms is None and all(torch.equal(back.nms_learn.state_dict()[k], v) for k, v in m["nms_state"].items()), "the loaded model has the trained layer"
        assert LN.LaneNet.from_checkpoint(os.path.join(tmp, "ln0", "model.pt"))[0].nms_learn is None, "a run without the option loads without the layer"
        rd_ = lambda n_: [json.loads(x) for x in open(os.path.join(tmp, n_, "log.jsonl"))][-1]      # noqa: E731
        last, last0 = rd_("ln"), rd_("ln0")
        assert all(k in last for k in ("nms_w", "gn_nms", "clip_nms", "nms_pairs", "nms_near", "nms_shift")), f"the log row lacks the layer's numbers: {sorted(last)}"
        assert all(math.isfinite(last[k]) for k in ("nms_w", "gn_nms", "clip_nms", "nms_pairs", "nms_near", "nms_shift")) and last["nms_w"] > 0 and last["gn_nms"] > 0 and last["nms_pairs"] > 0 and last["upd_head"] > 0, last
        assert not any(k.startswith("nms_") or k in ("gn_nms", "clip_nms") for k in last0), "a run without the layer logs no number of it"
        assert all(math.isfinite(x) for x in m["rec"]["h"]) and any("learned close-token step 'wide'" in x for x in open(os.path.join(tmp, "ln", "train.log"), encoding="utf-8").read().splitlines()), "finite losses, the step logged"
        # the resume: killed at step 3, resumed from the checkpoint of step 2 = the straight 4-step run, the layer included
        real_make, n = T.make_loss, [0]

        def flaky(run_, joint_, args_, hook_):
            f = real_make(run_, joint_, args_, hook_)

            def g(mm, b):
                n[0] += 1
                if n[0] == 3:
                    raise RuntimeError("killed")
                return f(mm, b)
            return g
        with Built(T, [B]):
            T.train(T.parse_args(cli(w, "lns", 1, steps=4, extra=["--token-nms-learn", "wide"])), runs=tmp, ckpt_every=2)
            T.make_loss = flaky
            try:
                try:
                    T.train(T.parse_args(cli(w, "lnr", 1, steps=4, extra=["--token-nms-learn", "wide"])), runs=tmp, ckpt_every=2)
                    raise AssertionError("the run was not killed")
                except RuntimeError as e:
                    assert "killed" in str(e), e
                T.make_loss = real_make
                T.train(T.parse_args(cli(w, "lnr", 1, steps=4, extra=["--token-nms-learn", "wide"])), runs=tmp, ckpt_every=2)
            finally:
                T.make_loss = real_make
        ms, mr = (torch.load(os.path.join(tmp, n_, "model.pt"), weights_only=False) for n_ in ("lns", "lnr"))
        assert all(torch.equal(ms["nms_state"][k], mr["nms_state"][k]) for k in ms["nms_state"]) and all(torch.equal(ms["state"][k], mr["state"][k]) for k in ms["state"]), "the resumed run is not the straight run"
        assert float((ms["nms_state"]["f.2.weight"] - m["nms_state"]["f.2.weight"]).abs().sum()) > 0, "four steps move the layer further than two"
        # the export reads model.pt back and refuses a layer that is not the trained one
        jx = bt.joints[0]
        real_fc = LN.LaneNet.__dict__["from_checkpoint"]

        def bad(path, *a_, **k_):
            net_, ck_ = real_fc.__func__(LN.LaneNet, path, *a_, **k_)
            with torch.no_grad():
                net_.nms_learn.f[2].bias.add_(1.0)
            return net_, ck_
        LN.LaneNet.from_checkpoint = staticmethod(bad)
        try:
            cfg = json.load(open(os.path.join(tmp, "ln", "config.json")))["args"]
            refuses(lambda: T.export(trainer.Run("lnx", root=tmp), jx, cfg, {"width": 16, "soft_nms": SOFT}, {k: v.clone() for k, v in jx.b.state_dict().items()}), "learned close-token step read back is not the trained one")
        finally:
            LN.LaneNet.from_checkpoint = real_fc
    finally:
        del QL.PRESETS["wide"]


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
    against_record(a_, rd("st")[-1], "plain")                                               # W3 (E456): the champion's default path is what it was before the options existed
    assert json.load(open(os.path.join(tmp, "rs", "status.json")))["resumed_at"] == [2] and "RESUMED at step 2" in text("rs") and "resumed_at" not in json.load(open(os.path.join(tmp, "st", "status.json")))
    # a resume with another recipe is refused (every recipe key)
    cfg, folder = json.load(open(os.path.join(tmp, "st", "config.json")))["args"], os.path.join(tmp, "st")
    T.check_start(cfg, folder)
    ch = dict(seed=lambda v: v + 1, head_run=lambda v: v + "x", head_sha256=lambda v: "0" * 64, b_run=lambda v: v + "x", b_sha256=lambda v: "0" * 64, train_nodes=lambda v: 1 - v, live_inputs=lambda v: 1 - v, b_weight=lambda v: v * 2,
              none_weight=lambda v: v * 2, head_seed=lambda v: v + 1, bs=lambda v: v + 1, steps=lambda v: v + 1, lr=lambda v: v * 2,
              b_state_from=lambda v: "bst", b_state_sha256=lambda v: "0" * 64, train_pyr=lambda v: 1 - v, pyr_lr_mult=lambda v: v * 2,
              token_nms=lambda v: {"along": 1.0}, token_nms_learn=lambda v: {"along": 1.0}, output_snap=lambda v: {"chord": 0.0},
              deliver_nms=lambda v: {"along": 1.0}, deliver_layers=lambda v: {"skip_suppress": {}}, fork_loss=lambda v: "all", node_pos=lambda v: "lateral", assign_map=lambda v: 1 - v,
              curve_weight=lambda v: v + 1.0, assign_level=lambda v: "link", assign_detach=lambda v: 1 - v,
              ctx=lambda v: "attn", ctx_rounds=lambda v: v + 1, road_weight=lambda v: (v or 0.0) + 1.0, ctx_lr_mult=lambda v: (v or 1.0) * 2, ctx_init=lambda v: "ci",
              ctx_init_sha256=lambda v: "0" * 64, road_signature=lambda v: "other-r9",                       # D200: the sketch's context
              gt_splits=lambda v: "parting", gt_table=lambda v: "refined",
              tok_sigma=lambda v: 1 - v, fuse=lambda v: 1 - v, fuse_window=lambda v: v + 1.0, fuse_thr=lambda v: v + 0.1, fuse_rounds=lambda v: v + 1, nll=lambda v: 1 - v, nll_beta=lambda v: v + 0.25,
              anchor_weight=lambda v: v + 0.5, tok_sigma_pix=lambda v: 1 - v,
              head_init=lambda v: "random", ident=lambda v: v + "x", node_lr_mult=lambda v: v * 2, curve_ramp=lambda v: v + 5, guard_ratio=lambda v: 2.0,
              b_init=lambda v: "e271", e271_from=lambda v: "x", e271_sha256=lambda v: "0" * 64, pixel_weight=lambda v: v + 1.0, token_ramp=lambda v: v + 5, pyr_shield=lambda v: v + 5,        # E457
              node_d=lambda v: 32, head_d=lambda v: 32, head_ffn=lambda v: 40, ctx_append=lambda v: [4, 8],                                                                            # E469
              centre_width=lambda v: 0.5,                                                                                                                                            # E478
              gt_intersections=lambda v: "outline")                                                                                                                                  # D221
    assert set(ch) == set(T.RECIPE), f"a recipe key without a refusal test: {set(ch) ^ set(T.RECIPE)}"
    for k in ch:
        refuses(lambda: T.check_start(dict(cfg, **{k: ch[k](cfg.get(k))}), folder), "of another run")      # (get: an unset centre_width, node_d, head_d, head_ffn or ctx_append is no key of the args)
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
    # D222: --deliver-layers writes the two soft output layers of E472 into the model's args and trains without them: the plain run's weights bit for bit, the layers never run
    from lane_center.net.model import jtoken as JK
    want = dict(skip_suppress=dict(sigma=0.03, hops=5, m=8, t_short=0.3, t_long=0.2, keep=0.6),
                close_gaps=dict(sigma=0.01, sigma_lo=0.01, gamma=16.0, lo=0.03, lo_long=0.02, t_short=0.3, t_long=0.2, keep=0.6))
    assert JK.DELIVER_LAYERS["skipgap"] == want, "not the layers that E472 measured"
    ran, real_skip, real_gap = [], JK.skip_suppress, JK.close_gaps
    JK.skip_suppress = lambda *a, **k: ran.append("skip") or real_skip(*a, **k)
    JK.close_gaps = lambda *a, **k: ran.append("gap") or real_gap(*a, **k)
    try:
        with Built(T, [w["B"]]):
            T.train(T.parse_args(cli(w, "dl", 1, steps=len(a_["rec"]["h"]), extra=["--deliver-layers", "skipgap"])), runs=tmp, ckpt_every=500)
    finally:
        JK.skip_suppress, JK.close_gaps = real_skip, real_gap
    mdl = torch.load(os.path.join(tmp, "dl", "model.pt"), weights_only=False)
    assert not ran and all(torch.equal(a_[k][x], mdl[k][x]) for k in ("state", "b_state") for x in a_[k]), ("delivering with the layers changes the training", ran[:3])
    net = LN.LaneNet.from_checkpoint(os.path.join(tmp, "dl", "model.pt"))[0]
    assert {k: mdl["args"].get(k) for k in want} == want and (net.head.skip, net.head.gap) == (want["skip_suppress"], want["close_gaps"]), "the model does not deliver with the layers"
    assert not any(k in a_["args"] for k in want), "the model of a plain run holds layers"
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
    # the labels of a run are the ones its record names (D188, D198): `train` hands --gt-splits and --gt-table to the loader, a plain run neither
    with Built(T, [cb]) as bt:
        T.train(T.parse_args(cli(w, "gtp", 1, extra=["--gt-splits", "parting"])), runs=tmp, ckpt_every=500)
        T.train(T.parse_args(cli(w, "gtr", 1, extra=["--gt-table", "refined"])), runs=tmp, ckpt_every=500)
        T.train(T.parse_args(cli(w, "gtn", 1)), runs=tmp, ckpt_every=500)
    assert [(k.get("splits"), k.get("table")) for k in bt.kw] == [("parting", None), (None, "refined"), (None, None)], bt.kw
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


def against_record(ck, row, name):
    """W3: a toy run's model.pt `ck` and last log `row` against RECORDED[name]: the losses to 2e-6 relative (two threads, the numbers of the record: 0.0 apart; the one-thread children of the mutant run: up to 3.5e-7 apart, a float32 sum in another order, so a margin of
    almost 6), the sums of the weights to 1e-6 (one thread: 8e-10 apart); a change of the default path moves them by 1e-3 and more"""
    want = RECORDED[name]
    close = lambda g, x, tol=2e-6: abs(g - x) <= tol * abs(x)  # noqa: E731
    total = lambda sd: sum(float(v.double().abs().sum()) for v in sd.values() if v.dtype.is_floating_point)  # noqa: E731
    assert len(ck["rec"]["h"]) == len(ck["rec"]["b"]) == len(want["h"]) and all(close(g, x) for g, x in zip(ck["rec"]["h"] + ck["rec"]["b"], want["h"] + want["b"])), (name, ck["rec"], want)
    assert close(row["total"], want["total"]) and close(total(ck["state"]), want["head_abs"], 1e-6) and close(total(ck["b_state"]), want["b_abs"], 1e-6), (name, row["total"], total(ck["state"]), total(ck["b_state"]), want)
    assert "curve" not in want or close(row["curve"], want["curve"]), (name, row.get("curve"), want)
    assert not {"curve_w"} & set(row), f"{name}: the ramp's weight is logged although the ramp is off"


def spy_groups(T, tmp, argv, batch, calls=None, tokens=False):
    """`train` of argv on `batch` -> (fit's params, the lr of every optimiser group at each update, the Joint, fit's keyword arguments); `calls` (a list): + the calls of `batches` (their arguments)"""
    from lane_center.training import trainer
    seen, real_fit = dict(lr=[]), trainer.fit

    def fit(model, loss_fn, run, **kw):
        seen["params"], seen["kw"] = kw["params"], kw
        h = register_optimizer_step_pre_hook(lambda opt, a_, k_: seen["lr"].append([g["lr"] for g in opt.param_groups]))
        try:
            return real_fit(model, loss_fn, run, **kw)
        finally:
            h.remove()
    T.T.fit = fit
    try:
        with Built(T, [batch], tokens) as bt:
            T.train(T.parse_args(argv), runs=tmp, ckpt_every=2)
    finally:
        T.T.fit = real_fit
    if calls is not None:
        calls.extend(bt.calls)
    return seen["params"], seen["lr"], bt.joints[0], seen["kw"]


def e456(T, w, tmp):
    """E456 through the trainer, every option off by default: the refusals; the random head (the seeded init that stage 1 draws, neither the head run's weights nor the champion chain's init, its `step` counter 0; what a head run gives otherwise comes from the options); the
    optimiser's groups (the head's lr, B''s node head at its multiple, the pyramid as its own); the ramp of the curve weight (by hand, in the loss, in the log); fit's guard ratio (not passed by default, passed with the option, a changed value refused at a resume);
    a run with the options of the card's arm through `train` and its resume bit for bit; the default path of the
    champion's recipe against recorded numbers (the plain arm: `runs`)"""
    import torch
    nohead = lambda name, steps=2: ["--name", name, "--seed", "0", "--b-run", w["b_dir"], "--train-nodes", "1", "--steps", str(steps), "--bs", "2", "--workers", "0"]  # noqa: E731
    rcli = lambda name, steps=2, extra=(): nohead(name, steps) + ["--head-init", "random", "--none-weight", "0.25"] + list(extra)  # noqa: E731
    rd = lambda n: [json.loads(x) for x in open(os.path.join(tmp, n, "log.jsonl"))]  # noqa: E731
    refuses(lambda: T.parse_args(cli(w, "x", 1, extra=["--head-init", "random", "--none-weight", "0.25"])), "takes no --head-run")
    refuses(lambda: T.parse_args(nohead("x")), "needs one")
    refuses(lambda: T.parse_args(nohead("x") + ["--head-init", "random"]), "needs --none-weight")
    refuses(lambda: T.parse_args(cli(w, "x", 1, extra=["--none-weight", "0.5"])), "go with --head-init random")
    refuses(lambda: T.parse_args(cli(w, "x", 1, extra=["--ident", "e292_a"])), "go with --head-init random")
    refuses(lambda: T.parse_args(cli(w, "x", 0, extra=["--node-lr-mult", "0.1"])), "only with --train-nodes 1")
    refuses(lambda: T.parse_args(rcli("x", extra=["--node-lr-mult", "0"])), "--node-lr-mult")
    refuses(lambda: T.parse_args(rcli("x", extra=["--curve-ramp", "5"])), "only with --curve-weight > 0")
    refuses(lambda: T.parse_args(rcli("x", extra=["--curve-weight", "1", "--curve-ramp", "-1"])), "not negative")
    refuses(lambda: T.parse_args(rcli("x", steps=2, extra=["--curve-weight", "1", "--curve-ramp", "3"])), "not above --steps 2")
    assert T.parse_args(rcli("x", steps=2, extra=["--curve-weight", "1", "--curve-ramp", "2"])).curve_ramp == 2, "a ramp as long as the run is accepted"
    refuses(lambda: T.parse_args(rcli("x", extra=["--guard-ratio", "1.0"])), "--guard-ratio 1.0")
    refuses(lambda: T.parse_args(cli(w, "x", 1, extra=["--guard-ratio", "0.5"])), "--guard-ratio 0.5")
    refuses(lambda: T.parse_args(rcli("x", extra=["--ctx", "road"])), "--ctx attn only")                          # the road tokens start from a stage 1 head and phase R: that pair is not tested
    assert T.parse_args(rcli("x", extra=["--ctx", "attn"])).ctx == "attn", "a random head with the sketch's attention (E462) is accepted"
    # what a head run gives otherwise: the cache, the none weight, the head seed (default --seed: jtoken_train's rule), no file and no sha256 of a head
    a = T.resolve(T.parse_args(rcli("x")), tmp)
    assert a["head_run"] is None and a["head_sha256"] is None and a["ident"] == "e292_a" and a["none_weight"] == 0.25 and a["head_seed"] == 0 and a["b_run"] == w["b_dir"] and a["head_init"] == "random", a
    a = T.resolve(T.parse_args(rcli("x", extra=["--ident", "e273_p", "--head-seed", "5"])), tmp)
    assert a["ident"] == "e273_p" and a["head_seed"] == 5 and a["none_weight"] == 0.25, a
    a = T.resolve(T.parse_args(cli(w, "x", 1)), tmp)
    assert a["head_init"] == "stage1" and a["head_seed"] == 2 and a["ident"] == "e292_a" and a["none_weight"] == 0.25 and a["head_sha256"] == BP.file_sha256(os.path.join(tmp, "h", "model.pt")), a
    assert T.build(a, tmp)[0].head._step_py == 12000, "a stage-1 head keeps its step counter"
    # the random head: the init stage 1 draws for its head seed (`seed_all`, `build_head`), the same every time, not the stage-1 head and not the init of the champion chain (head seed 2 = seed + 2) unless the seed says so; the head's own counter is 0
    ck = torch.load(os.path.join(tmp, "h", "model.pt"), weights_only=False)
    seeded = lambda seed: (T.T.seed_all(seed), LN.build_head(ck["args"]))[1].state_dict()  # noqa: E731
    same = lambda x, y: list(x) == list(y) and all(torch.equal(x[k], y[k]) for k in x)  # noqa: E731
    head = lambda *extra: T.build(T.resolve(T.parse_args(rcli("x", extra=list(extra))), tmp), tmp)[0]  # noqa: E731
    j0, j7, j7b, j2 = head(), head("--head-seed", "7"), head("--head-seed", "7"), head("--head-seed", "2")
    assert same(j7.head.state_dict(), seeded(7)) and same(j7.head.state_dict(), j7b.head.state_dict()) and same(j2.head.state_dict(), seeded(2)), "the random head is the seeded init of build_head"
    assert not same(j0.head.state_dict(), seeded(2)) and not same(j0.head.state_dict(), j7.head.state_dict()), "the default head seed is --seed (0), not the champion chain's 2; another seed, another head"
    assert all(not torch.equal(j.head.proj.weight, ck["state"]["proj.weight"]) and int(j.head.step) == 0 and j.head._step_py == 0 and j.head.live_inputs for j in (j0, j7)), "random: not the stage-1 head, its step counter 0"
    assert T.state_sha256(j7.head.state_dict()) == T.state_sha256(j7b.head.state_dict()) != T.state_sha256(j0.head.state_dict()) and len(T.state_sha256(j0.head.state_dict())) == 64
    start = torch.load(os.path.join(w["b_dir"], "model.pt"))["state"]
    assert all(torch.equal(v, start[k]) for k, v in j7.b.state_dict().items()), "B' is the file's state"
    jm = head("--assign-map", "1")
    assert all(torch.equal(v, jm.b.menc.state_dict()[k]) for k, v in jm.head.amap_enc.state_dict().items()), "a random head's map encoder starts as B''s"
    # the groups: B''s node head at its multiple of the head's lr (fit's `lr_mult`), the pyramid as a third group; one group as before without a multiple
    cb = curve_batch(w)
    # E462: the sketch's attention on a random head (--ctx attn): the head is the no-ctx arm's (the same seed), the context module is there with its start weights, and its start changes nothing: the loss of the first step is the
    # no-ctx arm's bit for bit (every branch ends in a zero-initialised projection); --ctx-rounds 2 builds the second round
    jc = head("--ctx", "attn")
    assert jc.ctx is not None and jc.ctx.mode == "attn" and same(jc.head.state_dict(), j0.head.state_dict()), "random head + --ctx attn: the head is the one of the arm without it"
    assert len(list(head("--ctx", "attn", "--ctx-rounds", "2").ctx.parameters())) > len(list(jc.ctx.parameters())), "two rounds hold more tensors than one"

    def first_loss(extra, poke=False):
        a_ = T.resolve(T.parse_args(rcli("x", extra=extra)), tmp)
        j_ = T.build(a_, tmp)[0]
        run_ = NoRun()
        if poke:                                                                                    # the projection made non-zero: the module is in the path of the loss
            torch.nn.init.normal_(j_.ctx.fuse.out.weight, std=0.05)
        j_.train()
        return float(T.make_loss(run_, j_, a_, T.StepHook(run_, j_))(j_, w["B"])[0])
    assert first_loss([]) == first_loss(["--ctx", "attn"]) == first_loss(["--ctx", "attn", "--ctx-rounds", "2"]), "the context module's zero start: the first loss is the arm without it"
    assert first_loss(["--ctx", "attn"], poke=True) != first_loss([]), "a non-zero projection changes the loss: the module is in the loss's path"
    params, lrs, j, kw = spy_groups(T, tmp, cli(w, "g1", 1, extra=["--lr", "0.001", "--node-lr-mult", "0.1"]), w["B"])
    assert "guard_ratio" not in kw and "guard" not in kw, "without --guard-ratio fit is called as before: its own guard and ratio"
    assert [id(p) for p in params[0]["params"]] == [id(p) for p in j.head.parameters()] and [id(p) for p in params[1]["params"]] == [id(p) for p in j.node_params()] and len(params) == 2, "the head, then B''s node head"
    assert "lr_mult" not in params[0] and params[1].get("lr_mult") == 0.1 and all(len(x) == 2 and abs(x[1] - 0.1 * x[0]) < 1e-15 for x in lrs) and abs(lrs[0][0] - 1e-3) < 1e-15 and abs(lrs[0][1] - 1e-4) < 1e-15, lrs
    params, lrs, j, _ = spy_groups(T, tmp, cli(w, "g3", 1, extra=["--lr", "0.001", "--node-lr-mult", "0.1", "--b-state-from", "bst", "--train-pyr", "1", "--pyr-lr-mult", "0.5"]), w["B"])
    assert len(params) == 3 and [id(p) for p in params[2]["params"]] == [id(p) for p in j.pyr_params()] and params[2].get("lr_mult") == 0.5 and all(abs(x[1] - 0.1 * x[0]) < 1e-15 and abs(x[2] - 0.5 * x[0]) < 1e-15 for x in lrs), lrs
    # the groups with the sketch's modules (D200 merged with E456): a stand-in Joint of real parameters (the head's two tensors and its cross-attention layer, one tensor of the context module, the node head, the pyramid): the head's group leaves the ctx
    # tensors out, they are a group of their own at --ctx-lr-mult, the pyramid last; without ctx the champion's flat list or the pyramid's group, as before
    from types import SimpleNamespace as NS
    mk = lambda: torch.nn.Parameter(torch.zeros(1))  # noqa: E731
    hd, rf, cx, nd, py = [mk(), mk()], [mk()], [mk()], [mk()], [mk()]
    ids = lambda ps: [id(p) for p in ps]  # noqa: E731
    fj = lambda pyr: NS(head=NS(parameters=lambda: iter(hd + rf)), head_params=lambda: hd, ctx_params=lambda: cx + rf, node_params=lambda: nd, pyr_params=lambda: py, nms_params=lambda: [], trainable=lambda: nd + (py if pyr else []))  # noqa: E731
    pa = lambda pyr, ctx, nm=1.0: NS(train_pyr=pyr, ctx=ctx, node_lr_mult=nm, ctx_lr_mult=0.5, pyr_lr_mult=0.25)  # noqa: E731
    assert ids(T.param_groups(fj(0), pa(0, None))) == ids(hd + rf + nd), "no ctx, no pyramid: the champion's flat list"
    g = T.param_groups(fj(1), pa(1, None))
    assert [ids(x["params"]) for x in g] == [ids(hd + rf + nd), ids(py)] and [x.get("lr_mult") for x in g] == [None, 0.25], "the pyramid: its own group"
    g = T.param_groups(fj(0), pa(0, "road"))
    assert [ids(x["params"]) for x in g] == [ids(hd + nd), ids(cx + rf)] and [x.get("lr_mult") for x in g] == [None, 0.5], "ctx: the head without the cross-attention layer, the new modules a group of their own"
    g = T.param_groups(fj(1), pa(1, "road"))
    assert [ids(x["params"]) for x in g] == [ids(hd + nd), ids(cx + rf), ids(py)] and [x.get("lr_mult") for x in g] == [None, 0.5, 0.25], "ctx and the pyramid: head + node head, the new modules, the pyramid"
    g = T.param_groups(fj(0), pa(0, "road", 0.1))
    assert [ids(x["params"]) for x in g] == [ids(hd), ids(nd), ids(cx + rf)] and [x.get("lr_mult") for x in g] == [None, 0.1, 0.5], "ctx and a node multiple: the head, the node head, the new modules"
    # the ramp: weight x min(1, step / ramp) by hand; in the loss of every step (a curve loss of exactly 5 with the graph of the positions) and as `curve_w` in the log; ramp 0: the constant weight, nothing new in the log
    assert [T.curve_weight_at(s, 1.0, 5000) for s in (0, 2500, 5000, 10000)] == [0.0, 0.5, 1.0, 1.0] and [T.curve_weight_at(s, 2.0, 0) for s in (0, 1, 7)] == [2.0] * 3
    real_cl = T.LCV.curve_loss
    T.LCV.curve_loss = lambda out, pos, dirv, lines, sigma=None: (pos.sum() * 0.0 + 5.0, dict(curve=5.0))
    try:
        for ramp, want in ((4, [0.5, 1.0, 1.5, 2.0, 2.0, 2.0]), (0, [2.0] * 3)):
            joint, lf, *_ = direct(T, w, tmp, 1, 1, steps=6, extra=["--curve-weight", "2", "--node-pos", "none"] + (["--curve-ramp", str(ramp)] if ramp else []))
            for cw in want:
                loss, info = lf(joint, cb)
                assert (info.get("curve_w") == cw if ramp else "curve_w" not in info) and abs(float(loss) - info["head"] - info["b_loss"] - cw * 5.0) < 0.05, (ramp, cw, info.get("curve_w"), float(loss))
    finally:
        T.LCV.curve_loss = real_cl
    # a run with the options of the card's arm (random head, lr 1e-3, node head x 0.1, the curve loss ramped over 4 steps, the delivery as the champion): the groups at the head's 1e-3 and the node head's 1e-4, the ramp reaches its weight at step 4, the log names the
    # random start, model.pt (no head run) builds the network, the head's counter is 4; its resume bit for bit with the same recipe, flagged
    arm = ["--lr", "0.001", "--node-lr-mult", "0.1", "--curve-weight", "1.0", "--curve-ramp", "4", "--guard-ratio", "2.0", "--node-pos", "none", "--output-snap", "map", "--deliver-nms", "dir14"]
    params, lrs, j, kw = spy_groups(T, tmp, rcli("arm", 4, arm), cb)
    assert kw.get("guard_ratio") == 2.0 and "guard" not in kw, "--guard-ratio reaches fit's guard_ratio"
    row = rd("arm")[-1]
    assert row["step"] == 4 and row.get("curve_w") == 1.0 and math.isfinite(row["total"]) and math.isfinite(row["curve"]) and len(params) == 2 and len(lrs) == 4, row
    assert abs(lrs[0][0] - 1e-3 * 1 / 1) < 1e-15 and all(abs(x[1] - 0.1 * x[0]) < 1e-15 for x in lrs), lrs                 # warm-up 5 % of 4 steps: one step
    tx = open(os.path.join(tmp, "arm", "train.log"), encoding="utf-8").read()
    assert "head from a random init (seed 0, sha256 of its start state " in tx and "head step 0)" in tx and "node head at lr x 0.1 in its own group" in tx and "ramped linearly from 0 over the first 4 steps" in tx and "loss-spike guard rolls back at 2.0 x the best" in tx, tx[:1500]
    mk = torch.load(os.path.join(tmp, "arm", "model.pt"), weights_only=False)
    assert mk["args"]["head_init"] == "random" and mk["args"]["head_run"] is None and mk["args"]["head_sha256"] is None and int(mk["state"]["step"]) == 4 and mk["args"]["guard_ratio"] == 2.0, mk["args"]
    arm_args = json.load(open(os.path.join(tmp, "arm", "config.json")))["args"]
    T.check_start(arm_args, os.path.join(tmp, "arm"))
    refuses(lambda: T.check_start(dict(arm_args, guard_ratio=3.0), os.path.join(tmp, "arm")), "of another run")
    assert LN.LaneNet.from_checkpoint(os.path.join(tmp, "arm", "model.pt"))[0].head.live_inputs, "model.pt of a random head builds the network"
    # E463: the same arm with the sketch's attention through `train()`: three groups (the head at 1e-3, B''s node head at 1e-4, the context module at the head's lr: ctx_lr_mult 1), the first step's gradient on the zero projection (`ctx_reach`),
    # `fuse_delta` in the log (the card's engagement number: finite, small at the start), the export with `ctx_state` and `ctx_args` read back, a model.pt that builds the network with its module, and a resume of the finished run is refused only for another recipe
    params, lrs, j, kw = spy_groups(T, tmp, rcli("armctx", 4, arm + ["--ctx", "attn"]), cb)
    row = rd("armctx")[-1]
    assert row["step"] == 4 and math.isfinite(row["total"]) and 0.0 < row["fuse_delta"] < 1.0 and row["proj_norm_fuse"] > 0 and "fuse_ratio" not in row, row
    assert len(params) == 3 and [id(p) for p in params[2]["params"]] == [id(p) for p in j.ctx_params()] and all(abs(x[2] - x[0]) < 1e-15 and abs(x[1] - 0.1 * x[0]) < 1e-15 for x in lrs), lrs
    mc = torch.load(os.path.join(tmp, "armctx", "model.pt"), weights_only=False)
    assert mc["args"]["ctx"] == "attn" and mc["args"]["head_init"] == "random" and mc["ctx_args"]["mode"] == "attn" and any(k.startswith("fuse.out.") for k in mc["ctx_state"]), "model.pt names the module and holds its state"
    assert LN.LaneNet.from_checkpoint(os.path.join(tmp, "armctx", "model.pt"))[0].ctx is not None, "model.pt of a random head with the module builds the network with it"
    T.check_start(json.load(open(os.path.join(tmp, "armctx", "config.json")))["args"], os.path.join(tmp, "armctx"))
    refuses(lambda: T.check_start(dict(json.load(open(os.path.join(tmp, "armctx", "config.json")))["args"], ctx_rounds=2), os.path.join(tmp, "armctx")), "of another run")
    with Built(T, [cb]):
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
                T.train(T.parse_args(rcli("arm_rs", 4, arm)), runs=tmp, ckpt_every=2)
                raise AssertionError("the run was not killed")
            except RuntimeError as e:
                assert "killed" in str(e), e
            T.make_loss = real_make
            T.train(T.parse_args(rcli("arm_rs", 4, arm)), runs=tmp, ckpt_every=2)
        finally:
            T.make_loss = real_make
    mr = torch.load(os.path.join(tmp, "arm_rs", "model.pt"), weights_only=False)
    for k in ("state", "b_state"):
        assert all(torch.equal(mk[k][x], mr[k][x]) for x in mk[k]), f"the resumed random-head run is not the straight run ({k})"
    assert mk["rec"] == mr["rec"] and json.load(open(os.path.join(tmp, "arm_rs", "status.json")))["resumed_at"] == [2] and rd("arm_rs")[-1].get("curve_w") == 1.0
    # W3: the champion's recipe (snap and close-token step delivered, no node position loss, the curve loss) against recorded numbers: the options off change nothing
    with Built(T, [cb]):
        T.train(T.parse_args(cli(w, "champ", 1, steps=4, extra=RECORDED["champ"]["extra"])), runs=tmp, ckpt_every=2)
    against_record(torch.load(os.path.join(tmp, "champ", "model.pt"), weights_only=False), rd("champ")[-1], "champ")
    print("E456 through jlive_train: the random head = the seeded init (head seed default --seed, not the champion chain's), step counter 0, no head run; groups head 1e-3 / node head 1e-4 (/ pyramid); the ramp 0 / half / full / full; the card's arm and its resume; "
          "the default path = the recorded numbers", flush=True)


def e457(T, w, tmp):
    """E457 (the one run from the E271 grid head, every option off by default) on the toy: a toy E271 head and B' of its width (`T.B_ARGS`, patched as K is). `e457_start`: the CLI's refusals, the collate of the pixel targets (a known answer), B' at the start (the pyramid = the E271
    head's tensors, everything else and the head the seeded init, the links / map encoder / assigner frozen). `e457_loss`: at one seeded batch the loss = the sum of the parts' losses (the stages' own functions), the ramp step by step, the shield (the head's loss gives the pyramid
    exactly nothing for N steps and then something, the node head gets it in both, B''s own losses train the pyramid under it), the first-step checks, the kill rules. `e457_run`: the gate, a run through `train`, its model.pt accepted by the evaluation's `check_b`, the recipe, the resume"""
    import torch
    from lane_center.net.model import head as GH
    torch.manual_seed(5)
    gh = GH.GridHead(width=16)                                                                  # the toy's E271 head: B' of the toy's width starts from it
    e271 = os.path.join(tmp, "e271", "model.pt")
    os.makedirs(os.path.dirname(e271))
    torch.save(dict(state=gh.state_dict(), args=dict(width=16)), e271)
    real = T.B_ARGS
    T.B_ARGS = dict(width=16, soft_nms=SOFT)
    try:
        e457_start(T, w, tmp, e271, gh)
        e457_loss(T, w, tmp, e271)
        e457_run(T, w, tmp, e271)
    finally:
        T.B_ARGS = real
    print("E457 through jlive_train: the CLI's refusals; the pixel targets' collate; B' at the start = the E271 pyramid + the seeded rest, the head seeded; the loss = the sum of the parts' losses, the ramp, the shield (exactly 0 on the pyramid for N steps, the pixel loss and the node loss "
          "train it), the first-step checks, the kill rules; the gate; the run, its start file, model.pt accepted by check_b, the recipe, the resume", flush=True)


def e457_start(T, w, tmp, e271, gh):
    import torch
    from lane_center.net.prep import lane_gt_data as LD
    one = lambda extra=(): one_cli(e271, "x", 2, extra)  # noqa: E731
    plain = ["--name", "x", "--seed", "0", "--head-init", "random", "--none-weight", "0.25", "--train-nodes", "1", "--train-pyr", "1", "--steps", "2", "--bs", "2", "--workers", "0"]
    for opt in ("--pixel-weight", "--token-ramp", "--pyr-shield"):
        refuses(lambda: T.parse_args(plain + [opt, "1"]), "need --b-init e271")
    refuses(lambda: T.parse_args(plain + ["--e271-from", e271]), "go together")
    refuses(lambda: T.parse_args(plain + ["--b-init", "e271"]), "go together")
    refuses(lambda: T.parse_args(one(["--train-pyr", "0"])), "--train-pyr 1")
    refuses(lambda: T.parse_args(one(["--b-run", w["b_dir"]])), "takes no --head-run, --b-run")
    refuses(lambda: T.parse_args(one(["--ctx", "attn"])), "takes no --head-run, --b-run")
    refuses(lambda: T.parse_args(one(["--tok-sigma", "1"])), "was never built together")
    refuses(lambda: T.parse_args(one(["--head-run", "h"])), "takes no --head-run")
    refuses(lambda: T.parse_args(["--name", "x", "--seed", "0", "--head-run", "h", "--train-nodes", "1", "--train-pyr", "1", "--b-init", "e271", "--e271-from", e271]), "needs --head-init random")
    refuses(lambda: T.parse_args(one(["--pixel-weight", "-1"])), "not negative")
    refuses(lambda: T.parse_args(one(["--token-ramp", "3"])), "not above --steps 2")
    refuses(lambda: T.parse_args(one(["--pyr-shield", "3"])), "not above --steps 2")
    refuses(lambda: T.parse_args(one(["--curve-weight", "1", "--curve-ramp", "2", "--token-ramp", "2"])), "two ramps")
    assert T.parse_args(one(["--curve-weight", "1", "--curve-ramp", "2"])).curve_ramp == 2 and T.parse_args(one(["--token-ramp", "2"])).token_ramp == 2, "one ramp of either kind is accepted"
    a1 = T.parse_args(one(["--pixel-weight", "1", "--token-ramp", "2", "--pyr-shield", "2"]))
    assert (a1.b_init, a1.pixel_weight, a1.token_ramp, a1.pyr_shield) == ("e271", 1.0, 2, 2), "a ramp and a shield as long as the run are accepted"
    off = T.parse_args(cli(w, "x", 1))
    assert (off.b_init, off.e271_from, off.pixel_weight, off.token_ramp, off.pyr_shield) == (None, None, 0.0, 0, 0), "off by default"
    # E478: --centre-width needs the pixel loss and a width above 0; unset, it is no key of the run's args
    refuses(lambda: T.parse_args(plain + ["--centre-width", "0.5"]), "only with --pixel-weight")
    refuses(lambda: T.parse_args(one(["--pixel-weight", "1", "--centre-width", "0"])), "above 0")
    assert off.centre_width is None and "centre_width" not in T.resolve(T.parse_args(one(["--pixel-weight", "1"])), tmp), "unset: the args of before the option"
    assert T.resolve(T.parse_args(one(["--pixel-weight", "1", "--centre-width", "0.5"])), tmp)["centre_width"] == 0.5
    # E469: the same for the widths and the appended context: unset, no key of the run's args; set, the keys (a list of levels for the context)
    e469 = ("node_d", "head_d", "head_ffn", "ctx_append")
    assert not set(e469) & set(T.resolve(T.parse_args(one()), tmp)), "unset: the args of before the options"
    got = T.resolve(T.parse_args(one(["--node-d", "32", "--head-d", "32", "--head-ffn", "40", "--ctx-append", "4,8"])), tmp)
    assert [got[k] for k in e469] == [32, 32, 40, [4, 8]], [got.get(k) for k in e469]
    # the pixel targets of a batch: a known answer (centre points padded with 1e4, tangents with 0, m05 the real points), and the live loader's collate hands them on as `pixels`
    p1, p2 = toy_pixels(1, 3), toy_pixels(2, 5)
    got = LD.collate_pixels([p1, p2])
    assert sorted(got) == ["events1", "g05", "lines_dist", "lines_mask", "m05", "road2", "t05"] and got["g05"].shape == (2, 5, 2), sorted(got)
    assert torch.equal(got["g05"][0, :3], p1["g05"]) and bool((got["g05"][0, 3:] == 1e4).all()) and torch.equal(got["g05"][1], p2["g05"]) and bool((got["t05"][0, 3:] == 0).all()), "the centre points are padded with 1e4, the tangents with 0"
    assert torch.equal(got["m05"], torch.tensor([[1.0, 1, 1, 0, 0], [1, 1, 1, 1, 1]])) and torch.equal(got["road2"], torch.stack([p1["road2"], p2["road2"]])) and torch.equal(got["lines_mask"][1], p2["lines_mask"]), "m05 marks the real points, the maps are stacked"
    live = LLD.collate([dict(it, pix=p) for it, p in zip(w["items"][2:], (p1, p2))])
    assert sorted(live["pixels"]) == sorted(got) and all(torch.equal(live["pixels"][k], got[k]) for k in got) and "pixels" not in w["B"], "the live loader's batch holds the pixel targets as `pixels` (and only when they are asked for)"
    # the start: no base B' (no b_run, no b_sha256 key: the evaluation's `check_b` reads that key), the E271 file's sha256, the run's own start file as b_state_from
    a = T.resolve(T.parse_args(one()), tmp)
    assert "b_sha256" not in a and a["b_run"] is None and a["head_sha256"] is None and a["b_state_from"] == "x/start" and a["b_state_sha256"] is None and a["ident"] == "e292_a", a
    assert a["e271_sha256"] == BP.file_sha256(e271) and T.start_path(tmp, "x") == os.path.join(tmp, "x", "start", "model.pt")
    joint, b_args = T.build(a, tmp)
    assert b_args == dict(width=16, soft_nms=SOFT) and joint.head._step_py == 0 and joint.head.live_inputs, (b_args, joint.head._step_py)
    assert joint.e271_tensors == len(gh.state_dict()) - 2, "every tensor of the E271 head but out.weight / out.bias gave the pyramid its start"
    sd = gh.state_dict()
    for what, bad in (("a tensor of another shape", dict(sd, **{"e1.0.weight": sd["e1.0.weight"][:-1]})), ("a tensor of another name", {("x" + k if k == "stem.0.weight" else k): v for k, v in sd.items()})):
        path = os.path.join(tmp, "e271_bad", "model.pt")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(dict(state=bad, args=dict(width=16)), path)
        refuses(lambda: T.build(T.resolve(T.parse_args(one_cli(path, "x", 2)), tmp), tmp), "body tensors of the E271 head fit B''s pyramid")
    gs, ps, sb = gh.state_dict(), joint.b.pyr.state_dict(), joint.b.state_dict()
    body = [k for k in gs if k in ps and ps[k].shape == gs[k].shape]
    assert len(body) > 30 and all(torch.equal(ps[k], gs[k]) for k in body) and torch.equal(ps["centre1.weight"][:6], gs["out.weight"]) and torch.equal(ps["centre1.bias"][:6], gs["out.bias"]), "the pyramid starts as the E271 head"
    T.T.seed_all(0)
    ref = LN.build_b(dict(width=16, soft_nms=SOFT)).state_dict()                                  # what stage 0 builds for seed 0
    loaded = lambda k: k.startswith("pyr.") and (k[4:] in body or k.startswith("pyr.centre1."))  # noqa: E731
    assert all(torch.equal(sb[k], ref[k]) for k in sb if not loaded(k)) and torch.equal(sb["pyr.centre1.weight"][6:], ref["pyr.centre1.weight"][6:]), "the node head, the links, the map encoder, the assigner and the rest of the pyramid are the seeded init"
    assert all(not torch.equal(sb["pyr." + k], ref["pyr." + k]) for k in body if gs[k].dim() > 1), "the E271 head's weights replaced the init"
    ck = torch.load(os.path.join(tmp, "h", "model.pt"), weights_only=False)
    seeded = (T.T.seed_all(0), LN.build_head(ck["args"]))[1].state_dict()
    assert list(seeded) == list(joint.head.state_dict()) and all(torch.equal(joint.head.state_dict()[k], seeded[k]) for k in seeded), "the head is the seeded init"
    trained = {n for n, p in joint.named_parameters() if p.requires_grad}
    assert all(n.startswith(("head.", "b.nodes.", "b.pyr.")) for n in trained) and joint.pyr_params() and joint.node_params() and not any(p.requires_grad for n, p in joint.named_parameters() if n.startswith(("b.links.", "b.menc.", "b.asg."))), \
        "the head, B''s node head and B''s pyramid train; B''s link, map-encoder and assignment heads are frozen"
    refuses(lambda: T.build(dict(a, e271_sha256="0" * 64), tmp), "changed since")
    # E467: --b-init random: the same one run with no stored network: no --e271-from, no E271 sha, all of B' (the pyramid too) the seeded init, the same tensors trained
    refuses(lambda: T.parse_args(random_cli(e271, "x", 2, ["--e271-from", e271])), "go together")
    refuses(lambda: T.parse_args(random_cli(e271, "x", 2, ["--train-pyr", "0"])), "--train-pyr 1")
    ar = T.resolve(T.parse_args(random_cli(e271, "x")), tmp)
    assert ar["b_init"] == "random" and ar["e271_from"] is None and ar["e271_sha256"] is None and "b_sha256" not in ar and ar["b_run"] is None and ar["b_state_from"] == "x/start", ar
    try:
        jr = T.build(ar, tmp)[0]
    except Exception as e:                                                                      # a random start that reads a file it was not given fails here, by assertion (a mutant is "killed", not "crashed")
        raise AssertionError(f"the random start does not build: {e!r}") from None
    assert jr.e271_tensors is None and all(torch.equal(jr.b.state_dict()[k], ref[k]) for k in ref), "random: all of B', the pyramid too, is the seeded init"
    assert {n for n, p in jr.named_parameters() if p.requires_grad} == trained, "random: the same tensors train"


def e457_loss(T, w, tmp, e271):
    import copy
    import torch
    from lane_center.net.loss import curves as LCV
    from lane_center.net.loss import loss_jtoken as LJK
    cb = curve_batch(w, pixels=True)
    one = lambda name, steps, extra: one_cli(e271, name, steps, ["--curve-weight", "1.0", "--node-pos", "none"] + list(extra))  # noqa: E731
    # one seeded batch: the loss of a step is the sum of the parts' losses, each by the stage's own function, with the ramp's weight on the head's terms; the ramp 0 -> 1 over 4 steps, then 1; ramp 0: constant 1
    for ramp in (4, 0):
        joint, lf, hook, run, args = direct_one(T, tmp, one("l", 50, ["--pixel-weight", "0.5", "--token-ramp", str(ramp)]))
        ref = copy.deepcopy(joint)
        Pr = ref.pyramid(cb["x"])
        no, tk = ref.tokens(cb["x"], P=Pr)
        lbatch = ref.labelled(tk, cb["table"], cb["token"], cb["row"], gate=False)
        out = ref.head(LLD.head_inputs(tk))
        lh, lb = LJK.jtoken_loss(out, lbatch, none_weight=0.25)[0], LQG.node_loss(no, cb["targets"], pos="none")[0]
        lpx, lc = LQG.pixel_loss(Pr, cb["pixels"])[0], LCV.curve_loss(out, tk["pos"], tk["dirv"], cb["lines"])[0]
        for step in range(1, 7):
            hw = min(1.0, step / ramp) if ramp else 1.0
            loss, info = lf(joint, cb)
            want = hw * lh + lb + 0.5 * lpx + hw * lc
            assert loss.requires_grad and abs(float(loss) - float(want)) <= 1e-6 * abs(float(want)), f"ramp {ramp} step {step}: the loss {float(loss)} is not {hw} x the head's loss {float(lh)} + B''s node loss {float(lb)} + 0.5 x the pixel loss {float(lpx)} + {hw} x the curve loss {float(lc)}"
            assert (info["head_w"] == hw if ramp else "head_w" not in info) and "shield" not in info and "px_centre" in info, (ramp, step, sorted(info))
            assert abs(info["px"] - float(lpx)) <= 1e-5 * float(lpx) and abs(info["head"] - float(lh)) <= 1e-5 * float(lh) and abs(info["b_loss"] - float(lb)) <= 1e-5 * float(lb), (info["px"], float(lpx), info["head"], float(lh))
    # E478: --centre-width is the sigma of the centre map's soft target in the step's pixel loss; without it the loss is the one of 1 m
    joint, lf, hook, run, args = direct_one(T, tmp, one("c", 50, ["--pixel-weight", "0.5", "--centre-width", "0.5"]))
    Pr = copy.deepcopy(joint).pyramid(cb["x"])
    wide, narrow = float(LQG.pixel_loss(Pr, cb["pixels"])[0]), float(LQG.pixel_loss(Pr, cb["pixels"], centre_width=0.5)[0])
    assert float(LQG.pixel_loss(Pr, cb["pixels"], centre_width=1.0)[0]) == wide and abs(narrow - wide) > 1e-5 * wide, (wide, narrow, "1 m is the default, 0.5 m is another loss")      # the toy net's total moves by ~3e-4 only (the other terms dominate); the known answer below pins the sigma on the soft-target terms themselves
    info = lf(joint, cb)[1]
    assert abs(info["px"] - narrow) <= 1e-5 * narrow, f"--centre-width 0.5: the step's pixel loss {info['px']} is not the one at 0.5 m {narrow} (at 1 m: {wide})"
    # a known answer that does not go through pixel_loss: the width is the sigma of the centre map's soft target (BCE, soft Dice, direction weight) and of nothing else
    import torch.nn.functional as F
    from lane_center.net.prep import targets as TG
    P, px = {k: v.detach() for k, v in Pr.items()}, cb["pixels"]
    d = TG.cell_targets(px["g05"].float(), px["t05"].float(), n=P["centre1"].shape[-1])[0]
    want_p = float(F.binary_cross_entropy_with_logits(P["centre1"][:, 0].float(), torch.exp(-d * d / (2 * 0.5 ** 2))))
    seen, real = [], LQG.GL.grid_loss

    def spy(*a, **k):
        res = real(*a, **k)
        seen.append((k, res[1]))
        return res
    LQG.GL.grid_loss = spy
    try:
        LQG.pixel_loss(P, px, centre_width=0.5)
        LQG.pixel_loss(P, px)
    finally:
        LQG.GL.grid_loss = real
    (k05, i05), (k1, i1) = seen
    assert k05.get("sigma") == 0.5 and "sigma" not in k1 and abs(i05["p"] - want_p) <= 1e-5 * want_p, (k05, k1, i05["p"], want_p, "the width is not the sigma of the soft target")
    assert all(i05[x] != i1[x] for x in ("p", "dice", "dir")) and all(i05[x] == i1[x] for x in ("off", "cov", "prec", "bud")), (i05, i1)
    # the shield, with B''s node loss and the pixel loss at weight 0 (as test_e2e_reach): the head's terms (its loss and the curve loss) give the pyramid exactly nothing for the first N steps and something after, the node head gets them in both
    sh = 3
    joint, lf, hook, run, args = direct_one(T, tmp, one("s", 50, ["--b-weight", "0", "--pyr-shield", str(sh)]))
    for step in range(1, sh + 3):
        joint.zero_grad(set_to_none=True)
        loss, info = lf(joint, cb)
        loss.backward()
        g_pyr, g_node = T._norm([p.grad for p in joint.pyr_params()]), T._norm([p.grad for p in joint.node_params()])
        assert info["shield"] == float(step <= sh) and g_node > 0, (step, info["shield"], g_node)
        assert g_pyr == 0.0 if step <= sh else (g_pyr > 0 and math.isfinite(g_pyr)), f"step {step}: the head's gradient on the pyramid is {g_pyr} (exactly 0 up to step {sh}, then above 0)"
    assert any("--pyr-shield 3: the head's loss gives B''s pyramid no gradient (norm 0)" in x for x in run.lines) and joint.b.pyr.lines05.weight.grad is None, "no loss reaches the auxiliary lines05 here"
    # under the shield B''s own node loss trains the pyramid: its gradient is the node loss's alone (the head's loss and the curve loss add nothing); the pixel loss trains lines05, which nothing else reaches
    joint, lf, hook, run, args = direct_one(T, tmp, one("s1", 50, ["--pyr-shield", str(sh)]))
    ref = copy.deepcopy(joint)
    want = torch.autograd.grad(LQG.node_loss(ref.tokens(cb["x"], P=ref.pyramid(cb["x"]))[0], cb["targets"], pos="none")[0], ref.pyr_params(), allow_unused=True)
    lf(joint, cb)[0].backward()
    assert T._norm(want) > 0 and all((p.grad is None and g is None) or torch.allclose(p.grad, g, rtol=1e-4, atol=1e-7) for p, g in zip(joint.pyr_params(), want)), "under the shield the pyramid's gradient is B''s node loss's alone"
    assert any("B''s node loss gives B''s pyramid a gradient of norm" in x for x in run.lines)
    joint, lf, *_ = direct_one(T, tmp, one("sp", 50, ["--b-weight", "0", "--pixel-weight", "1.0", "--pyr-shield", str(sh)]))
    lf(joint, cb)[0].backward()
    assert joint.b.pyr.lines05.weight.grad is not None and float(joint.b.pyr.lines05.weight.grad.abs().sum()) > 0, "the pixel loss reaches lines05 (and the pyramid under the shield)"
    # the first step's checks: a head's branch that reads the attached pyramid although the shield holds is refused; so is a node loss that does not reach the pyramid
    joint, lf, *_ = direct_one(T, tmp, one("k1", 50, ["--pyr-shield", str(sh)]))
    attached, tokens = joint.pyramid(cb["x"]), joint.tokens
    joint.tokens = lambda x, K=None, f2=False, float32=True, P=None: tokens(x, P=attached)
    kills(lambda: lf(joint, cb), "although --pyr-shield 3 cuts it")
    del joint.tokens
    joint, lf, *_ = direct_one(T, tmp, one("k2", 50, []))
    real_nl = LQG.node_loss
    LQG.node_loss = lambda no, tg, pos=None: (no["e"].detach().float().mean() + 0.0 * sum(p.sum() for p in joint.node_params()), {})
    try:
        kills(lambda: lf(joint, cb), "B''s node loss gives B''s pyramid no gradient")
    finally:
        LQG.node_loss = real_nl
    # a node head at its init makes no valid token: the head's loss is an empty sum (0), its first-step checks wait (no kill), the first step with a token does them; the head's update-norm rule waits for tokens too
    joint, lf, hook, run, args = direct_one(T, tmp, one("n", 50, ["--pyr-shield", "2"]), tokens=False)
    loss, info = lf(joint, cb)
    assert math.isfinite(float(loss)) and info["head"] == 0.0 and info["n_valid"] == 0.0 and hook.cur["tokens"] is False and not any("gives B''s" in x for x in run.lines), (info["head"], info["n_valid"], run.lines)
    plant_tokens(joint)
    loss, info = lf(joint, cb)
    assert info["n_valid"] > 0 and info["head"] > 0 and hook.cur["tokens"] and any("step 2: the head's loss gives B''s node head a gradient" in x for x in run.lines) and any("step 2: --pyr-shield 2: the head's loss gives B''s pyramid no gradient" in x for x in run.lines), run.lines
    joint, lf, hook, run, args = direct_one(T, tmp, one("n2", 50, []), tokens=False)
    opt = torch.optim.AdamW(list(joint.head.parameters()), lr=1e-4)
    for p in joint.head.parameters():
        p.grad = torch.zeros_like(p)
    hook.cur = dict(i=100, info={}, gb=None, logged=True, tokens=False)
    hook(opt, (), {})
    hook.cur = dict(i=100, info={}, gb=None, logged=True, tokens=True)
    kills(lambda: hook(opt, (), {}), "not learning")
    # a LabelOverflow step of the one-run mode trains B' on its own terms (the node loss and the pixel loss do not read the labels), leaves the head's terms out and is no kill where the relative rules would fire on the record
    # (`verdict` is told the mode; PMAX -1: every frame is over the cap, also one without a target pair); with both of B''s weights 0 nothing is left to train and the step is skipped as before
    pmax, LC.PMAX = LC.PMAX, -1
    try:
        joint, lf, hook, run, args = direct_one(T, tmp, one("o", 50, ["--pixel-weight", "1.0", "--token-ramp", "4"]))
        ref = copy.deepcopy(joint)
        no, tk = ref.tokens(cb["x"], P=ref.pyramid(cb["x"]))
        want = float(LQG.node_loss(no, cb["targets"], pos="none")[0]) + float(LQG.pixel_loss(ref.pyramid(cb["x"]), cb["pixels"])[0])
        joint.rec = dict(b=[1.0] * 399, h=[1.0] * 399, overflow=[], cov=[], nact=[])                       # the default rules would stop this record: B's loss far above 1.2 x its start mean
        loss, info = lf(joint, cb)
        assert math.isfinite(float(loss)) and loss.requires_grad and abs(float(loss) - want) <= 1e-5 * want and joint.rec["overflow"] == [400] and info["overflow"] == 1.0 and abs(info["b_loss"] + info["px"] - want) <= 1e-5 * want, (float(loss), want, info)
        assert math.isfinite(joint.rec["b"][-1]) and joint.rec["b"][-1] == info["b_loss"] and joint.rec["nact"][-1] > 0 and math.isnan(joint.rec["h"][-1]) and any("the head's terms skipped, B''s own terms trained" in x for x in run.lines), (joint.rec["b"][-1], run.lines[-2:])
        joint.zero_grad(set_to_none=True)
        loss.backward()
        assert T._norm([p.grad for p in joint.pyr_params()]) > 0 and T._norm([p.grad for p in joint.node_params()]) > 0 and all(p.grad is None for p in joint.head.parameters()), "B' is trained on an overflow step, the head is not"
        joint, lf, *_ = direct_one(T, tmp, one("o2", 50, ["--b-weight", "0"]))
        loss, info = lf(joint, cb)
        assert math.isnan(float(loss)) and joint.rec["overflow"] == [1] and sorted(info) == ["overflow"], "nothing of B' is in the loss: the step is skipped"
        joint, lf, *_ = direct_one(T, tmp, one("o3", 5000, ["--pixel-weight", "1.0", "--token-ramp", "4000"]))
        joint.rec = dict(b=[1.0] * 299, h=[1.0] * 299, overflow=list(range(101, 131)), cov=[], nact=[])                  # 31 of the 200 steps since step 100 (15 %): the 1 % rule would stop it, the loose bound inside the ramp does not
        lf(joint, cb)
        joint, lf, *_ = direct_one(T, tmp, one("o4", 5000, ["--token-ramp", "4000"]))
        joint.rec = dict(b=[1.0] * 399, h=[1.0] * 399, overflow=list(range(101, 300)), cov=[], nact=[])                  # inside the ramp 199 of 299 steps since step 100 (66 %): killed
        kills(lambda: lf(joint, cb), "inside the ramp")
    finally:
        LC.PMAX = pmax
    # the kills that do not compare with steps 1 - 200, through the step: no valid token in 1000 steps (a node head at its init, a record of 999 steps without an active cell); B's loss above 1.5 x its lowest 200-step mean
    joint, lf, *_ = direct_one(T, tmp, one("t0", 2000, []), tokens=False)
    joint.rec = dict(b=[1.0] * 999, h=[1.0] * 999, overflow=[], cov=[], nact=[0.0] * 999)
    T.GATE_EVERY = 10 ** 9                                                                      # (step 1000 is a gate step: the gate is tested in e457_run, not read here)
    try:
        kills(lambda: lf(joint, cb), "the node head made no valid token in 1000 steps")
    finally:
        T.GATE_EVERY = 1000
    joint, lf, *_ = direct_one(T, tmp, one("t1", 2000, []))
    joint.rec = dict(b=[1.0] * 700, h=[1.0] * 700, overflow=[], cov=[], nact=[100.0] * 700)
    kills(lambda: lf(joint, cb), "B''s node loss blew up")
    # the kill rules relative to steps 1 - 200 are off in this mode: the default mode kills this record (B's loss on the toy is far above 1.2 x its start mean of 1: `steps_by_hand`)
    joint, lf, *_ = direct_one(T, tmp, one("k", 600, []))
    joint.rec = dict(b=[1.0] * 399, h=[1.0] * 399, overflow=[], cov=[], nact=[])
    lf(joint, cb)


def e457_run(T, w, tmp, e271):
    import torch
    from lane_center.evaluation import lane_dump as DU
    from lane_center.net.prep.errors import LaneError
    from lane_center.training.train import qgates as QGt
    cb = curve_batch(w, pixels=True)
    rd = lambda n: [json.loads(x) for x in open(os.path.join(tmp, n, "log.jsonl"))]  # noqa: E731
    seen, real_gate = [], QGt.gate

    def fake_gate(model, phase, ref, n=150, prec_min=None, rec_min=None, log=print, workers=2, fit_n=300, pos="l1"):
        """stage 0's gate as `gate_row` calls it: records the call, leaves the model in eval mode (as the real one does until it restores its mode) and draws from the torch RNG (its loader's seed)"""
        seen.append(dict(model=model, phase=phase, ref=ref, n=n, autocast=torch.is_autocast_enabled("cpu")))
        was = model.training
        model.eval()
        torch.rand(3)
        model.train(was)
        return dict(node_f1=0.5, node_prec_2m=0.6, node_rec_2m=0.7, e271_f1=0.9, **{"pass": True})
    # E467: `gate(model, 3, NO_REF)` reads the node gate with no E271 head; a path is read as the head it names
    got, real_nodes, real_reference = [], QGt.GATES[3], QGt.reference
    QGt.GATES[3] = lambda model, ref, n, workers, **kw: got.append(ref) or {"pass": True, "why": ""}
    QGt.reference = lambda path, *a, **k: "the head of " + path
    try:
        assert QGt.gate(torch.nn.Linear(1, 1), 3, QGt.NO_REF)["pass"] and QGt.gate(torch.nn.Linear(1, 1), 3, "a.pt")["pass"] and got == [None, "the head of a.pt"], got
    finally:
        QGt.GATES[3], QGt.reference = real_nodes, real_reference
    # E467: the real `gate_nodes` behind NO_REF, on a batch of two nodes that the "model" answers exactly: finite numbers, no E271 comparison, no E271 read-out
    from lane_center.net.model import qnodes as QN
    n, c = QN.N, QN.cell_centres("cpu")[0]
    at = torch.zeros(1, n, n, dtype=torch.bool)
    at[0, 10, 10] = at[0, 20, 30] = True
    vb = dict(x=torch.zeros(1, 1), g05=c[:, at[0]].T[None].clone(), m05=torch.ones(1, 2), exists=at.float(), offset=torch.zeros(1, 2, n, n), dirv=torch.zeros(1, 2, n, n), flags=torch.zeros(1, 8, n, n))

    class Exact(torch.nn.Linear):
        def forward(self, b, upto=None):
            return dict(no=dict(e=at.float() * 20.0 - 10.0, pos=c[None].clone(), flags=torch.full((1, 8, n, n), -10.0)))

    def no_e271(*a, **k):
        raise AssertionError("the gate with NO_REF read the E271 head")
    real_vb, real_f1 = QGt.val_batches, QGt.e271_vertex_f1
    QGt.val_batches, QGt.e271_vertex_f1 = lambda *a, **k: [vb], no_e271
    try:
        res = QGt.gate(Exact(1, 1), 3, QGt.NO_REF, 1)
    finally:
        QGt.val_batches, QGt.e271_vertex_f1 = real_vb, real_f1
    assert res["pass"] and res["node_f1"] > 0.99 and res["node_prec_2m"] == 1.0 and res["node_rec_2m"] == 1.0 and math.isnan(res["e271_f1"]) and "not compared" in res["why"], res
    QGt.gate = fake_gate
    try:
        # the gate: the call, float32 in the trainer's autocast, the modes and the RNG put back, NaN where it cannot be read
        joint, lf, hook, run, args = direct_one(T, tmp, one_cli(e271, "g", 3, ["--curve-weight", "1.0", "--node-pos", "none"]))
        s0, h0 = torch.get_rng_state(), joint.head._step_py
        with torch.autocast("cpu", dtype=torch.bfloat16):
            row = T.gate_row(joint, args, run)
        assert row == dict(gate_node_f1=0.5, gate_node_prec_2m=0.6, gate_node_rec_2m=0.7), row
        assert len(seen) == 1 and seen[0]["model"] is joint.b and seen[0]["phase"] == 3 and seen[0]["ref"] == e271 and seen[0]["n"] == 150 and not seen[0]["autocast"], (len(seen), seen[0]["phase"], seen[0]["autocast"])
        assert torch.equal(torch.get_rng_state(), s0) and joint.training and joint.b.nodes.training and not joint.b.training and joint.head._step_py == h0, "the gate puts the modes, the RNG and the head's step counter back"
        QGt.gate = lambda *a, **k: {"pass": False, "why": "gate could not be read: x"}
        assert all(math.isnan(v) for v in T.gate_row(joint, args, run).values()), "an unreadable gate gives NaN"
        QGt.gate = fake_gate
        seen.clear()
        T.GATE_EVERY = 2                                                                         # steps 2 and 3 (the last): the gate rows in the step's info, not in step 1
        try:
            for i in (1, 2, 3):
                info = lf(joint, cb)[1]
                assert ("gate_node_f1" in info) == (i in (2, 3)) and (i == 1 or (info["gate_node_prec_2m"] == 0.6 and info["gate_node_rec_2m"] == 0.7)), (i, sorted(info))
        finally:
            T.GATE_EVERY = 1000
        assert len(seen) == 2 and any("step 3: node gate on 150 VAL frames (B' after 2 updates)" in x for x in run.lines), (len(seen), run.lines[-3:])
        # a run through `train`: the card's arm in miniature (the pixel loss, the ramp, the shield, the delivered steps); the groups, the loader's arguments, the log, the gate at the last step
        seen.clear()
        arm = ["--lr", "0.0005", "--curve-weight", "1.0", "--node-pos", "none", "--pixel-weight", "1.0", "--token-ramp", "3", "--pyr-shield", "2", "--output-snap", "map", "--deliver-nms", "dir14"]
        calls = []
        params, lrs, j, kw = spy_groups(T, tmp, one_cli(e271, "e457_one", 4, arm), cb, calls, tokens=True)
        assert len(seen) == 1 and calls[0][0][3] is None and calls[0][1].get("pixels") is True and calls[0][1].get("lines") is True, (len(seen), calls)
        assert len(params) == 2 and [id(p) for p in params[0]["params"]] == [id(p) for p in list(j.head.parameters()) + j.node_params()] and [id(p) for p in params[1]["params"]] == [id(p) for p in j.pyr_params()], "head + node head, then the pyramid"
        assert "lr_mult" not in params[0] and params[1].get("lr_mult") == 1.0 and all(len(x) == 2 and abs(x[1] - x[0]) < 1e-15 for x in lrs) and abs(lrs[0][0] - 5e-4) < 1e-15, lrs
        rows = rd("e457_one")
        assert [r["step"] for r in rows] == [4] and all(math.isfinite(rows[-1][k]) for k in ("total", "px", "px_centre", "px_lines", "px_events", "px_road", "head_w", "shield", "curve")), rows
        assert (rows[-1]["head_w"], rows[-1]["shield"], rows[-1]["gate_node_f1"], rows[-1]["gate_node_prec_2m"], rows[-1]["gate_node_rec_2m"]) == (1.0, 0.0, 0.5, 0.6, 0.7), rows[-1]
        tx = open(os.path.join(tmp, "e457_one", "train.log"), encoding="utf-8").read()
        for text in ("jlive arm s4 + pyramid: head from a random init", "B' built as stage 0 builds it", "its pyramid from the E271 head", " tensors, sha256 ", "E457 one run from the E271 grid head", "ramped over the first 3 steps", "shielded from the head's loss for the first 2 steps",
                     "--pyr-shield 2: the head's loss gives B''s pyramid no gradient (norm 0)", "B''s node loss gives B''s pyramid a gradient of norm", "step 4: node gate on 150 VAL frames (B' after 3 updates)"):
            assert text in tx, (text, tx[:2500])
        # a run from the node head's init (no valid token in the first steps): the head's loss is 0, nothing is killed, model.pt is written
        with Built(T, [cb]):
            T.train(T.parse_args(one_cli(e271, "e457_nt", 2, ["--curve-weight", "1.0", "--node-pos", "none", "--pixel-weight", "1.0", "--pyr-shield", "1"])), runs=tmp, ckpt_every=2)
        last = rd("e457_nt")[-1]
        assert last["step"] == 2 and last["head"] == 0.0 and last["n_valid"] == 0.0 and math.isfinite(last["total"]) and last["px"] > 0 and not os.path.exists(os.path.join(tmp, "e457_nt", "KILLED")) and os.path.exists(os.path.join(tmp, "e457_nt", "model.pt")), last
        # every step a LabelOverflow (the pair cap -1: every frame is over it): B' trains on its own terms (the pyramid and the node head move), the head's tensors stay as they were, nothing is skipped or killed
        pmax, LC.PMAX = LC.PMAX, -1
        try:
            with Built(T, [cb], tokens=True) as bt:
                T.train(T.parse_args(one_cli(e271, "e457_ov", 4, ["--curve-weight", "1.0", "--node-pos", "none", "--pixel-weight", "1.0"])), runs=tmp, ckpt_every=2)
        finally:
            LC.PMAX = pmax
        mo = torch.load(os.path.join(tmp, "e457_ov", "model.pt"), weights_only=False)
        so = torch.load(T.start_path(tmp, "e457_ov"), weights_only=False)["b_state"]
        init = T.build(T.resolve(T.parse_args(one_cli(e271, "e457_ov", 4)), tmp), tmp)[0].head.state_dict()
        assert mo["rec"]["overflow"] == [1, 2, 3, 4] and all(math.isfinite(x) for x in mo["rec"]["b"]) and not os.path.exists(os.path.join(tmp, "e457_ov", "KILLED")), mo["rec"]
        assert {k.split(".")[0] for k in so if not torch.equal(so[k], mo["b_state"][k])} == {"pyr", "nodes"} and all(torch.equal(mo["state"][k], init[k]) for k in init if k != "step"), "B' moved on its own terms, the head did not"
        # model.pt: the one run's args (no base B', the start file named), the start file = B' as it started, only the pyramid and the node head moved, the evaluation's `check_b` accepts it (and refuses a frozen tensor that moved)
        mk = torch.load(os.path.join(tmp, "e457_one", "model.pt"), weights_only=False)
        sp = T.start_path(tmp, "e457_one")
        start = torch.load(sp, weights_only=False)["b_state"]
        a = mk["args"]
        assert a["b_init"] == "e271" and "b_sha256" not in a and a["b_run"] is None and a["b_state_from"] == "e457_one/start" and a["b_state_sha256"] == BP.file_sha256(sp) and a["e271_sha256"] == BP.file_sha256(e271), a
        assert mk["b_args"] == dict(width=16, soft_nms=SOFT) and {k.split(".")[0] for k in start if not torch.equal(start[k], mk["b_state"][k])} == {"pyr", "nodes"}, "only the pyramid and the node head moved from the start"
        assert LN.LaneNet.from_checkpoint(os.path.join(tmp, "e457_one", "model.pt"))[0].b.pyr is not None, "model.pt builds the network (B' of the toy's width, its state complete)"

        def evaluator_accepts(ck):
            try:
                DU.check_b(dict(b_source=DU.b_shas(ck["b_state"])), ck, DU.cache_kw(ck["args"]), tmp)
            except LaneError as e:
                raise AssertionError(f"the evaluation's check_b refuses the run: {e}") from None
        evaluator_accepts(mk)
        moved = dict(mk["b_state"], **{next(k for k in start if k.startswith("links.")): mk["b_state"][next(k for k in start if k.startswith("links."))] + 1.0})
        refuses(lambda: evaluator_accepts(dict(mk, b_state=moved)), "outside its node head and pyramid")
        # E467: a run from a random init through `train`: the gate without an E271 head, the log, model.pt accepted by check_b
        jg, _, _, rung, argsg = direct_one(T, tmp, random_cli(e271, "gr", 3, ["--curve-weight", "1.0", "--node-pos", "none"]))
        seen.clear()
        T.gate_row(jg, argsg, rung)
        assert seen[-1]["ref"] == QGt.NO_REF, seen[-1]["ref"]
        with Built(T, [cb]):
            T.train(T.parse_args(random_cli(e271, "e467_rnd", 2, ["--curve-weight", "1.0", "--node-pos", "none", "--pixel-weight", "1.0", "--centre-width", "0.5"])), runs=tmp, ckpt_every=2)
        mr = torch.load(os.path.join(tmp, "e467_rnd", "model.pt"), weights_only=False)
        assert mr["args"]["b_init"] == "random" and mr["args"]["e271_sha256"] is None and math.isfinite(rd("e467_rnd")[-1]["total"]), mr["args"]["b_init"]
        evaluator_accepts(mr)
        tr = open(os.path.join(tmp, "e467_rnd", "train.log"), encoding="utf-8").read()
        assert "no stored network" in tr and "E467 one run from a random init" in tr and "from the E271" not in tr, tr[:2000]
        # E478 through `train`: the line in the log, the width in the exported args; a run without the option holds no such key
        assert "centre-line target at sigma 0.5 m" in tr and mr["args"]["centre_width"] == 0.5 and "centre_width" not in torch.load(os.path.join(tmp, "e457_one", "model.pt"), weights_only=False)["args"], mr["args"].get("centre_width")
        # the recipe: the same resumes, each option of E457 changed is another run; a start file that holds another start state is refused
        cfg = json.load(open(os.path.join(tmp, "e457_one", "config.json")))["args"]
        T.check_start(cfg, os.path.join(tmp, "e457_one"))
        T.check_start(T.resolve(T.parse_args(one_cli(e271, "e457_one", 4, arm)), tmp), os.path.join(tmp, "e457_one"))
        for k, v in dict(pyr_shield=0, token_ramp=0, pixel_weight=0.5, e271_sha256="0" * 64, b_init=None).items():
            refuses(lambda: T.check_start(dict(cfg, **{k: v}), os.path.join(tmp, "e457_one")), "of another run")
        refuses(lambda: T.start_file(tmp, dict(cfg, name="e457_one"), dict(start, **{k: start[k] + 1.0 for k in start if k.startswith("links.")}), mk["b_args"]), "is not the start state of this run")
        # the resume: the run killed at its third step and started again is the run straight, bit for bit (its start file is read, not written again)
        with Built(T, [cb], tokens=True):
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
                    T.train(T.parse_args(one_cli(e271, "e457_rs", 4, arm)), runs=tmp, ckpt_every=2)
                    raise AssertionError("the run was not killed")
                except RuntimeError as e:
                    assert "killed" in str(e), e
                held = os.path.getmtime(T.start_path(tmp, "e457_rs"))
                T.make_loss = real_make
                T.train(T.parse_args(one_cli(e271, "e457_rs", 4, arm)), runs=tmp, ckpt_every=2)
            finally:
                T.make_loss = real_make
        mr = torch.load(os.path.join(tmp, "e457_rs", "model.pt"), weights_only=False)
        for k in ("state", "b_state"):
            assert all(torch.equal(mk[k][x], mr[k][x]) for x in mk[k]), f"the resumed one-run training is not the straight run ({k})"
        assert mk["rec"] == mr["rec"] and os.path.getmtime(T.start_path(tmp, "e457_rs")) == held and json.load(open(os.path.join(tmp, "e457_rs", "status.json")))["resumed_at"] == [2]
    finally:
        QGt.gate = real_gate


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
        learned_nms(T, w, tmp)
        sigma_chain(T, w, tmp)                                                              # before the long parts: the mutants of the chain die here
        runs(T, w, tmp)
        pyr_arms(T, w, tmp)
        e456(T, w, tmp)
        e457(T, w, tmp)
    print("jlive_train selftest ok", flush=True)


def real_check(train_path=TRAIN):
    """the real data (needs the E365 cache and the lane GT store): `batches` checks that the B' run is the checkpoint of the cache (seed 0's B' accepted, seed 1's refused) and hands out the live loader's batches (x, table, token, row, targets)"""
    import torch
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
    # E457: no base B' (b_run None): no sha check, the loader still checks the cache's frames; `pixels` = the targets of stage 0's pixel loss, those of `QData` bit for bit (three frames), padded in a batch
    from lane_center.net.prep import lane_gt_data as LD
    bp = next(iter(T.batches(0, 2, 0, None, "e292_a", pixels=True)))
    assert sorted(bp) == ["pixels", "row", "table", "targets", "token", "x"] and sorted(bp["pixels"]) == ["events1", "g05", "lines_dist", "lines_mask", "m05", "road2", "t05"] and bp["pixels"]["lines_mask"].shape == (2, 3, 200, 200), sorted(bp)
    ds, qd = LLD.LiveData("train", 0, "e292_a", pixels=True), LD.QData("train", map_mode="error", pixels=True)
    for i in (0, len(ds) // 2, len(ds) - 1):
        want, got = qd[i], ds[i]
        assert got["token"] == want["token"] and all(torch.equal(got["pix"][k], want[k]) for k in LD.PIXEL_KEYS), f"frame {i}: the live loader's pixel targets are not QData's"
    print("real check ok: the B' run is the cache's checkpoint, the live loader's batches, its pixel targets = QData's")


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
