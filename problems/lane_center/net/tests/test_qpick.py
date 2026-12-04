"""Test of the node pick (`net/model/qpick.node_pick`, `JTokenHead(pick=...)`, `lane_live_data.label_batch(picked=...)`):
  * with node weights in {0, 1} it keeps exactly what a strongest-first pass keeps (numpy reference below), and the result does not depend on the token order;
  * event tokens are never switched off; a lane 3 m beside another is not thinned by it; the gradient reaches the stronger token's weight;
  * in the head: the type readings are those of the head without the pick, a token that is not picked is not delivered (`probs`, the dump's p_none) and makes no
    link loss; without `pick` the output holds no new key;
  * the thinned link labels (`lane_live_data.pick_links`) join every picked token to the next one, also when the picked tokens lie between two GT nodes;
    through `label_batch` they join picked tokens that hold a GT node only (never a weak duplicate), and the node types stay those of all tokens;
  * the curve loss and the direction blend read the picked tokens only; before the switch of the key weights the pick follows the existence;
  * a run with the pick refuses the delivery step and the options that read all tokens.
CPU, seconds."""
import numpy as np
import torch

from lane_center.net.loss import curves as LCV
from lane_center.net.loss import loss_jtoken as LJ
from lane_center.net.model import jtoken as JK
from lane_center.net.model import lane_readout as RO
from lane_center.net.model import qpick as QP
from lane_center.net.model import qsnap as QS
from lane_center.net.prep import lane_live_data as LLD
from lane_center.net.prep import lane_tokcache as LC
from lane_center.training.train import jlive_train as JLT

REACH = 3.0


def greedy(pos, dirv, rank, valid, reach):
    """the strongest-first pass: a token is kept unless an already kept (stronger) one of its direction covers it with the ellipse along that one's heading"""
    keep = np.zeros(len(pos), bool)
    for i in np.argsort(-rank, kind="stable"):
        covered = False
        for j in np.flatnonzero(keep & valid):
            rel = pos[i] - pos[j]
            along, side = rel @ dirv[j], dirv[j, 0] * rel[1] - dirv[j, 1] * rel[0]
            covered |= bool((along / reach) ** 2 + (side / QP.SIDE) ** 2 <= 1 and dirv[i] @ dirv[j] > QP.SAME)
        keep[i] = not covered
    return keep


def frame(rng, K=96):
    """random tokens along a few lines, steps of 0.8 - 2.5 m, some padding; headings along their line"""
    pos, dirv = np.zeros((K, 2)), np.tile([0.0, 1.0], (K, 1))
    n = 0
    while n < K:
        m = min(int(rng.integers(5, 20)), K - n)
        th = rng.uniform(0, 2 * np.pi)
        u = np.array([-np.sin(th), np.cos(th)])
        s = np.cumsum(rng.uniform(0.8, 2.5, m))
        pos[n:n + m] = rng.uniform(-30, 30, 2) + s[:, None] * u + rng.normal(0, 0.1, (m, 2))
        dirv[n:n + m] = u
        n += m
    return pos, dirv, rng.random(K) > 0.1, rng.normal(0, 3, K)


def run(w, score, prot, pos, dirv, valid):
    t = lambda x: torch.as_tensor(np.asarray(x))[None]  # noqa: E731
    return QP.node_pick(t(w).float(), t(score).float(), t(prot).float(), t(pos).float(), t(dirv).float(), t(valid).bool(), REACH)[0]


def check_layer():
    rng = np.random.default_rng(0)
    dropped = 0
    for _ in range(20):
        pos, dirv, valid, score = frame(rng)
        K = len(pos)
        k = run(np.ones(K), score, np.zeros(K), pos, dirv, valid).numpy() > 0.5
        ref = greedy(pos.astype(np.float32).astype(float), dirv.astype(np.float32).astype(float), score.astype(np.float32).astype(float), valid, REACH)
        assert np.array_equal(k[valid], ref[valid]), np.flatnonzero((k != ref) & valid)
        dropped += int((valid & ~k).sum())
        perm = rng.permutation(K)
        w, prot = rng.random(K), rng.random(K) * (rng.random(K) > 0.8)
        a = run(w, score, prot, pos, dirv, valid)
        b = run(w[perm], score[perm], prot[perm], pos[perm], dirv[perm], valid[perm])
        assert torch.allclose(a[perm], b, atol=1e-5), "the pick depends on the order of the tokens"
    assert dropped > 200, dropped
    # a straight lane, a token every 2 m, equal scores: every other one; an event token stays; a lane 3 m to the side keeps its own
    pos = np.array([[0.0, 2.0 * i] for i in range(10)] + [[3.0, 2.0 * i] for i in range(10)])
    dirv, valid, one, zero = np.tile([0.0, 1.0], (20, 1)), np.ones(20, bool), np.ones(20), np.zeros(20)
    k = run(one, zero, zero, pos, dirv, valid) > 0.5
    assert int(k[:10].sum()) == 5 and torch.equal(k[:10], k[10:]) and not bool((k[:9] & k[1:10]).any()), k
    prot = zero.copy()
    off = int(torch.nonzero(~k[:10])[0])
    prot[off] = 1.0
    k2 = run(one, zero, prot, pos, dirv, valid) > 0.5
    assert bool(k2[off]) and int(k2[:10].sum()) <= 6, k2
    # the gradient: the weaker of two tokens falls with the stronger one's weight, not the other way
    w = torch.tensor([[0.9, 0.8]], requires_grad=True)
    k = QP.node_pick(w, torch.tensor([[2.0, 1.0]]), torch.zeros(1, 2), torch.tensor([[[0.0, 0.0], [0.0, 2.0]]]), torch.tensor([[[0.0, 1.0], [0.0, 1.0]]]),
                     torch.ones(1, 2, dtype=torch.bool), REACH)
    k[0, 1].backward()
    assert abs(float(k[0, 0]) - 1) < 1e-5 and abs(float(k[0, 1]) - 0.1) < 1e-5 and abs(float(w.grad[0, 0]) + 1) < 1e-4 and float(w.grad[0, 1]) == 0, (k, w.grad)


def heads():
    """the head without and with the pick, the same weights; every token reads as a lane point"""
    torch.manual_seed(0)
    a = JK.JTokenHead()
    with torch.no_grad():
        a.types.weight.zero_()
        a.types.bias.copy_(torch.tensor([-4.0, 4.0, -4.0, -4.0, -4.0, -4.0, -4.0]))
    a.set_step(JK.SWITCH)
    b = JK.JTokenHead(pick=REACH)
    b.load_state_dict(a.state_dict())
    return a.eval(), b.eval()


def check_head():
    a, b = heads()
    batch = JK.synthetic_batch(B=2, K=48, seed=1)
    with torch.no_grad():
        oa, ob = a(batch), b(batch)
    assert "pick" not in oa and torch.equal(oa["types"], ob["types"]) and torch.equal(oa["types1"], ob["types1"]) and torch.equal(oa["valid"], ob["valid"])
    pick, valid = ob["pick"], ob["valid"]
    n_off = int((valid & ~pick).sum())
    assert n_off > 10 and not torch.allclose(oa["logp"], ob["logp"]), n_off
    pr = JK.probs(ob)
    assert torch.equal(pr["keep"], JK.probs(oa)["keep"] & pick)
    rec = JK.decode(ob)
    assert not bool((rec["link"] & ~pick[:, :, None]).any()) and not bool((rec["link"] & ~pick[:, None]).any())
    frames = RO.batch_dump(ob, dict(token=["a", "b"], row=[0, 1], tokens_np=[dict(cell=np.zeros(48, int))] * 2))
    for i, f in enumerate(frames):
        off = ~pick[i].numpy()
        assert np.all(f["pnone"][off] == 1.0) and np.all(f["pnone"][~off] < 0.5) and not f["keep"][off].any()
        again = RO.decode_variant(f, valid[i].numpy(), keep_thr=0.6)
        assert not again["keep"][off].any()
    rows = LJ.source_rows(ob)
    assert torch.equal(rows, LJ.source_rows(oa) & pick[:, None])


def check_labels():
    n = 11
    pos = np.stack([np.zeros(n), 2.0 * np.arange(n)], 1)
    table = dict(pos=pos, dirv=np.tile([0.0, 1.0], (n, 1)), flags=np.zeros((n, 8), bool), sstart=np.zeros(n, bool), src=np.arange(n - 1), dst=np.arange(1, n), long=np.zeros(n - 1, bool),
                 conn=np.zeros(n - 1, bool), scale=np.full((n - 1, 2), np.nan), cell=np.zeros((n, 2), int), piece=np.zeros(n, int))
    for ys in (4.0 * np.arange(6), 1.0 + 4.0 * np.arange(5), np.array([0.0, 3.0, 7.0, 10.0, 15.0, 20.0])):          # on the GT nodes, between two, mixed
        m = len(ys)
        tk = dict(pos=np.stack([np.zeros(m), ys], 1), dirv=np.tile([0.0, 1.0], (m, 1)), valid=np.ones(m, bool), e_p=np.linspace(0.9, 0.6, m))
        lab = LLD.pick_links(tk, table, m)
        pairs = {(int(i), int(j)) for i, j in lab["ypair"] if i >= 0}
        assert all((i, i + 1) in pairs for i in range(m - 1)) and all(j > i for i, j in pairs) and int(lab["n_nosrc"]) == 0, (ys, sorted(pairs))
    tk = dict(pos=np.stack([np.zeros(5), 1.0 + 4.0 * np.arange(5)], 1), dirv=np.tile([0.0, 1.0], (5, 1)), valid=np.ones(5, bool), e_p=np.linspace(0.9, 0.6, 5))
    plain = LC.label_frame(tk, table)                                        # without the contraction the chain breaks at every token that is near two GT nodes
    assert int(plain["n_nosrc"]) > 0 and int(plain["n_pairs"]) < 4, (plain["n_nosrc"], plain["n_pairs"])


def check_batch_labels():
    """a lane with a token every 2 m (every second one switched off) and a weak duplicate beside the 2 m token that stays on"""
    n = 6
    gpos = np.stack([np.zeros(n), 2.0 * np.arange(n)], 1)
    table = dict(pos=gpos, dirv=np.tile([0.0, 1.0], (n, 1)), flags=np.zeros((n, 8), bool), sstart=np.zeros(n, bool), src=np.arange(n - 1), dst=np.arange(1, n), long=np.zeros(n - 1, bool),
                 conn=np.zeros(n - 1, bool), scale=np.full((n - 1, 2), np.nan), cell=np.zeros((n, 2), int), piece=np.zeros(n, int))
    pos = np.concatenate([gpos, [[1.2, 2.0]]])
    picked = np.array([True, False, True, False, True, False, True])
    K = len(pos)
    t = lambda a: torch.as_tensor(a)[None]  # noqa: E731
    tk = dict(cell=t(np.zeros(K, np.int64)), valid=t(np.ones(K, bool)), pos=t(pos).float(), dirv=t(np.tile([0.0, 1.0], (K, 1))).float(), e_p=t(np.linspace(0.9, 0.5, K)).float(),
              flags_p=t(np.zeros((K, 8))).float(), s_p=t(np.zeros(K)).float())
    dense, _, _ = LLD.label_batch(tk, [table], ["a"], [0], K)
    thin, labs, _ = LLD.label_batch(tk, [table], ["a"], [0], K, picked=t(picked))
    assert torch.equal(dense["ytype"], thin["ytype"]) and int(thin["ytype"][0, 6]) == 0 and int(labs[0]["gt_id"][6]) < 0, thin["ytype"]
    pairs = {tuple(x) for x in torch.nonzero(thin["y"][0]).tolist()}
    assert pairs == {(0, 2), (2, 4)}, pairs


def check_paths():
    K = 3
    pos = torch.tensor([[[0.0, 0.0], [1.0, 2.0], [0.0, 4.0]]])
    dirv = torch.tensor([[[0.0, 1.0]] * K])
    logp = torch.full((1, 2, K, K + 1), -20.0)
    logp[..., K] = 0.0
    for i, j in ((0, 1), (1, 2), (0, 2)):
        logp[0, 0, i, j] = -0.7
    cand = torch.zeros(1, 2, K, K, dtype=torch.bool)
    cand[0, 0, 0, 1] = cand[0, 0, 1, 2] = cand[0, 0, 0, 2] = True
    out = dict(logp=logp, cand=cand, scale=torch.full((1, K, K, 2), 0.33), valid=torch.ones(1, K, dtype=torch.bool), types=torch.tensor([[[-4.0, 4.0, 0, 0, 0, 0, 0]] * K]))
    lines = [(np.stack([np.zeros(20), np.linspace(0, 4, 20)], 1).astype(np.float32), np.tile([0.0, 1.0], (20, 1)).astype(np.float32))]
    on = dict(out, pick=torch.tensor([[True, False, True]]))
    _, all_ = LCV.curve_loss(out, pos, dirv, lines)
    loss, some = LCV.curve_loss(on, pos, dirv, lines)
    assert all_["curve_links"] == 3 and some["curve_links"] == 1 and float(loss) < 0.05, (all_, some, float(loss))
    blend = lambda o: QS.chord_blend(dirv, pos, o, 0.8, 0.2)  # noqa: E731
    assert float(blend(out)[0, 2, 0].abs()) > 0.05 and float(blend(on)[0, 2, 0].abs()) < 1e-3, (blend(out), blend(on))


def check_before_switch():
    _, b = heads()
    b.set_step(0)
    batch = JK.synthetic_batch(B=1, K=48, seed=2)
    with torch.no_grad():
        o = b(batch)
        pt = o["types"].float().softmax(-1)
        k = QP.node_pick(batch["e"].sigmoid(), batch["e"], 1.0 - pt[..., 0] - pt[..., 1], batch["pos"], batch["dirv"], batch["valid"], REACH)
    assert torch.equal(o["pick"], k > 0.5) and int((batch["valid"] & ~o["pick"]).sum()) > 3


def check_refusals():
    base = ["--name", "x", "--head-run", "h", "--train-nodes", "1", "--node-pick", "3"]
    assert JLT.parse_args(base).node_pick == 3.0
    for extra in (["--deliver-nms", "dir14"], ["--token-nms", "dir14"], ["--fork-loss", "all"], ["--assign-map", "1"], ["--tok-sigma", "1"]):
        try:
            JLT.parse_args(base + extra)
        except (AssertionError, SystemExit):
            continue
        raise AssertionError(f"accepted although it must be refused: {extra}")


def main():
    check_layer()
    check_head()
    check_labels()
    check_batch_labels()
    check_paths()
    check_before_switch()
    check_refusals()
    print("test_qpick ok: the pick is a strongest-first thinning without an order, the head delivers the picked tokens only, the thinned labels stay connected")


if __name__ == "__main__":
    main()
