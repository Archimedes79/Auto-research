"""Tests of `jtoken_eval.py` (read-out and checks of the token head); CPU only (the GPU is hidden), 2 threads. Hand frames need no data; the tests marked
(cache) read the first VAL frames of the predicted-node cache of B' seed 0 under runs/e365_cache and are skipped with a message when it is not there.

    python -P -m lane_center.evaluation.tests.test_jtoken_eval [name ...]         # all tests, or the named ones (with or without the `test_` prefix)

decode_variant (the defaults = the record decode, thresholds and the none gate by hand, monotone), decode_perclass (E375 link_thr_long: None = one threshold,
each class threshold moves only its class, the class = the token chord; textual mutants), sweep (the per-class grid, the only one: 36 cells, counts monotone per
class, one row = a direct scoring; the removed commands and options are refused), keep_rule (a node is kept at p_none 0.49 and not at 0.50, e = 1 - p_none, the
links of a dropped node go), decode_fork (rec keeps both branches of a fork; the none slot wins when the branches are weak), dump_roundtrip (a real head
forward: the dump holds exactly the decode of `jtoken`, the candidate list, the keep mask), writer_no_gt (the prediction is made from the tokens only: mutants
that put a GT section, a GT flag, a GT position or an extra GT field into the writer are caught by `check_writer`; the dump frame and `frame_prediction` have no
GT input), numbers (the sample, the paired junction F1 on a hand case with the draws of
`qgraph_eval.paired`, --ref-cell), every (cache: --every 3 through dump / score / sweep; a per-class card with its reference cell (another value in every field)
and the paired topo / junction F1), timing (cache: the timing code path on a tiny head, CPU: stamped files, K from the cache), score_max (cache: `dump --max` /
`score --max` end to end; a dump of another run and a dump made with the removed --drop refused), graphs (pass1 schema, systems added, a duplicate refused, the
per-frame table; frame-order and GT-field mutants; a kill between the two renames completed by a rerun), ref_run (score --ref-run: other frames / cells / valid
tokens refused; cache: the run itself as reference = diff 0, interval [0, 0] at a variant cell; --ref-run-cell at the card's own cell = the default, at another
cell = --ref-cell of that cell; an empty reference = the card's own numbers; the _vs_<run>[_rc<cell>] names beside the card without them; refused: another cache
seed, a run whose args name a cache root of its own (a removed option)), choose_cell (E375's rule of E377 / E378 on hand tables, 7 mutants, the command's names
and its never-overwritten rule), live (dump / score / sweep --live, --ref-cache, `check_b`: a stub source with the cache's tokens gives the cache's records and
read-outs; a joint run's own tokens, frame pairing, B' identity refusals; see its docstring), live_gt_free (cache: the real champion network's live dump
with every GT reader raising = the dump through the GT tables, bit for bit). The plumbing tests take the checkpoint of the kept stage-1 head
e373_cb_s0 (`SMOKE`). The tests of the removed diagnostics (drop, readout_dump / plain B, ensemble, anatomy, argmax_keep, live-diff, rounds_run) are in the tag
v1.
"""
import contextlib
import json
import os
import sys
import tempfile
import types

os.environ["CUDA_VISIBLE_DEVICES"] = ""                                      # this test never touches the GPU
import numpy as np  # noqa: E402
import torch  # noqa: E402

from lane_center.net.model import jtok as JT  # noqa: E402
from lane_center.net.model import jtoken as JK  # noqa: E402
from lane_center.evaluation import jtoken_eval as E  # noqa: E402
from lane_center.evaluation import lane_dump as DU  # noqa: E402
from lane_center.net.model import lane_net as LN  # noqa: E402
from lane_center.evaluation import lane_predict as PR  # noqa: E402
from lane_center.net.prep import lane_ptok_data as LP  # noqa: E402
from lane_center.net.model import lane_readout as RO  # noqa: E402
from lane_center.net.prep import lane_tokcache as LC  # noqa: E402
from lane_center.net.prep.errors import LaneError  # noqa: E402
from lane_center.net.tests.merged_source import must_fail  # noqa: E402

torch.set_num_threads(2)
CACHE_OK = any(os.path.exists(os.path.join(LC.CACHE, d, "val", "manifest.json")) for d in (os.listdir(LC.CACHE) if os.path.isdir(LC.CACHE) else []))
# a head checkpoint (the champion's stage-1 head on B' seed 0) only for plumbing: its args, and its state where the weights do not matter
SMOKE = os.path.join(E.RUNS, "e373_cb_s0", "model.pt")


@contextlib.contextmanager
def patched(*pairs):
    """(object, name, value) triples set for the block and put back after it"""
    old = [(o, n, getattr(o, n)) for o, n, _ in pairs]
    for o, n, v in pairs:
        setattr(o, n, v)
    try:
        yield
    finally:
        for o, n, v in old:
            setattr(o, n, v)


# ------------------------------------------------------------------------------------------------------------------------------ hand frames
def hand_tokens(K):
    """K tokens on a line along +y, 2 m apart, heading +y; the fields of a `tokens_np` entry"""
    pos = np.stack([np.zeros(K), 2.0 * np.arange(K)], 1)
    return dict(pos=pos, dirv=np.tile([0.0, 1.0], (K, 1)), e_p=np.full(K, 0.9), flags_p=np.full((K, 8), 0.2), s_p=np.full(K, 0.3), cell=np.arange(K) + 100,
                valid=np.ones(K, bool))


def stub_out(K, succ, pnone, scale=None):
    """a head output of one frame (B = 1) for hand_tokens(K): succ = {source: {destination: probability}} of the short class (every pair of the line is a
    candidate; the none probability is the rest), pnone (K,) the type probability of none per token (the other types: lane point); scale (K, K, 2)"""
    tok = hand_tokens(K)
    chord = torch.cdist(torch.tensor(tok["pos"]), torch.tensor(tok["pos"])).float()[None]
    cand = torch.zeros(1, 2, K, K, dtype=torch.bool)
    lp = torch.zeros(1, 2, K, K + 1)
    lp[..., :K] = JK.NEG
    for c in range(2):
        for i in range(K):
            for j in range(K):
                if i != j and j > i and ((chord[0, i, j] <= 8) == (c == 0)):
                    cand[0, c, i, j] = True
    for i, d in succ.items():
        for j, p in d.items():
            assert cand[0, 0, i, j], (i, j)
            lp[0, 0, i, j] = float(np.log(p))
        lp[0, 0, i, K] = float(np.log(1.0 - sum(d.values())))
    for c in range(2):                                                  # a source without an entry: p(none) = 1 (log 0), its candidates stay at NEG
        for i in range(K):
            if not (c == 0 and i in succ):
                lp[0, c, i, K] = 0.0
    pn = torch.tensor(pnone, dtype=torch.float32)
    types = torch.full((1, K, JK.NTYPE), -1e4)
    types[0, :, 0], types[0, :, 1] = pn.log(), (1 - pn).log()
    return dict(logp=lp, cand=cand, scale=torch.full((1, K, K, 2), THIRD) if scale is None else scale, types=types, types1=types,
                valid=torch.ones(1, K, dtype=torch.bool), chord=chord), tok


THIRD = 1 / 3


def batch_of(tok, n=1):
    return dict(token=[f"t{i}" for i in range(n)], row=torch.arange(n), tokens_np=[tok] * n)


def pred_of(out, tok, decode="rec"):
    (f,) = RO.batch_dump(out, batch_of(tok))
    return RO.frame_prediction(tok, f, decode), f


def floor_model():
    """the untrained head (random init, seed 0) in the mode of a trained one (the key weight of its own p_none): a stand-in head that keeps nodes and links"""
    torch.manual_seed(0)
    m = JK.JTokenHead()
    m.set_step(JK.SWITCH)
    return m.eval()


# ------------------------------------------------------------------------------------------------------------------------------ tests
def test_keep_rule():
    K = 4
    out, tok = stub_out(K, {0: {2: 0.8}, 1: {2: 0.8}, 2: {3: 0.8}}, [0.49, 0.50, 0.10, 0.90])
    pred, f = pred_of(out, tok)
    assert f["keep"].tolist() == [True, False, True, False], f["keep"]                               # p_none 0.49 is kept, exactly 0.50 and 0.90 are not
    nd = pred["nodes"]
    assert np.allclose(nd["e"], [0.51, 0.9]) and nd["pos"].tolist() == [[0.0, 0.0], [0.0, 4.0]], nd
    assert pred["links"]["src"].tolist() == [0] and pred["links"]["dst"].tolist() == [1], "only the link between two kept nodes survives, renumbered"
    from lane_center.evaluation import qgraph_eval as QE
    assert QE.kept(pred, 0.5, 0.5)[0].all(), "the scorer keeps every node the writer wrote (e > 0.5)"
    out, tok = stub_out(K, {0: {2: 0.8}}, [0.5, 0.5, 0.5, 0.5])
    assert len(pred_of(out, tok)[0]["nodes"]["pos"]) == 0, "p_none = 0.50 exactly: no node is kept (the card's p_none < 0.5)"
    print("keep_rule: p_none 0.49 kept (e 0.51), 0.50 and 0.90 not; a link to a dropped node is dropped; the writer never hands the scorer a node at "
          "e <= 0.5: ok")


def test_decode_fork():
    K = 4
    out, tok = stub_out(K, {0: {1: 0.5, 2: 0.4}}, [0.1] * K)                                          # a fork: 0.5 / 0.4, none 0.1
    _, f = pred_of(out, tok)
    assert sorted(zip(f["rec"]["src"].tolist(), f["rec"]["dst"].tolist())) == [(0, 1), (0, 2)], f["rec"]
    out, tok = stub_out(K, {0: {1: 0.25, 2: 0.2}}, [0.1] * K)                                         # weak branches, none 0.55: the none slot wins
    _, f = pred_of(out, tok)
    assert len(f["rec"]["src"]) == 0, f["rec"]
    # exactly the threshold 0.3 (float32): p >= 0.3 and p >= p(none) 0.4? no: none 0.4 wins
    out, tok = stub_out(K, {0: {1: 0.3, 2: 0.3}}, [0.1] * K)
    _, f = pred_of(out, tok)
    assert len(f["rec"]["src"]) == 0, "p(none) = 0.4 is above both branches: no link at the record decode"
    out, tok = stub_out(K, {0: {1: 0.45, 2: 0.4}}, [0.1] * K)                                         # both above the threshold and above none (0.15)
    _, f = pred_of(out, tok)
    assert len(f["rec"]["src"]) == 2
    # three weak branches and none, all 0.25: nothing reaches 0.3
    out, tok = stub_out(K, {0: {1: 0.25, 2: 0.25, 3: 0.25}}, [0.1] * K)
    _, f = pred_of(out, tok)
    assert len(f["rec"]["src"]) == 0, f["rec"]
    print("decode_fork: record keeps both branches, the none slot beats weak branches: ok")


def _links_set(l):
    return set(zip(l["src"].tolist(), l["dst"].tolist()))


def test_decode_variant():
    K = 6
    # none = the rest: src 0 two branches, src 1 weak (0.2), src 2 below its none (0.35 < 0.65), src 3 very weak
    succ = {0: {1: 0.5, 2: 0.4}, 1: {2: 0.2}, 2: {3: 0.35}, 3: {4: 0.1}}
    out, tok = stub_out(K, succ, [0.1, 0.1, 0.55, 0.1, 0.1, 0.1])                                          # token 2 has p_none 0.55: not a node at 0.5
    (f,) = RO.batch_dump(out, batch_of(tok))
    valid = np.ones(K, bool)
    rec = RO.decode_variant(f, valid)                                                                       # the defaults are the decode of record, exactly
    assert all(np.array_equal(rec["rec"][k], f["rec"][k]) for k in f["rec"]) and np.array_equal(rec["keep"], f["keep"]), (rec["rec"], f["rec"])
    got = lambda **k: _links_set(RO.decode_variant(f, valid, **k)["rec"])  # noqa: E731
    assert got() == {(0, 1)} and got(link_thr=0.2) == {(0, 1)}, "token 2 is no node at p_none 0.55: no link to or from it"
    assert got(keep_thr=0.6) == {(0, 1), (0, 2)} and got(link_thr=0.2, keep_thr=0.6) == {(0, 1), (0, 2)}, "a higher keep threshold adds the node"
    assert got(keep_thr=0.6, none_gate=False) == {(0, 1), (0, 2), (2, 3)}, "the none gate off adds 2 -> 3 (0.35 below p(none) 0.65)"
    assert got(link_thr=0.19, keep_thr=0.6, none_gate=False) == {(0, 1), (0, 2), (1, 2), (2, 3)} and got(link_thr=0.09, keep_thr=0.6, none_gate=False) == {(0, 1), (0, 2), (1, 2), (2, 3), (3, 4)}
    for kt in (0.5, 0.6):
        for gate in (True, False):
            chain = [got(link_thr=t, keep_thr=kt, none_gate=gate) for t in (0.3, 0.19, 0.09, 0.05)]
            assert all(x <= y for x, y in zip(chain, chain[1:])), "a lower link threshold only adds links"
        assert got(link_thr=0.2, keep_thr=kt) <= got(link_thr=0.2, keep_thr=kt, none_gate=False), "no none gate only adds links"
    must_fail(RO.decode_variant, f, valid, 0.04)                                                            # below the candidates the dump holds
    # the valid mask: an invalid token is never a node, whatever its p_none
    v = RO.decode_variant(f, np.array([True, True, True, True, True, False]), keep_thr=0.6)
    assert not v["keep"][5] and v["keep"][2]
    # a node kept at 0.6 still passes the scorer's e >= 0.5, e = 1 - p_none + 0.1
    pred = RO.frame_prediction(tok, RO.decode_variant(f, valid, keep_thr=0.6), "rec", 0.6)
    from lane_center.evaluation import qgraph_eval as QE
    assert QE.kept(pred, 0.5, 0.5)[0].all() and abs(pred["nodes"]["e"][2] - 0.55) < 1e-6 and abs(pred["nodes"]["e"][0] - 1.0) < 1e-6 and len(pred["nodes"]["pos"]) == 6, pred["nodes"]["e"]
    # a dump of before the variants (no scales in the candidates): refused, re-dump
    old = dict(f, cand={k: v for k, v in f["cand"].items() if k not in ("a", "b")})
    must_fail(RO.decode_variant, old, valid)
    RO.check_record([f], [valid])
    # a record whose scales are not the candidates' is caught before a variant is scored
    must_fail(RO.check_record, [dict(f, rec=dict(f["rec"], a=f["rec"]["a"] + 0.01))], [valid])
    # a hand frame exactly on the thresholds: p = float32(0.3) at link 0.3, p == p(none), p_none == float32(0.6) at keep 0.6; each mutant of a comparison
    # delivers another graph
    f32 = np.float32
    th = dict(token="t", pnone=np.array([0.1, 0.1, 0.6, 0.1, 0.1], f32), none_cls=np.array([[0.2, 0.4, 0.1, 0.1, 0.1], [1.0] * 5], f32),
              cand=dict(src=np.array([0, 1, 3, 3], np.int16), dst=np.array([1, 3, 2, 4], np.int16), p=np.array([0.3, 0.4, 0.5, 0.5], f32),
                        long=np.zeros(4, bool), a=np.full(4, THIRD, f32), b=np.full(4, THIRD, f32)))
    v5 = np.ones(5, bool)
    got_th = RO.decode_variant(th, v5, link_thr=0.3, keep_thr=0.6)
    want = {(0, 1), (1, 3), (3, 4)}
    assert _links_set(got_th["rec"]) == want and got_th["keep"].tolist() == [True, True, False, True, True], (got_th["rec"], got_th["keep"])

    # the rule of `decode_variant` with one comparison changed
    def mutant(le_keep=False, gt_link=False, gt_none=False):
        c, lt, kt = th["cand"], f32(0.3), f32(0.6)
        keep = (th["pnone"] <= kt) if le_keep else (th["pnone"] < kt)
        s, d = c["src"].astype(int), c["dst"].astype(int)
        m = ((c["p"] > lt) if gt_link else (c["p"] >= lt)) & keep[s] & keep[d]
        pn = th["none_cls"][0, s]
        m &= (c["p"] > pn) if gt_none else (c["p"] >= pn)
        return set(zip(s[m].tolist(), d[m].tolist()))
    assert mutant() == want and all(mutant(**{k: True}) != want for k in ("le_keep", "gt_link", "gt_none")), [mutant(**{k: True}) for k in ("le_keep", "gt_link", "gt_none")]
    # a real head (random weights): the default variant is the decode of record on every frame, exactly
    torch.manual_seed(0)
    m = JK.JTokenHead().eval()
    m.set_step(JK.SWITCH)
    sb = JK.synthetic_batch(3, 48, seed=2)
    toks = [dict(pos=sb["pos"][b].double().numpy(), cell=np.arange(48)) for b in range(3)]
    frames = RO.batch_dump(PR.run_head(m, sb, "cpu"), dict(token=["a", "b", "c"], row=torch.arange(3), tokens_np=toks))
    n_rec = 0
    for fr_, val in zip(frames, sb["valid"].numpy()):
        d = RO.decode_variant(fr_, val)
        assert all(np.array_equal(d["rec"][k], fr_["rec"][k]) for k in fr_["rec"]) and np.array_equal(d["keep"], fr_["keep"])
        n_rec += len(fr_["rec"]["src"])
    assert n_rec > 0
    print(f"decode_variant: the defaults equal the record decode exactly (hand frame and {n_rec} links of a real head on 3 frames), a lower link threshold only adds links, the none gate off adds the links of sources whose none mass is above them, a higher keep "
          "threshold adds nodes (e shifted so that the scorer keeps them), thresholds below the candidates and a dump of before the variants refused, "
          "check_record catches a record that is not the default variant; a hand frame on "
          "the thresholds (p = 0.3, p = p(none), p_none = 0.6) kills the mutants p > thr, p > p(none), p_none <= keep: ok")


def _mutant(fn, old, new):
    """the function `fn` (of jtoken_eval or another module) with one text replaced (found exactly once), compiled in its module's namespace: a textual mutant"""
    import inspect
    src = inspect.getsource(fn)
    assert src.count(old) == 1, old
    mod = sys.modules[fn.__module__]
    ns = dict(vars(mod))
    exec(compile(src.replace(old, new), mod.__file__, "exec"), ns)
    return ns[fn.__name__]


def _by_class(d):
    """the links of a decoded frame -> (short set, long set), by the dump's class"""
    s, t, lg = d["rec"]["src"].tolist(), d["rec"]["dst"].tolist(), d["rec"]["long"].tolist()
    return {(a, b) for a, b, x in zip(s, t, lg) if not x}, {(a, b) for a, b, x in zip(s, t, lg) if x}


def test_decode_perclass():
    """E375: link_thr_long. A hand frame with known answers (None = link_thr = the old one-threshold decode on all fields; a long threshold of 0.05 only adds
    long links; a short threshold only moves short links; below 0.05 refused); a real head (random weights, none gate off): the same on every frame, and the
    dump's class is the token chord > 8 m; textual mutants (the long threshold on the short links, the class read from a GT-chord field, None read as the
    record's threshold) are caught"""
    f32 = np.float32
    short, long_ = [(0, 1, 0.35), (1, 2, 0.25), (2, 3, 0.12)], [(0, 4, 0.35), (1, 5, 0.25), (2, 5, 0.08)]
    c = short + long_
    th = dict(token="t", pnone=np.full(6, 0.1, f32), none_cls=np.zeros((2, 6), f32),
              cand=dict(src=np.array([x[0] for x in c], np.int16), dst=np.array([x[1] for x in c], np.int16), p=np.array([x[2] for x in c], f32),
                        long=np.array([0, 0, 0, 1, 1, 1], bool),
                        # gt_long: a GT-chord class lying around (1 -> 2 long by GT, 2 -> 5 short by GT)
                        a=np.full(6, THIRD, f32), b=np.full(6, THIRD, f32), gt_long=np.array([0, 1, 0, 1, 1, 0], bool)))
    v6 = np.ones(6, bool)
    one = RO.decode_variant(th, v6, 0.3)
    pairs = ((RO.decode_variant(th, v6, 0.3, link_thr_long=0.3), one), (RO.decode_variant(th, v6), one),
             (RO.decode_variant(th, v6, 0.1), RO.decode_variant(th, v6, 0.1, link_thr_long=0.1)))
    # None = link_thr = one threshold on all fields, at the record's 0.3 and at 0.1 (not the record's)
    for i, (same, ref) in enumerate(pairs):
        assert np.array_equal(same["keep"], ref["keep"]) and all(np.array_equal(same["rec"][k], ref["rec"][k]) for k in RO.LINK_FIELDS), i
    got = lambda fn=RO.decode_variant, **k: _by_class(fn(th, v6, **k))  # noqa: E731
    assert got(link_thr=0.3) == ({(0, 1)}, {(0, 4)}), got(link_thr=0.3)
    assert got(link_thr=0.1, link_thr_long=0.3) == ({(0, 1), (1, 2), (2, 3)}, {(0, 4)}), "a short threshold of 0.1 adds the short links only"
    must_fail(RO.decode_variant, th, v6, 0.3, link_thr_long=0.04)
    # a long threshold of 0.05 adds the long links only; one threshold 0.1 (None) on both classes
    cases = (dict(link_thr=0.3, link_thr_long=0.05), dict(link_thr=0.1))
    answers = [({(0, 1)}, {(0, 4), (1, 5), (2, 5)}), ({(0, 1), (1, 2), (2, 3)}, {(0, 4), (1, 5)})]
    assert [got(**k) for k in cases] == answers, [got(**k) for k in cases]
    mutants = {"the long threshold on the short links": ("np.array([link_thr, thr_long], np.float32)", "np.array([thr_long, thr_long], np.float32)"),
               "the class by the GT chord": ('[c["long"].astype(int)]                 #', '[c["gt_long"].astype(int)]                 #'),
               "None = the record's threshold": ("thr_long = link_thr if", "thr_long = LINK_THR if")}
    for old, new in mutants.values():
        assert [got(_mutant(RO.decode_variant, old, new), **k) for k in cases] != answers, new
    # a real head (random weights), none gate off: per frame, the long threshold moves only long links, the short threshold only short ones; the dump's class is
    # the token chord
    torch.manual_seed(0)
    m = JK.JTokenHead().eval()
    m.set_step(JK.SWITCH)
    sb = JK.synthetic_batch(3, 48, seed=2)
    toks = [dict(pos=sb["pos"][b].double().numpy(), cell=np.arange(48)) for b in range(3)]
    frames = RO.batch_dump(PR.run_head(m, sb, "cpu"), dict(token=["a", "b", "c"], row=torch.arange(3), tokens_np=toks))
    added = moved = 0
    for fr_, val, t in zip(frames, sb["valid"].numpy(), toks):
        cd = fr_["cand"]
        chord = np.linalg.norm(t["pos"][cd["dst"].astype(int)] - t["pos"][cd["src"].astype(int)], axis=1)
        assert np.array_equal(cd["long"][np.abs(chord - JT.SHORT) > 1e-3], (chord > JT.SHORT)[np.abs(chord - JT.SHORT) > 1e-3]), "the dump's class is the token chord > 8 m"
        dec = lambda lt, ltl: _by_class(RO.decode_variant(fr_, val, lt, 0.5, False, ltl))  # noqa: E731
        (s3, l3), (s3w, l3w), (s1, l1) = dec(0.3, None), dec(0.3, 0.05), dec(0.1, 0.3)
        assert s3w == s3 and l3w >= l3 and l1 == l3 and s1 >= s3, "a class threshold moves the links of its class only"
        added, moved = added + len(l3w - l3), moved + len(s1 - s3)
    assert added > 0 and moved > 0, (added, moved)
    print(f"decode_perclass: a hand frame with known answers (None = link_thr = the one-threshold decode on all fields, at 0.3 and 0.1; long 0.05 adds the long links 1 -> 5, 2 -> 5 only; short 0.1 adds 1 -> 2, 2 -> 3 only; 0.04 refused); a real head on 3 frames "
          f"(long 0.05 adds {added} long links and no short one, short 0.1 adds {moved} short links and no long one; the class = the token chord); {len(mutants)} textual mutants caught ({', '.join(mutants)}): ok")


def test_dump_roundtrip():
    torch.manual_seed(0)
    m = JK.JTokenHead().eval()
    m.set_step(JK.SWITCH)
    sb = JK.synthetic_batch(3, 48, seed=1)
    out = PR.run_head(m, sb, "cpu")
    toks = []
    for b in range(3):
        toks.append(dict(pos=sb["pos"][b].double().numpy(), dirv=sb["dirv"][b].double().numpy(), e_p=sb["e"][b].sigmoid().double().numpy(),
                         flags_p=sb["flags"][b].sigmoid().double().numpy(),
                         s_p=sb["s"][b].sigmoid().double().numpy(), cell=np.arange(48), valid=sb["valid"][b].numpy()))
    frames = RO.batch_dump(out, dict(token=["a", "b", "c"], row=torch.arange(3), tokens_np=toks))
    rec, pr = JK.decode(out), JK.probs(out)
    for b, f in enumerate(frames):
        assert sorted(f) == ["cand", "cell", "keep", "none_cls", "pnone", "ptype", "rec", "row", "token"], sorted(f)           # no field of a GT table
        assert f["keep"].tolist() == rec["keep"][b].tolist() and np.allclose(f["pnone"], pr["pt"][b, :, 0])
        want = sorted(zip(*(x.tolist() for x in torch.nonzero(rec["link"][b], as_tuple=True))))
        assert sorted(zip(f["rec"]["src"].tolist(), f["rec"]["dst"].tolist())) == want
        assert all(f["rec"]["p"] >= 0.3 - 1e-6) and (len(f["rec"]["src"]) == 0 or np.isin(f["rec"]["src"].astype(int) * 1000 + f["rec"]["dst"], f["cand"]["src"].astype(int) * 1000 + f["cand"]["dst"]).all()), "the candidate list holds every link"
        assert (f["cand"]["p"] >= RO.KEEP_P - 1e-6).all() and f["none_cls"].shape == (2, 48) and (f["none_cls"] >= 0).all() and (f["none_cls"] <= 1.0001).all()
        lg = f["rec"]["long"]
        assert np.allclose(f["rec"]["a"][~lg], 1 / 3) and ((f["rec"]["a"][lg] >= 0.05) & (f["rec"]["a"][lg] <= 1.25)).all(), "scales: 1/3 for the short links, the head's for the long ones"
    print(f"dump_roundtrip: the dump holds the keep mask, the decode of record, {sum(len(f['rec']['src']) for f in frames)} record links, the candidate list and the none probabilities of 3 frames of a real head: ok")


def test_writer_no_gt():
    import inspect
    K = 4
    out, tok = stub_out(K, {0: {1: 0.8}, 1: {2: 0.8}}, [0.1] * K)
    pred, f = pred_of(out, tok)
    assert list(inspect.signature(RO.frame_prediction).parameters) == ["tokens", "f", "decode", "keep_thr"], "the writer's inputs are the tokens and the dump frame"
    gt_leaks = {"section": lambda nd: nd.update(section=np.arange(len(nd["pos"]))), "flags": lambda nd: nd.update(flags=np.ones_like(nd["flags"])),
                "pos": lambda nd: nd.update(pos=nd["pos"] + 0.7),
                "extra field": lambda nd: nd.update(piece=np.zeros(len(nd["pos"]), int)), "s": lambda nd: nd.update(s=np.ones_like(nd["s"]))}
    real = LP.to_pred
    for name, leak in gt_leaks.items():
        def mutant(frame, keep, e_node, links, flags=None, leak=leak):
            p = real(frame, keep, e_node, links, flags)
            leak(p["nodes"])
            return p
        with patched((LP, "to_pred", mutant)):
            must_fail(RO.frame_prediction, tok, f, "rec")
    gt_links = dict(src=np.array([1]), dst=np.array([0]), p=np.ones(1), long=np.zeros(1, bool), a=np.full(1, 1 / 3), b=np.full(1, 1 / 3), curves=None)
    for name, leak in (("links replaced by GT links", lambda p_: p_.update(links=gt_links)),
                       ("e set to 1", lambda p_: p_["nodes"].update(e=np.ones_like(p_["nodes"]["e"]))),
                       ("cell changed", lambda p_: p_["nodes"].update(cell=p_["nodes"]["cell"] + 1))):
        def mutant2(frame, keep, e_node, links, flags=None, leak=leak):
            p_ = real(frame, keep, e_node, links, flags)
            leak(p_)
            return p_
        with patched((LP, "to_pred", mutant2)):
            must_fail(RO.frame_prediction, tok, f, "rec")
    def with_assign(frame, keep, e_node, links, flags=None):
        p = real(frame, keep, e_node, links, flags)
        p["assign"] = dict(P=np.zeros((1, 1)))
        return p
    with patched((LP, "to_pred", with_assign)):
        must_fail(RO.frame_prediction, tok, f, "rec")
    # GT fields lying around in the token dict change nothing
    tok2 = dict(tok, piece=np.arange(K), gt_id=np.arange(K), gt_flags=np.ones((K, 8)))
    p2 = RO.frame_prediction(tok2, f, "rec")
    assert all(np.array_equal(pred["nodes"][k], p2["nodes"][k]) for k in pred["nodes"]) and np.array_equal(pred["links"]["src"], p2["links"]["src"])
    print("writer_no_gt: a GT section / flag / position / s / extra field / assignment in the writer is caught by check_writer (6 mutants), links replaced by "
          "GT links / e set to 1 / a changed cell by frame_prediction (3 more); GT fields in the token dict change nothing: ok")


def test_numbers():
    assert DU.sample(873, "val").tolist() == list(range(873))
    s = DU.sample(8414, "train")
    assert len(s) == 873 and s[0] == 0 and s[-1] == 8413 and (np.diff(s) > 0).all()
    # paired junction F1 (E375): counts pooled per draw, the scene draws of qgraph_eval.paired; two scenes of one frame each: a = [pred, GT, matched] [1, 1, 1]
    # + [0, 3, 0] (pooled F1 0.4, the frame mean would be 0.5), b = [1, 1, 0] + [0, 3, 0]
    from lane_center.evaluation import qgraph_eval as QE
    jr = lambda *cs: dict(graph=[dict(lane=dict(junc=np.array(x, float)), rec=None, topo=None) for x in cs])  # noqa: E731
    fr2 = [types.SimpleNamespace(scene=s) for s in (0, 1)]
    draws, real_draws = [], E.ST.scene_draws

    def rec_draws(scenes, n=1000, seed=0):                                                             # records (scenes, B, seed) of every scene bootstrap
        draws.append((np.asarray(scenes).tolist(), n, seed))
        return real_draws(scenes, n, seed)
    with patched((E.ST, "scene_draws", rec_draws)):
        pj = E.paired_junction(jr([1, 1, 1], [0, 3, 0]), jr([1, 1, 0], [0, 3, 0]), fr2)["junction_F1"]
        # qgraph_eval.paired on the same frames: only its draws are read
        with patched((E.ST, "paired_draws", lambda fa, fb, d, keys: {})):
            QE.paired(jr([1, 1, 1], [0, 3, 0]), jr([1, 1, 0], [0, 3, 0]), fr2)
    assert len(draws) == 3 and draws[0] == draws[1] == draws[2], f"paired_junction and qgraph_eval.paired (bootstrap + topo) draw the same scenes, B and seed: {draws}"
    # draws: {0,0} +1, {1,1} 0, mixed +0.4
    assert abs(pj["a"] - 0.4) < 1e-12 and pj["b"] == 0.0 and abs(pj["diff"] - 0.4) < 1e-12 and (pj["lo"], pj["hi"]) == (0.0, 1.0) and 0.7 < pj["p_a_better"] < 0.8, pj
    assert all(v["diff"] == v["lo"] == v["hi"] == 0.0 for v in E.paired_junction(jr([1, 1, 1], [0, 3, 0]), jr([1, 1, 1], [0, 3, 0]), fr2).values())
    assert E.parse_cell("0.2,0.05,0.6,off") == (0.2, 0.05, 0.6, False) and E.parse_args(["score", "--run", "h", "--seed", "0"]).ref_cell is None
    try:
        E.parse_args(["score", "--run", "h", "--seed", "0", "--link-thr", "0.2", "--ref-cell", "0.2,0.2,0.6,maybe"])
        raise RuntimeError("accepted although it must be refused (the none gate 'maybe')")
    except SystemExit as e:
        assert e.code == 2, e
    # a reference cell needs a variant (refused before anything is read)
    must_fail(E.score, E.parse_args(["score", "--run", "h", "--seed", "0", "--ref-cell", "0.2,0.2,0.6,off"]))
    # gpu_free: quiet = little memory used and no compute process on the GPU but this one and its parents
    assert E.gpu_others("12, 300\n34, [N/A]\n\n[N/A], 5\n", {12}) == [34] and E.gpu_others("", set()) == []
    fake = lambda out: types.SimpleNamespace(stdout=out)  # noqa: E731
    mine = "".join(f"{x}, [N/A]\n" for x in (os.getpid(), os.getppid()))
    smi = lambda used, apps: (lambda cmd, **k: fake(apps if "compute-apps" in cmd[1] else used))  # noqa: E731
    with patched((E.subprocess, "run", smi("500\n", mine))):
        assert E.gpu_free()[0], E.gpu_free()
    with patched((E.subprocess, "run", smi("500\n", mine + "999999, 800\n"))):
        ok, why = E.gpu_free()
        assert not ok and "999999" in why and str(os.getpid()) not in why, why
    with patched((E.subprocess, "run", smi("2500\n", ""))):
        assert not E.gpu_free()[0]
    # stamped result files, the dump identity
    with tempfile.TemporaryDirectory() as d:
        a1, a2 = E._write_stamped(d, "x", dict(v=np.float32(1.5))), E._write_stamped(d, "x", dict(v=2))
        assert a1 != a2 and json.load(open(a1)) == dict(v=1.5) and len(os.listdir(d)) == 2, "a result file is never skipped or overwritten"
        open(os.path.join(d, "f.bin"), "wb").write(b"abc")
        fid = DU.file_id(os.path.join(d, "f.bin"))
        assert fid["sha256"] == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" and fid["mtime"].endswith("UTC"), fid
    print("numbers: the samples, the paired junction F1 on a hand case "
          "(pooled counts 0.4, interval 0 .. 1; a = b gives 0; the draws (scenes, B, seed) of qgraph_eval.paired), --ref-cell parsed and refused without a "
          "variant, gpu_free without this process and its parents, stamped result files, "
          "the dump identity: ok")


def test_timing():
    if not CACHE_OK or not os.path.exists(SMOKE):
        print("timing: SKIPPED (no cache or no smoke model)")
        return
    b_run = os.path.join(E.RUNS, "e292_a_s0")
    if not os.path.exists(os.path.join(b_run, "model.pt")):
        print("timing: SKIPPED (no B' run)")
        return
    import glob
    with tempfile.TemporaryDirectory() as runs:
        os.makedirs(os.path.join(runs, "h"))
        torch.save(torch.load(SMOKE, map_location="cpu", weights_only=False), os.path.join(runs, "h", "model.pt"))
        K = DU.open_cache("val", 0).K
        t_args = ["timing", "--run", "h", "--cpu", "--frames", "2", "--repeats", "1"]
        E.timing(E.parse_args(t_args + ["--b-run", "runs/e292_a_s0"]), runs)
        E.timing(E.parse_args(t_args), runs)
        files = sorted(glob.glob(os.path.join(runs, "h", "token_timing_cpu_*.json")))
        assert len(files) == 2, files                                          # a second call never skips because a file exists
        ts = [json.load(open(f)) for f in files]
        t = next(x for x in ts if "whole" in x["median_ms"])
        # K = the cache's K by default; a CPU result is never evidence for G-cost
        assert all(x["K"] == K and x["quiet"] in (True, False) and x["usable_for_gcost"] is False for x in ts), ts
        assert set(t["median_ms"]) == {"head", "bprime", "whole"} and t["params"] == JK.count_params(JK.JTokenHead()) and 0.05 < t["gmacs_head"] < 20 and t["device"] == "cpu" and t["params_whole_path"] == t["params"] + t["params_bprime"] < 2.74e6, t
        must_fail(E.timing, E.parse_args(t_args + ["--K", str(K + 1)]), runs)                                         # K above the cache's K
        print(f"timing: the code path on the CPU, "
              f"K {K}: head {t['median_ms']['head']:.0f} ms, whole {t['median_ms']['whole']:.0f} ms, {t['params']} parameters, {t['gmacs_head']:.2f} GMACs, two stamped files: ok")


def _plant_pnone(path, toks):
    """p_none 0.55 / 0.65 on the first 12 valid tokens of every frame of the dump at `path` (toks: the cache tokens of its frames), keep and record made
    consistent, written back: the keep thresholds 0.5 / 0.6 / 0.7 keep other nodes (the untrained head keeps every valid token) -> (dump, planted tokens)"""
    import pickle
    d = pickle.load(open(path, "rb"))
    planted = 0
    for f, t in zip(d["frames"], toks):
        v = np.flatnonzero(t["valid"])[:12]
        f["pnone"][v] = np.where(np.arange(len(v)) % 2, np.float32(0.65), np.float32(0.55))
        f["keep"] = t["valid"] & (f["pnone"] < np.float32(0.5))
        f["rec"] = RO.decode_variant(f, t["valid"])["rec"]
        planted += len(v)
    pickle.dump(d, open(path, "wb"))
    return d, planted


def test_sweep():
    """the sweep on 3 cache frames with the untrained head (it keeps nodes and links): the 36 cells of the per-class grid, the numbers move monotonically in the
    counts of each class, the table is never overwritten"""
    import shutil
    if not CACHE_OK or not os.path.exists(SMOKE):
        print("sweep: SKIPPED (no cache or no smoke model)")
        return
    with tempfile.TemporaryDirectory() as tmp:
        runs, out = os.path.join(tmp, "runs"), os.path.join(tmp, "out")
        os.makedirs(os.path.join(runs, "h"))
        os.makedirs(out)
        ck = torch.load(SMOKE, map_location="cpu", weights_only=False)
        ck["state"] = floor_model().state_dict()
        torch.save(ck, os.path.join(runs, "h", "model.pt"))
        PR.dump(E.parse_args(["dump", "--run", "h", "--seed", "0", "--cpu", "--max", "3"]), runs)
        toks = [DU.open_cache("val", 0)[i]["tokens_np"] for i in range(3)]
        d, planted = _plant_pnone(os.path.join(runs, "h", "token_val_n3.pkl"), toks)
        sw = ["sweep", "--run", "h", "--seed", "0"]
        gone = (["ensemble", "--runs", "h,g", "--seed", "0"], ["anatomy", "--run", "h", "--seed", "0"],
                ["live-diff", "--run", "h", "--seed", "0", "--against", "g"], ["check-layer1", "--seed", "0"],
                # the diagnostics of closed cards (tag v1)
                ["score", "--run", "h", "--seed", "0", "--argmax"], ["dump", "--run", "h", "--seed", "0", "--drop", "0.17"],
                ["score", "--run", "h", "--seed", "0", "--drop-seed", "1"])
        for bad in (sw + ["--max", "3"], sw + ["--split", "val", "--grid", "default"], ["ctl", "--seed", "0", "--ident", "e292_a"],
                    ["fixture", "--seed", "0", "--split", "val"], ["check-parity", "--run", "h", "--seed", "0"]) + gone:
            # --split is required; the 24-cell grid and the commands ctl / fixture / check-parity are gone (D117; argparse exits)
            try:
                E.parse_args(bad)
            except SystemExit:
                continue
            raise RuntimeError(f"{bad} was accepted")
        # E375: 36 cells, gate off, the champion's cell among them
        grid = E.SWEEP_GRIDS["perclass"]
        assert list(E.SWEEP_GRIDS) == ["perclass"] and len(grid) == 36 and set(grid) == {(lt, ltl, kt, False) for lt in (0.3, 0.2, 0.1) for ltl in (0.3, 0.2, 0.1, 0.05) for kt in (0.5, 0.6, 0.7)} and (0.3, 0.2, 0.6, False) in grid, grid
        pp = E.sweep(E.parse_args(["sweep", "--run", "h", "--seed", "0", "--split", "val", "--max", "3"]), runs, out)        # no --grid: the per-class grid
        pc = json.load(open(pp))
        prow = pc["rows"]
        pcell = {(r["link_thr"], r["link_thr_long"], r["keep_thr"]): r for r in prow}
        assert os.path.basename(pp) == "h_token_sweep_perclass_n3.json" and pc["grid"] == "perclass" and list(pcell) == [x[:3] for x in grid] and not any(r["none_gate"] or r["record"] for r in prow), list(pcell)
        assert (pc["every"], pc["max"]) == (1, 3) and "drop" not in pc and pc["dump"]["sha256"] and "steps" in pc and all(r["frames"] == 3 for r in prow), pc.keys()
        assert all(list(r) == ["link_thr", "link_thr_long", "keep_thr", "none_gate", "record", "frames", "kept_nodes_per_frame", "links_per_frame",
                               *E.SWEEP_KEYS, *E.JUNCTION_KEYS, "junction_points_per_frame", "long_links_per_frame",
                               "node_link_long_P", "node_link_long_R"] for r in prow), "the per-class table keeps its rows and keys"
        assert all(np.isfinite(r[k]) for r in prow for k in E.JUNCTION_KEYS + ("junction_points_per_frame", "long_links_per_frame")), "the junction numbers and the long links of every row"
        # --jobs 3: the same table, the same order (forked cells; jobs 1 is the call above)
        out3 = os.path.join(tmp, "out_jobs")
        os.makedirs(out3)
        pj = json.load(open(E.sweep(E.parse_args(["sweep", "--run", "h", "--seed", "0", "--split", "val", "--max", "3", "--jobs", "3"]), runs, out3)))
        assert pj["rows"] == prow, "sweep --jobs 3 gives the rows of the serial sweep, to the last digit"
        from lane_center.evaluation import qgraph_eval as QE
        r0 = pcell[(0.1, 0.05, 0.6)]                                                                        # one row against a direct scoring of its decode
        d0 = E.score_preds([RO.frame_prediction(t, RO.decode_variant(f, t["valid"], 0.1, 0.6, False, 0.05), "rec", 0.6) for f, t in zip(d["frames"], toks)],
                           QE.val_frames()[:3], log=lambda *a, **k: None)
        # predicted, GT, matched junction points of the 3 frames (three different counts: a mix-up shows)
        jn = np.sum([c["lane"]["junc"] for c in d0["rec"]["graph"]], 0)
        assert len(set(jn.tolist())) == 3 and abs(r0["junction_points_per_frame"] * r0["frames"] - jn[0]) < 1e-9 and all(r0[k] == d0["graph"][k] for k in E.JUNCTION_KEYS), (jn, r0)
        assert all(r[f"node_link_long_{k}"] is not None for r in prow for k in "PR") and (r0["node_link_long_P"], r0["node_link_long_R"]) == (d0["nodes"]["link_long_P"], d0["nodes"]["link_long_R"]), r0
        n_short = lambda r: round((r["links_per_frame"] - r["long_links_per_frame"]) * r["frames"])  # noqa: E731
        n_long = lambda r: round(r["long_links_per_frame"] * r["frames"])  # noqa: E731
        S, L = E.PERCLASS_SHORT, E.PERCLASS_LONG
        for kt in E.SWEEP_KEEP:
            for ltl in L:
                ch = [pcell[(lt, ltl, kt)] for lt in S]
                assert all(n_short(x) <= n_short(y) for x, y in zip(ch, ch[1:])) and len({n_long(x) for x in ch}) == 1, "a lower short threshold only adds short links"
            for lt in S:
                ch = [pcell[(lt, ltl, kt)] for ltl in L]
                assert all(n_long(x) <= n_long(y) for x, y in zip(ch, ch[1:])) and len({n_short(x) for x in ch}) == 1, "a lower long threshold only adds long links"
        for lt in S:
            for ltl in L:
                kn = [pcell[(lt, ltl, kt)]["kept_nodes_per_frame"] for kt in E.SWEEP_KEEP]
                assert all(x < y for x, y in zip(kn, kn[1:])), "the planted p_none 0.55 / 0.65: each higher keep threshold adds nodes"
        added_s, added_l = (n_short(pcell[(0.1, 0.3, 0.6)]) - n_short(pcell[(0.3, 0.3, 0.6)]), n_long(pcell[(0.3, 0.05, 0.6)]) - n_long(pcell[(0.3, 0.3, 0.6)]))
        assert added_s > 0 and added_l > 0 and len({r["topo_F1"] for r in prow}) > 1, (added_s, added_l)
        must_fail(E.sweep, E.parse_args(["sweep", "--run", "h", "--seed", "0", "--split", "val", "--max", "3", "--grid", "perclass"]), runs, out)
        print(f"sweep: the per-class grid (36 cells, the only one: no --grid gives it, 'default' refused; the removed commands ctl / fixture / check-parity / ensemble / anatomy / live-diff / check-layer1 and the options --argmax / --drop refused) on 3 frames of an untrained head with {planted} planted p_none in [0.5, 0.7), the rows and keys of before, a lower short / long threshold "
              f"adds links of its class only (keep 0.6: short 0.1 adds {added_s}, long 0.05 adds {added_l}), kept nodes rise strictly with the keep threshold, --split required, the file names every / max / steps / the dump's sha256, "
              f"never overwritten, junction numbers per row (one row = a direct scoring: {jn[0]:.0f} predicted junction points, long-link P / R): ok")


def test_every():
    """--every N: the sample, the file names, the meta of the dump, and score / sweep reading the subset back (frames 0, 3, 6 of VAL with --max 3; the TRAIN
    sample every third = 291 frames)"""
    s = DU.sample(8414, "train")
    assert len(DU.sample(8414, "train", 3)) == 291 and DU.sample(8414, "train", 3).tolist() == s[::3].tolist() and DU.sample(873, "val", 3).tolist()[:3] == [0, 3, 6] and DU.sample(873, "val", 1).tolist() == list(range(873))
    if not CACHE_OK or not os.path.exists(SMOKE):
        print("every: the sample ok, the dump / score / sweep part SKIPPED (no cache or smoke model)")
        return
    from lane_center.evaluation import qgraph_eval as QE
    ds = DU.open_cache("val", 0)
    with tempfile.TemporaryDirectory() as tmp:
        runs, scratch = os.path.join(tmp, "runs"), os.path.join(tmp, "scratch")
        out = os.path.join(scratch, "out")
        os.makedirs(os.path.join(runs, "h"))
        os.makedirs(out)
        ck = torch.load(SMOKE, map_location="cpu", weights_only=False)
        ck["state"] = floor_model().state_dict()                                                       # an untrained head that keeps nodes and links
        torch.save(ck, os.path.join(runs, "h", "model.pt"))
        PR.dump(E.parse_args(["dump", "--run", "h", "--seed", "0", "--cpu", "--every", "3", "--max", "3"]), runs)
        path = os.path.join(runs, "h", "token_val_every3_n3.pkl")
        toks = [ds[i]["tokens_np"] for i in (0, 3, 6)]
        d, _ = _plant_pnone(path, toks)                                                                 # the keep threshold of a reference cell matters
        assert d["meta"]["every"] == 3 and d["meta"]["idx"] == [0, 3, 6] and d["meta"]["tokens"] == [ds.tokens[i] for i in (0, 3, 6)] and [f["token"] for f in d["frames"]] == d["meta"]["tokens"], d["meta"]
        must_fail(PR.dump, E.parse_args(["dump", "--run", "h", "--seed", "0", "--cpu", "--every", "3", "--max", "3"]), runs)       # never overwritten
        c = E.score(E.parse_args(["score", "--run", "h", "--seed", "0", "--every", "3", "--max", "3"]), runs, out)
        assert sorted(os.listdir(out)) == ["h_token_card_rec_every3_n3.json"], os.listdir(out)
        fr = QE.val_frames()
        want = E.score_preds([RO.frame_prediction(t, f, "rec") for t, f in zip(toks, d["frames"])], [fr[i] for i in (0, 3, 6)], log=lambda *a,
                             **k: None)["graph"]
        assert c["frames"] == 3 and all(abs(c["metrics"][k] - want[k]) < 1e-12 for k in E.KEYS), "the card scores frames 0, 3, 6"
        # the record cell and the cell of the variant card below
        with patched((E, "SWEEP_GRIDS", dict(perclass=[(0.3, 0.3, 0.5, True), (0.1, 0.1, 0.6, False)]))):
            tab = json.load(open(E.sweep(E.parse_args(["sweep", "--run", "h", "--seed", "0", "--split", "val", "--every", "3", "--max", "3"]), runs, out)))
        assert os.path.exists(os.path.join(out, "h_token_sweep_perclass_every3_n3.json")) and tab["frames"] == 3 and len(tab["rows"]) == 2
        rec = next(r for r in tab["rows"] if r["record"])
        assert abs(rec["topo_F1"] - want["topo_F1"]) < 1e-12, "the record cell of the sweep is the record card on the same frames"
        v = E.score(E.parse_args(["score", "--run", "h", "--seed", "0", "--every", "3", "--max", "3", "--link-thr", "0.1", "--keep-thr", "0.6",
                                  "--no-none-gate"]), runs, out)
        row = next(r for r in tab["rows"] if not r["record"])
        assert all(abs(v["metrics"][k] - row[k]) < 1e-12 for k in E.SWEEP_KEYS), "a variant card equals its sweep cell"
        assert all(abs(v["info"]["record"][k] - want[k]) < 1e-12 for k in E.KEYS) and "topo_F1" in v["info"]["paired_vs_record"] and v["info"]["record_vs_stored_card"]["topo_F1"] == 0.0, "the record beside the variant"
        assert "decode_variant" in v["info"] and "link_thr_long" not in v["info"]["decode_variant"] and "ref_cell" not in v["info"], "one threshold: the card of before"
        # E375: a per-class variant against a reference cell that differs from it in every field (and short != long: a swap shows)
        pv = ["score", "--run", "h", "--seed", "0", "--every", "3", "--max", "3", "--link-thr", "0.3", "--link-thr-long", "0.05", "--keep-thr", "0.6",
              "--no-none-gate"]
        w = E.score(E.parse_args(pv + ["--ref-cell", "0.1,0.2,0.5,on"]), runs, out)
        assert os.path.exists(os.path.join(out, "h_token_card_rec_lt0.3_ltl0.05_kt0.6_nng_every3_n3.json")) and (w["info"]["decode_variant"]["link_thr"], w["info"]["decode_variant"]["link_thr_long"]) == (0.3, 0.05), w["info"]["decode_variant"]
        direct = lambda lt, ltl, kt, gate: E.score_preds([RO.frame_prediction(t, RO.decode_variant(f, t["valid"], lt, kt, gate, ltl), "rec", kt) for t, f in zip(toks, d["frames"])], [fr[i] for i in (0, 3, 6)], log=lambda *a, **k: None)  # noqa: E731
        dw, d1, d0 = direct(0.3, 0.05, 0.6, False), direct(0.3, None, 0.6, False), direct(0.1, 0.2, 0.5, True)
        assert all(abs(w["metrics"][k] - dw["graph"][k]) < 1e-12 for k in E.KEYS) and any(dw["graph"][k] != d1["graph"][k] for k in E.KEYS), "the card is the per-class decode (and differs from one threshold 0.3)"
        assert E.junction_numbers(dw["rec"]["graph"]) == {k: dw["graph"][k] for k in E.JUNCTION_KEYS}, "junction_numbers = the scorer's junction numbers"
        rc, pvr = w["info"]["ref_cell"], w["info"]["paired_vs_ref_cell"]
        assert (rc["link_thr"], rc["link_thr_long"], rc["keep_thr"], rc["none_gate"]) == (0.1, 0.2, 0.5, True) and all(rc[k] == d0["graph"][k] for k in E.KEYS + ("junction_P", "junction_R")), "the reference cell = a direct scoring of its decode"
        assert all(abs(pvr[k]["diff"] - (w["metrics"][k] - d0["graph"][k])) < 1e-12 and np.isfinite(pvr[k]["lo"]) and np.isfinite(pvr[k]["hi"]) for k in ("topo_F1", "junction_F1")), pvr
        # long = short: the name of the card v, never overwritten
        must_fail(E.score, E.parse_args(pv[:9] + ["--link-thr", "0.1", "--link-thr-long", "0.1", "--keep-thr", "0.6", "--no-none-gate"]), runs, out)
    print("every: the TRAIN sample every third = 291 frames; dump --every 3 --max 3 takes VAL frames 0, 3, 6 (file token_val_every3_n3.pkl, meta every / idx / "
          "tokens, never overwritten), score and sweep read it back (names ..._every3_n3), the card and the sweep's record cell equal a direct scoring of "
          "frames 0, 3, 6, "
          "a variant card equals its sweep cell and carries the record of the same dump (paired, against the stored record card); a per-class card (_ltl0.05) "
          "equals a direct scoring of the per-class decode and "
          "carries its reference cell (planted p_none; a cell that differs in every field = a direct scoring of its decode) with the paired topo / junction F1 "
          "(diff = card - reference); a long threshold equal to the short one is the card of before: ok")


def test_score_max():
    """dump then score of 3 frames, end to end on a smoke head: the card in the out folder; a dump of another run and a dump made with the removed --drop are
    refused"""
    import pickle
    if not CACHE_OK or not os.path.exists(SMOKE):
        print("score_max: SKIPPED (no cache or smoke model)")
        return
    with tempfile.TemporaryDirectory() as tmp:
        runs, scratch = os.path.join(tmp, "runs"), os.path.join(tmp, "scratch")
        out = os.path.join(scratch, "out")
        os.makedirs(os.path.join(runs, "h"))
        os.makedirs(out)
        torch.save(torch.load(SMOKE, map_location="cpu", weights_only=False), os.path.join(runs, "h", "model.pt"))
        PR.dump(E.parse_args(["dump", "--run", "h", "--seed", "0", "--cpu", "--max", "3"]), runs)
        c = E.score(E.parse_args(["score", "--run", "h", "--seed", "0", "--max", "3"]), runs, out)
        assert c["frames"] == 3 and os.listdir(out) == ["h_token_card_rec_n3.json"] and not os.path.exists(os.path.join(runs, "h", "token_card_rec.json")) and c["protocol"]["reference"].startswith("val")
        assert "plain_b" not in c["info"] and "drop" not in c["info"], sorted(c["info"])
        v = E.score(E.parse_args(["score", "--run", "h", "--seed", "0", "--max", "3", "--link-thr", "0.1", "--keep-thr", "0.6", "--no-none-gate"]), runs, out)
        assert os.path.exists(os.path.join(out, "h_token_card_rec_lt0.1_kt0.6_nng_n3.json")), os.listdir(out)
        dv = v["info"]["decode_variant"]
        assert (dv["link_thr"], dv["keep_thr"], dv["none_gate"]) == (0.1, 0.6, False), dv
        for f in os.listdir(out):
            if f.startswith("h_token_card"):
                os.remove(os.path.join(out, f))
        d = pickle.load(open(os.path.join(runs, "h", "token_val_n3.pkl"), "rb"))                       # a dump of another run is refused
        d["meta"]["run"] = "other"
        pickle.dump(d, open(os.path.join(runs, "h", "token_val_n3.pkl"), "wb"))
        try:
            E.score(E.parse_args(["score", "--run", "h", "--seed", "0", "--max", "3"]), runs, out)
        except LaneError as e:
            assert "not the dump of this read-out" in str(e), e
        else:
            raise RuntimeError("a dump of another run was scored")
        # a stored dump of the removed degraded read-out: refused by name; drop 0 (every dump of before) still reads
        d["meta"].update(run="h", drop=0.17, drop_seed=0)
        pickle.dump(d, open(os.path.join(runs, "h", "token_val_n3.pkl"), "wb"))
        refused_with(E.score, "--drop 0.17: the degraded read-out no longer exists (the tag v1 keeps it)",
                     E.parse_args(["score", "--run", "h", "--seed", "0", "--max", "3"]), runs, out)
        d["meta"].update(drop=0.0)
        pickle.dump(d, open(os.path.join(runs, "h", "token_val_n3.pkl"), "wb"))
        assert E.score(E.parse_args(["score", "--run", "h", "--seed", "0", "--max", "3"]), runs, out)["metrics"] == c["metrics"], "a stored dump that names --drop 0 reads as before"
    print("score_max: dump --max 3, score --max 3: the card in the out folder; a dump of another run and a dump made with --drop are refused, a stored dump "
          "with drop 0 reads: ok")


def test_graphs():
    """graphs: the delivered graphs of a dump in the schema of pass1.pkl (3 VAL frames of the untrained head), a second system appended, a duplicate name
    refused, the per-frame table pooled = the scorer's topo F1; mutants: a frame order swap and a GT field in a system record fail `check_graphs`"""
    import pickle
    if not CACHE_OK or not os.path.exists(SMOKE):
        print("graphs: SKIPPED (no cache or no smoke model)")
        return
    from lane_center.evaluation import qgraph_eval as QE
    with tempfile.TemporaryDirectory() as tmp:
        runs = os.path.join(tmp, "runs")
        os.makedirs(os.path.join(runs, "h"))
        ck = torch.load(SMOKE, map_location="cpu", weights_only=False)
        ck["state"] = floor_model().state_dict()
        torch.save(ck, os.path.join(runs, "h", "model.pt"))
        PR.dump(E.parse_args(["dump", "--run", "h", "--seed", "0", "--cpu", "--max", "3"]), runs)
        out = os.path.join(tmp, "g", "graphs.pkl")
        os.makedirs(os.path.dirname(out))
        g_args = ["graphs", "--run", "h", "--seed", "0", "--max", "3", "--out", out]
        E.graphs(E.parse_args(g_args + ["--name", "S1"]), runs)
        E.graphs(E.parse_args(g_args + ["--name", "S1_v", "--link-thr", "0.1", "--link-thr-long", "0.05", "--keep-thr", "0.6", "--no-none-gate"]), runs)
        must_fail(E.graphs, E.parse_args(g_args + ["--name", "S1"]), runs)                                    # a name the file holds
        doc, tab = pickle.load(open(out, "rb")), json.load(open(os.path.join(tmp, "g", "perframe_table.json")))
        frames = QE.val_frames()[:3]
        E.check_graphs(doc, frames)
        r0 = doc["frames"][0]
        assert sorted(r0) == ["gt", "k", "man_pts", "n_man", "row", "scene", "sys", "token"] and sorted(r0["sys"]) == ["S1", "S1_v"] and sorted(r0["gt"][0]) == ["kinds", "pts", "tier", "vis"] and r0["gt"][0]["tier"].dtype == np.int8
        ds = DU.open_cache("val", 0)
        d = pickle.load(open(os.path.join(runs, "h", "token_val_n3.pkl"), "rb"))
        want = E.score_preds([RO.frame_prediction(ds[i]["tokens_np"], f, "rec") for i, f in enumerate(d["frames"])], frames, log=lambda *x,
                             **k: None)["graph"]["topo_F1"]
        want_v = E.score_preds([RO.frame_prediction(ds[i]["tokens_np"], RO.decode_variant(f, ds[i]["tokens_np"]["valid"], 0.1, 0.6, False, 0.05), "rec",
                                                    0.6) for i, f in enumerate(d["frames"])], frames, log=lambda *x, **k: None)["graph"]["topo_F1"]
        assert abs(tab["sys"]["S1"]["pooled_topo_F1"] - want) < 1e-12 and len(tab["sys"]["S1"]["topo_F1"]) == 3 and tab["sys"]["S1_v"]["decode"] == "rec_lt0.1_ltl0.05_kt0.6_nng", tab["sys"]["S1"]
        assert abs(tab["sys"]["S1_v"]["pooled_topo_F1"] - want_v) < 1e-12, "the variant's graphs are the per-class decode"
        swapped = dict(doc, frames=[doc["frames"][1], doc["frames"][0], doc["frames"][2]])
        must_fail(E.check_graphs, swapped, frames)
        leak = pickle.loads(pickle.dumps(doc))
        leak["frames"][1]["sys"]["S1"]["tier"] = np.zeros(3, np.int8)
        must_fail(E.check_graphs, leak, frames)
        real_replace = os.replace

        def killed_at_pickle(src, dst):                                                                     # a kill between the two renames
            if dst == out:
                raise OSError("killed")
            real_replace(src, dst)
        with patched((E.os, "replace", killed_at_pickle)):
            try:
                E.graphs(E.parse_args(g_args + ["--name", "S2"]), runs)
            except OSError:
                pass
        held = lambda: ("S2" in json.load(open(os.path.join(tmp, "g", "perframe_table.json")))["sys"], "S2" in pickle.load(open(out, "rb"))["frames"][0]["sys"])  # noqa: E731
        assert held() == (True, False), "the table is renamed first, the pickle last"
        # a name in the table only: the rest of an interrupted write, written again
        E.graphs(E.parse_args(g_args + ["--name", "S2"]), runs)
        assert held() == (True, True)
        must_fail(E.graphs, E.parse_args(g_args + ["--name", "S2"]), runs)
    print(f"graphs: 3 VAL frames in the schema of pass1.pkl (k, token, row, scene, gt pieces with tier / vis / kinds, maneuvers, sys lines + maneuver counts), a second system appended, a duplicate refused, the per-frame table "
          f"pooled = the scorer's topo F1 ({want:.4f}); mutants (frame order swap, a GT field in a system record) fail; a kill between the renames leaves the name in the table only, the rerun completes it: ok")


def _floor_run(runs, name="h", seed=0, **args):
    """a run folder `runs/<name>` with the smoke checkpoint carrying the untrained head (it keeps nodes and links; args seed = `seed`, + `args`)"""
    os.makedirs(os.path.join(runs, name))
    ck = torch.load(SMOKE, map_location="cpu", weights_only=False)
    ck["state"], ck["args"] = floor_model().state_dict(), dict(ck["args"], seed=seed, **args)
    torch.save(ck, os.path.join(runs, name, "model.pt"))


def test_ref_run():
    """score --ref-run: `same_tokens` refuses other frames, cells or valid tokens; on 3 cache frames of the untrained head with planted p_none: the run itself
    as reference at a variant cell (which differs from the record) gives its own numbers, diff 0 and the interval [0, 0]; a reference with no node delivers
    nothing, so the diff is the card's own number (also at the record decode); the card _vs_<run> sits beside the card without it, neither is overwritten;
    refused: a reference of another cache seed, a reference run whose args name a cache root of its own (a removed option: by name, with the tag)"""
    import pickle
    import shutil
    r = dict(idx=np.arange(2), fr=[dict(token="a", cell=np.arange(4)), dict(token="b", cell=np.arange(4) + 9)], valid=[np.ones(4, bool), np.ones(4, bool)])
    E.same_tokens(r, pickle.loads(pickle.dumps(r)))
    muts = dict(frames=lambda x: x["fr"][1].update(token="c"), idx=lambda x: x.update(idx=np.arange(1, 3)),
                cells=lambda x: x["fr"][0]["cell"].__setitem__(2, 99), valid=lambda x: x["valid"][1].__setitem__(0, False))
    for mut in muts.values():
        x = pickle.loads(pickle.dumps(r))
        mut(x)
        must_fail(E.same_tokens, r, x)
    if not CACHE_OK or not os.path.exists(SMOKE):
        print("ref_run: same_tokens ok, the cache part SKIPPED (no cache or smoke model)")
        return
    with tempfile.TemporaryDirectory() as tmp:
        runs, scratch = os.path.join(tmp, "runs"), os.path.join(tmp, "scratch")
        out = os.path.join(scratch, "out")
        os.makedirs(out)
        for name, seed in (("h", 0), ("g", 0), ("g1", 1)):
            _floor_run(runs, name, seed)
        PR.dump(E.parse_args(["dump", "--run", "h", "--seed", "0", "--cpu", "--max", "3"]), runs)
        toks = [DU.open_cache("val", 0)[i]["tokens_np"] for i in range(3)]
        d, _ = _plant_pnone(os.path.join(runs, "h", "token_val_n3.pkl"), toks)
        # g: the same frames and tokens, no node kept at any threshold
        g = pickle.loads(pickle.dumps(d))
        g["meta"]["run"] = "g"
        for f, t in zip(g["frames"], toks):
            f["pnone"][:] = 1.0
            f["keep"][:] = False
            f["rec"] = RO.decode_variant(f, t["valid"])["rec"]
        pickle.dump(g, open(os.path.join(runs, "g", "token_val_n3.pkl"), "wb"))
        shutil.copy(os.path.join(runs, "h", "token_val_n3.pkl"), os.path.join(runs, "g1", "token_val_n3.pkl"))
        base, var = ["score", "--run", "h", "--seed", "0", "--max", "3"], ["--link-thr", "0.3", "--link-thr-long", "0.05", "--keep-thr", "0.6", "--no-none-gate"]
        plain = E.score(E.parse_args(base + var), runs, out)
        own = E.score(E.parse_args(base + var + ["--ref-run", "h"]), runs, out)
        stem = "h_token_card_rec_lt0.3_ltl0.05_kt0.6_nng_n3"
        assert os.path.exists(os.path.join(out, stem + ".json")) and os.path.exists(os.path.join(out, stem + "_vs_h.json")) and "ref_run" not in plain["info"], os.listdir(out)
        must_fail(E.score, E.parse_args(base + var + ["--ref-run", "h"]), runs, out)                       # never overwritten
        rf, pr = own["info"]["ref_run"], own["info"]["paired_vs_ref_run"]
        assert any(own["info"]["record"][k] != own["metrics"][k] for k in E.KEYS), "the variant cell differs from the record on these frames"
        assert all(own["metrics"][k] == plain["metrics"][k] == rf[k] for k in E.KEYS + ("junction_P", "junction_R")) and rf["run"] == "h" and rf["dump"]["sha256"], rf
        assert all((pr[k]["diff"], pr[k]["lo"], pr[k]["hi"]) == (0.0, 0.0, 0.0) for k in ("topo_F1", "junction_F1", "junction_P")) and rf["cell"] == "the decode of this card", {k: pr[k] for k in ("topo_F1", "junction_F1")}
        # the card's own cell: the default's name (no _rc), never overwritten
        must_fail(E.score, E.parse_args(base + var + ["--ref-run", "h", "--ref-run-cell", "0.3,0.05,0.6,off"]), runs, out)
        # E376 v2: the reference read at ANOTHER cell = the --ref-cell of the same cell on the same dump (a self-pair across two cells: a hand-known pair)
        cross = E.score(E.parse_args(base + var + ["--ref-cell", "0.1,0.2,0.5,on", "--ref-run", "h", "--ref-run-cell", "0.1,0.2,0.5,on"]), runs, out)
        ci = cross["info"]
        assert os.path.exists(os.path.join(out, stem + "_vs_h_rc0.1_0.2_0.5_on.json")) and ci["ref_run"]["cell"] == dict(link_thr=0.1, link_thr_long=0.2, keep_thr=0.5, none_gate=True), ci["ref_run"]["cell"]
        assert all(ci["ref_run"][k] == ci["ref_cell"][k] for k in E.KEYS + ("junction_P", "junction_R")) and ci["paired_vs_ref_run"] == ci["paired_vs_ref_cell"] and ci["paired_vs_ref_run"]["topo_F1"]["diff"] != 0, ci["paired_vs_ref_run"]["topo_F1"]
        emp = E.score(E.parse_args(base + var + ["--ref-run", "g"]), runs, out)
        rf, pr = emp["info"]["ref_run"], emp["info"]["paired_vs_ref_run"]
        assert (rf["topo_F1"], rf["junction_F1"]) == (0.0, 0.0) and emp["metrics"]["topo_F1"] > 0, rf
        assert all(abs(pr[k]["diff"] - emp["metrics"][k]) < 1e-12 for k in ("topo_F1", "junction_F1")), "this run minus the reference: the card's own number"
        # the record decode against the reference's same decode
        c = E.score(E.parse_args(base + ["--ref-run", "g"]), runs, out)
        assert os.path.exists(os.path.join(out, "h_token_card_rec_n3_vs_g.json")) and c["info"]["ref_run"]["topo_F1"] == 0.0 and abs(c["info"]["paired_vs_ref_run"]["topo_F1"]["diff"] - c["metrics"]["topo_F1"]) < 1e-12
        must_fail(E.score, E.parse_args(base + var + ["--ref-run", "g1"]), runs, out)                       # a run of another cache seed
        must_fail(E.score, E.parse_args(base + var + ["--ref-run-cell", "0.1,0.2,0.5,on"]), runs, out)      # a reference cell without a reference run
        # p: a run on a cache root of its own (E383): the option no longer exists, no read-out opens it
        _floor_run(runs, "p", 0, cache="runs/other_cache")
        refused_with(PR.dump, "{'cache': 'runs/other_cache'}: options that no longer exist (the tag v1 keeps them)",
                     E.parse_args(["dump", "--run", "p", "--seed", "0", "--cpu", "--max", "3"]), runs)
    print(f"ref_run: same_tokens refuses other frames / idx / cells / valid tokens ({len(muts)} mutants); on 3 cache frames the run itself as reference at a variant cell (not the record's numbers) = its own numbers, diff 0, interval [0, 0]; "
          f"--ref-run-cell at the card's own cell = the default (same name); at another cell (_rc0.1_0.2_0.5_on) = --ref-cell of that cell exactly (numbers and interval); an empty reference = 0, so the diff is the card's own number "
          f"(topo F1 {emp['metrics']['topo_F1']:.4f}; also at the record decode); _vs_<run> beside the card without it, never overwritten; refused: another cache seed, a cell without a run, and a "
          "run whose args name a cache root of its own (the removed option, by name and tag): ok")


def _cell_rows(cells):
    """rows of a per-class sweep table from {(short, long, keep): (topo F1, junction F1, lanes found, dup_frac)}, none gate off"""
    return [dict(link_thr=s, link_thr_long=l_, keep_thr=k, none_gate=False, topo_F1=t, junction_F1=j, lanes_found=n, dup_frac=d) for (s, l_, k),
            (t, j, n, d) in cells.items()]


def test_choose_cell():
    """`pick_cell` (E375's rule as pinned in E377 / E378) on hand tables: dup_frac 0.05 is eligible, 0.06 not; lanes found 0.010 under the reference cell's not;
    the window T - 0.005; the highest junction F1 in it; a tie in junction F1 to the cell nearest the reference (short first); equal distances to the higher
    threshold; no eligible cell: the reference cell; two tables: the mean row by row; 6 textual mutants. `choose-cell`: the table of a run folder, the json name
    (one run, two runs, another reference), never overwritten (a stored choice is recomputed and printed; another cell refused), a default-grid table refused"""
    base = {(0.3, 0.2, 0.6): (0.660, 0.25, 0.70, 0.04), (0.2, 0.2, 0.6): (0.668, 0.26, 0.70, 0.05), (0.1, 0.05, 0.7): (0.700, 0.30, 0.70, 0.06),
            (0.3, 0.05, 0.5): (0.690, 0.30, 0.68, 0.01),
            (0.3, 0.1, 0.6): (0.6645, 0.26, 0.70, 0.03), (0.1, 0.3, 0.6): (0.662, 0.40, 0.70, 0.01)}
    # T 0.668 (0.2, 0.2, 0.6: dup 0.05 eligible); (0.1, 0.05, 0.7) dup 0.06, (0.3, 0.05, 0.5) lanes 0.68 < 0.69 not; (0.1, 0.3, 0.6) under the window
    a_ = _cell_rows(base)
    b_ = _cell_rows({**base, (0.2, 0.3, 0.6): (0.666, 0.27, 0.70, 0.02)})                    # + a window cell with a higher junction F1
    # equal keep distances 0.25 to the reference keep 0.5
    c_ = _cell_rows({(0.3, 0.2, 0.5): (0.60, 0.3, 0.70, 0.0), (0.3, 0.2, 0.25): (0.70, 0.3, 0.70, 0.0), (0.3, 0.2, 0.75): (0.70, 0.3, 0.70, 0.0)})
    # the second seed: (0.3, 0.1, 0.6) lower, the mean 0.65725 under the window
    d_ = _cell_rows({**base, (0.3, 0.1, 0.6): (0.650, 0.26, 0.70, 0.03)})
    cases = [(([a_],), (0.3, 0.1, 0.6, False)), (([b_],), (0.2, 0.3, 0.6, False)), (([c_], (0.3, 0.2, 0.5, False)), (0.3, 0.2, 0.75, False)),
             (([a_, d_],), (0.2, 0.2, 0.6, False)),
             (([_cell_rows({k: v[:3] + (0.06,) for k, v in base.items()})],), E.D115)]
    got = [E.pick_cell(*x)["cell"] for x, _ in cases]
    assert got == [w for _, w in cases], got
    r = E.pick_cell([a_])
    assert (r["T"], sorted(r["window"])) == (0.668, [(0.2, 0.2, 0.6, False), (0.3, 0.1, 0.6, False)]) and len(r["eligible"]) == 4, r
    assert E.pick_cell([_cell_rows({k: v[:3] + (0.06,) for k, v in base.items()})])["eligible"] == []
    must_fail(E.pick_cell, [a_, b_])                                                         # other cells
    must_fail(E.pick_cell, [a_], (0.3, 0.3, 0.6, False))                                     # the reference cell is not in the table
    mut = {"dup_frac < 0.05": ('r["dup_frac"] <= CHOOSE_DUP', 'r["dup_frac"] < CHOOSE_DUP'), "no window": ("T - CHOOSE_WINDOW)", "T)"),
           "ties long before short": ("abs(c[0] - ref[0]), abs(c[1] - ref[1])", "abs(c[1] - ref[1]), abs(c[0] - ref[0])"),
           "no lanes bound": (' and r["lanes_found"] >= rows[ref]["lanes_found"] - CHOOSE_LANES', ""),
           "no junction key": ('-rows[c]["junction_F1"], ', ""), "the lower thresholds on a tie": ("-c[0], -c[1], -c[2]", "c[0], c[1], c[2]"),
           "the first table only": ("sum(t[c][k] for t in cells) / len(cells)", "cells[0][c][k]")}
    for name, (old, new) in mut.items():
        fn = _mutant(E.pick_cell, old, new)
        assert [fn(*x)["cell"] for x, _ in cases] != [w for _, w in cases], name
    with tempfile.TemporaryDirectory() as tmp:
        runs, out = os.path.join(tmp, "runs"), os.path.join(tmp, "out")
        for name, rows in (("h", a_), ("g", d_)):
            E.write_json(os.path.join(runs, name, "token_sweep_perclass_train_every3.json"), dict(grid="perclass", split="train", every=3, rows=rows))
        # a table without the per-class grid
        E.write_json(os.path.join(runs, "x", "token_sweep_perclass_train_every3.json"), dict(split="train", every=3, rows=a_))
        cc = lambda *x: E.choose_cell(E.parse_args(["choose-cell", "--runs", *x]), runs)  # noqa: E731
        # the reference (0.3, 0.05, 0.5): lanes bound 0.67, its own topo F1 0.690 = T
        assert [cc("h")["cell"], cc("h,g")["cell"], cc("h", "--ref-cell", "0.3,0.05,0.5,off")["cell"]] == ["0.3,0.1,0.6,off", "0.2,0.2,0.6,off", "0.3,0.05,0.5,off"]
        names = sorted(os.listdir(os.path.join(runs, "h")))
        assert names == ["token_cell_perclass_train_every3.json", "token_cell_perclass_train_every3_mean_g.json",
                         "token_cell_perclass_train_every3_ref0.3_0.05_0.5_off.json", "token_sweep_perclass_train_every3.json"], names
        stored = os.path.join(runs, "h", names[0])
        before = open(stored).read()
        assert cc("h")["cell"] == "0.3,0.1,0.6,off" and open(stored).read() == before, "a stored choice is recomputed and printed, not written again"
        E.write_json(os.path.join(runs, "h", "token_sweep_perclass_train_every3.json"), dict(grid="perclass", split="train", every=3, rows=b_))
        must_fail(cc, "h")                                                                   # the table now gives another cell than the stored one
        must_fail(cc, "x")
        must_fail(cc, "h,h")
        assert cc("h", "--out-dir", out)["cell"] == "0.2,0.3,0.6,off" and os.listdir(out) == ["h_token_cell_perclass_train_every3.json"]
    print(f"choose_cell: hand tables (dup_frac 0.05 eligible / 0.06 not, lanes 0.010 under the reference not, the window, the junction F1 first, the short distance on a tie, the higher threshold on equal distances, the fall-back, the mean of "
          f"two tables), other cells / a missing reference refused, {len(mut)} mutants caught ({', '.join(mut)}); the command: names (one run, _mean_<R2>, _ref<cell>, --out-dir), a stored choice recomputed and not rewritten, "
          "another cell or a default-grid table or one run twice refused: ok")


@contextlib.contextmanager
def mutated(fn, old, new):
    """`fn` replaced in its own module by a textual mutant (one text replaced, found exactly once) compiled in the module's OWN globals, so that the patches of
    the block reach it; put back after the block"""
    import inspect
    src = inspect.getsource(fn)
    assert src.count(old) == 1, old
    mod = sys.modules[fn.__module__]
    with patched((mod, fn.__name__, fn)):
        exec(compile(src.replace(old, new), mod.__file__, "exec"), vars(mod))
        yield


def refused_with(fn, why, *a):
    """fn(*a) must fail an assertion or refuse its input (`LaneError`) with a message that holds `why`"""
    try:
        fn(*a)
    except (AssertionError, LaneError) as e:
        assert why in str(e), (why, str(e))
        return
    raise RuntimeError(f"accepted although it must be refused ({why})")


def test_live():
    """the live read-out. Hand: `same_tokens` pairs a live read-out by frame only (two live ones of one B' batch and device), `state_sha`,
    `same_tokens_as_cache` field by field, the refusals before anything is read. Cache + B' (runs/e292_a_s0): `live_source` (a cache-trained run reads
    runs/e292_a_s0, a joint run its b_state, train_nodes without b_state refused); a stub source that hands the CACHE tokens to the live path (the real label
    step, the real B' identity) and records its chunks: the live dump's records = the cache dump's (3 frames in one chunk; 10 frames: two head batches, chunks 4
    4 2), tokens_exact, tokens_np = the cache's, score / sweep --live = the cache read-outs with the live meta, the parity read (--ref-cache) with diff 0 and
    the interval [0, 0]; the frame-order guard (a mutant without it is accepted); a joint run with shifted, reversed tokens (B' at bs 2, chunks 2 1):
    tokens_exact on no frame, scored on its own tokens (a read_dump that takes the cache's is caught), sweep --live = a rebuild from its records, paired by
    frame with a run of the same B' batch (another batch refused); a z run (train_nodes 0) with a b_state equal to the base accepted; refused: a joint run on
    the cache path (dump, score, graphs), a fall-back to runs/e292_a_s0 (a mutant of live_source), a node head that did not move, a frozen run with a trained
    head, a moved pyramid, another b_sha256, the cache dump under the live name"""
    import pickle
    import shutil
    r = dict(idx=np.arange(2), fr=[dict(token="a", cell=np.arange(4)), dict(token="b", cell=np.arange(4) + 9)], valid=[np.ones(4, bool), np.ones(4, bool)],
             live=True, meta=dict(bs_b=4, device="cuda"))
    other = pickle.loads(pickle.dumps(dict(r, live=False)))
    other["fr"][0]["cell"][2], other["valid"][1][0] = 99, False
    # a live side: other cells and valid tokens of the same frames are paired
    E.same_tokens(r, other)
    E.same_tokens(r, dict(other, live=True))                                                                 # two live ones of one B' batch and device
    for meta in (dict(bs_b=8, device="cuda"), dict(bs_b=4, device="cpu")):
        refused_with(E.same_tokens, "another B' batch or device", r, dict(other, live=True, meta=meta))
    refused_with(E.same_tokens, "other tokens", dict(r, live=False), other)                                 # two cache read-outs: the cells
    x = pickle.loads(pickle.dumps(r))
    x["fr"][1]["token"] = "c"
    refused_with(E.same_tokens, "other frames", r, x)                                                        # other frames: refused, live or not
    sd = {"nodes.w": torch.arange(4.0), "pyr.b": torch.ones(2, dtype=torch.int64)}
    assert DU.state_sha(sd) == DU.state_sha(dict(reversed(list(sd.items())))) and DU.state_sha(sd, "nodes.") != DU.state_sha(sd), "the name order does not count, the prefix does"
    moved = dict(sd, **{"pyr.b": torch.zeros(2, dtype=torch.int64)})
    assert DU.state_sha(moved, "nodes.") == DU.state_sha(sd, "nodes.") and DU.state_sha(moved) != DU.state_sha(sd) and DU.state_sha({"nodes.w": torch.arange(4.0).view(2, 2)}) != DU.state_sha({"nodes.w": torch.arange(4.0)})
    assert DU.b_shas(moved)["sha_frozen"] != DU.b_shas(sd)["sha_frozen"] and DU.b_shas(moved)["sha_nodes"] == DU.b_shas(sd)["sha_nodes"]
    # tokens_exact: every token field (the head's inputs, the cells and the writer's e_p / flags_p / s_p) bit-equal to the cache's; float16 tok against its
    # float32 copy is equal, one flipped value in any field is not
    assert PR.TOKEN_KEYS == ("cell", "tok", "pos", "dirv", "e", "e_raw", "s", "uout", "uin", "flags", "valid", "e_p", "flags_p", "s_p")
    rng = np.random.default_rng(0)
    shapes = dict(cell=(), tok=(6,), pos=(2,), dirv=(2,), e=(), e_raw=(), s=(), uout=(), uin=(), flags=(8,), valid=(), e_p=(), flags_p=(8,), s_p=())
    cache = {k: (np.arange(5, dtype=np.int16) if k == "cell" else np.ones(5, bool) if k == "valid" else rng.random((5,) + s).astype(np.float16 if k == "tok" else np.float32)) for k, s in shapes.items()}
    fake = types.SimpleNamespace(c=types.SimpleNamespace(f={k: v[None] for k, v in cache.items()}))
    live_tk = {k: torch.from_numpy(v.astype(np.float32) if k == "tok" else v.astype(np.int64) if k == "cell" else v)[None] for k, v in cache.items()}
    assert PR.same_tokens_as_cache(live_tk, fake, np.array([0])) == [True]
    for k in PR.TOKEN_KEYS:
        t = {q: v.clone() for q, v in live_tk.items()}
        t[k].view(-1)[1] = ~t[k].view(-1)[1] if k == "valid" else t[k].view(-1)[1] + 1
        assert PR.same_tokens_as_cache(t, fake, np.array([0])) == [False], k
    for bad, why in ((["score", "--run", "h", "--seed", "0", "--ref-run", "h", "--ref-cache"], "give --live and --ref-run"),
                     (["score", "--run", "h", "--seed", "0", "--live", "--ref-cache"], "give --live and --ref-run")):
        refused_with(E.score, why, E.parse_args(bad))                                                        # refused before anything is read
    for bad, why in ((["--bs", "4"], "give --live"), (["--live", "--bs", "0"], "a batch of at least 1")):
        refused_with(PR.dump, why, E.parse_args(["dump", "--run", "h", "--seed", "0", "--cpu"] + bad))
    base_pt = os.path.join(E.RUNS, "e292_a_s0", "model.pt")
    if not CACHE_OK or not os.path.exists(SMOKE) or not os.path.exists(base_pt):
        print("live: the hand part ok, the cache part SKIPPED (no cache, smoke model or runs/e292_a_s0)")
        return
    from lane_center.net.prep import lane_tok_data as TD
    from lane_center.evaluation import qgraph_eval as QE
    ds = DU.open_cache("val", 0)
    td = TD.TokData("val", E.LATTICE, feats=False)
    base = torch.load(base_pt, map_location="cpu")["state"]
    base_sha = DU.file_id(base_pt)["sha256"]

    class Frames(torch.utils.data.Dataset):                                                                  # the stand-in of LiveData: x names the cache frame
        tokens, rows = ds.tokens, ds.rows

        def __len__(self):
            return len(ds)

        def __getitem__(self, i):
            return dict(x=torch.full((1, 1, 1), float(i)), token=ds.tokens[i], row=ds.rows[i], table=td.table(i))

    # the stand-in of LaneNet: the CACHE tokens of the frames named by x (shift > 0: pos + shift m and the token order reversed); chunks = the B' batches
    class CacheB:
        def __init__(self, shift):
            self.shift, self.chunks = shift, []

        def to(self, dev):
            return self

        def delivered(self, tk, out):                    # the stand-in delivers its tokens as they are (no output step)
            return tk

        def tokens(self, x):
            self.chunks.append(int(x.shape[0]))
            tk = {k: torch.from_numpy(np.stack([np.array(ds.c.f[k][int(i)]) for i in x.flatten(1)[:, 0]])) for k in PR.TOKEN_KEYS}
            tk["tok"] = tk["tok"].float()
            if self.shift:
                tk = {k: v.flip(1) for k, v in tk.items()}
                tk["pos"] = tk["pos"] + self.shift
            return None, tk

    # the stub's tokens, the B' identity of the `live_source` in place now (a mutant inside `mutated`)
    def live(shift, frames=Frames):
        stub, real = CacheB(shift), PR.live_source

        # the real network's head and B' identity, the stub's tokens
        def source(path, ck, kw, K):
            net, src = real(path, ck, kw, K)
            stub.head = net.head
            return stub, src
        return stub, ((PR, "live_source", source), (PR, "live_data", lambda split, seed, ident: frames()))

    # a run of jlive_train's format: args train_nodes, live_inputs, b_sha256 (+ E393's b_state_from, b_state_sha256, train_pyr); b_state
    def joint(runs, name, b_state, train_nodes=1, b_sha256=base_sha, **extra):
        _floor_run(runs, name, 0, train_nodes=train_nodes, live_inputs=True, b_sha256=b_sha256, **extra)
        p = os.path.join(runs, name, "model.pt")
        ck = torch.load(p, map_location="cpu", weights_only=False)
        if b_state is not None:
            ck["b_state"] = b_state
        torch.save(ck, p)
        return p, ck

    def dump_live(runs, name, shift=0.0, extra=(), frames=Frames):
        stub, pt = live(shift, frames)
        with patched(*pt):
            PR.dump(E.parse_args(["dump", "--live", "--run", name, "--cpu"] + base_args + list(extra)), runs)
        return pickle.load(open(os.path.join(runs, name, f"token_val_live_n{base_args[-1]}.pkl"), "rb")), stub.chunks

    eq = lambda x, y: x.keys() == y.keys() and all(eq(x[k], y[k]) for k in x) if isinstance(x, dict) else np.array_equal(x, y)  # noqa: E731
    with tempfile.TemporaryDirectory() as tmp:
        runs, scratch = os.path.join(tmp, "runs"), os.path.join(tmp, "scratch")
        out = os.path.join(scratch, "out")
        os.makedirs(out)
        for name in ("h", "h2", "k"):
            _floor_run(runs, name)
        trained = {k: v.clone() for k, v in base.items()}
        key = next(k for k in sorted(trained) if k.startswith("nodes.") and trained[k].is_floating_point())
        trained[key] += 0.01                                                                                 # a node head that moved
        jp, jck = joint(runs, "j", trained)
        kw = dict(seed=0, ident="e292_a")
        src, bs_ = PR.live_source(jp, jck, kw, ds.K)
        assert bs_["kind"] == "b_state" and bs_["sha_nodes"] == DU.state_sha(trained, "nodes.") != DU.state_sha(base, "nodes.") and torch.equal(src.b.state_dict()[key], trained[key]) and not src.b.nodes.training
        hck = torch.load(os.path.join(runs, "h", "model.pt"), map_location="cpu", weights_only=False)
        assert PR.live_source(os.path.join(runs, "h", "model.pt"), hck, kw, ds.K)[1]["sha_state"] == DU.state_sha(base), "a cache-trained run reads runs/e292_a_s0"
        refused_with(PR.live_source, "no fall-back", jp, {k: v for k, v in jck.items() if k != "b_state"}, kw, ds.K)      # train_nodes without b_state
        base_args = ["--seed", "0", "--max", "3"]
        PR.dump(E.parse_args(["dump", "--run", "h", "--cpu"] + base_args), runs)
        dl, chunks = dump_live(runs, "h")
        dc = pickle.load(open(os.path.join(runs, "h", "token_val_n3.pkl"), "rb"))
        m = dl["meta"]
        assert chunks == [3] and m["live"] and (m["bs_b"], m["bs_head"], m["device"], m["tokens_exact"], m["tokens_exact_frames"]) == (4, 8, "cpu", True, 3) and m["env"]["torch"] == torch.__version__ and m["env"]["gpu"] is None
        assert m["b_source"]["kind"] == "base" and {k: m["b_source"][k] for k in DU.B_SHAS} == DU.b_shas(base) and "live" not in dc["meta"], m["b_source"]
        # the live path on the cache's tokens = the cache path: records, tokens, labels
        for i, (f, g) in enumerate(zip(dc["frames"], dl["frames"])):
            item = ds[i]
            assert all(eq(f[k], g[k]) for k in f), i
            assert all(np.array_equal(g["tokens_np"][k], item["tokens_np"][k]) for k in item["tokens_np"]) and sorted(set(g) - set(f)) == ["tokens_np"], i
        # 10 frames: two head batches (8 + 2) with B' in chunks of 4 4 2: every record and the tokens still the cache's, frame by frame
        PR.dump(E.parse_args(["dump", "--run", "k", "--cpu", "--seed", "0", "--max", "10"]), runs)
        base_args = ["--seed", "0", "--max", "10"]
        dk, chunks = dump_live(runs, "k")
        dkc = pickle.load(open(os.path.join(runs, "k", "token_val_n10.pkl"), "rb"))
        assert chunks == [4, 4, 2] and (dk["meta"]["tokens_exact"], dk["meta"]["tokens_exact_frames"]) == (True, 10) and all(eq(f[k], g[k]) for f, g in zip(dkc["frames"], dk["frames"]) for k in f)
        assert all(np.array_equal(g["tokens_np"]["pos"], ds[i]["tokens_np"]["pos"]) for i, g in enumerate(dk["frames"]))

        class Shuffled(Frames):                                                                          # live frames in another order than the cache's
            tokens = list(reversed(ds.tokens))
        base_args = ["--seed", "0", "--max", "3"]
        refused_with(dump_live, "not the frames of the cache", runs, "h2", 0.0, (), Shuffled)
        with mutated(PR.live_dump, "assert list(data.tokens) == list(ds.tokens)", "assert True or list(data.tokens) == list(ds.tokens)"):
            # without the guard the shuffled frames are accepted: the refusal above is the test of it
            dump_live(runs, "h2", 0.0, (), Shuffled)
        os.remove(os.path.join(runs, "h2", "token_val_live_n3.pkl"))
        sc = ["score", "--run", "h"] + base_args
        c0, c1 = E.score(E.parse_args(sc), runs, out), E.score(E.parse_args(sc + ["--live"]), runs, out)
        assert c0["metrics"] == c1["metrics"] and all(c1["info"][k] == m[k] for k in PR.LIVE_META) and "live" not in c0["info"] and os.path.exists(os.path.join(out, "h_token_card_rec_live_n3.json"))
        d115 = ["--link-thr", "0.3", "--link-thr-long", "0.2", "--keep-thr", "0.6", "--no-none-gate"]
        par = E.score(E.parse_args(sc + ["--live", "--ref-run", "h", "--ref-cache"] + d115), runs, out)
        rf, pr = par["info"]["ref_run"], par["info"]["paired_vs_ref_run"]
        assert os.path.exists(os.path.join(out, "h_token_card_rec_lt0.3_ltl0.2_kt0.6_nng_live_n3_vs_h_cache.json")) and rf["dump"]["path"].endswith("token_val_n3.pkl") and "live" not in rf, rf
        assert par["info"]["tokens_exact"] and all((pr[k]["diff"], pr[k]["lo"], pr[k]["hi"]) == (0.0, 0.0, 0.0) for k in ("topo_F1", "junction_F1")), (par["info"]["tokens_exact"], pr["topo_F1"])
        grid1 = dict(E.SWEEP_GRIDS, perclass=[(0.3, 0.2, 0.6, False)])
        with patched((E, "SWEEP_GRIDS", grid1)):
            sw = json.load(open(E.sweep(E.parse_args(["sweep", "--run", "h", "--split", "val", "--grid", "perclass", "--live"] + base_args), runs, out)))
        assert os.path.basename(sw["dump"]["path"]) == "token_val_live_n3.pkl" and sw["rows"][0]["topo_F1"] == par["metrics"]["topo_F1"] and all(sw[k] == m[k] for k in PR.LIVE_META)
        # a joint run whose B' made other tokens (pos + 1 m, the order reversed; B' at bs 2): its own tokens everywhere
        dj, chunks = dump_live(runs, "j", 1.0, ("--bs", "2"))
        mj = dj["meta"]
        assert chunks == [2, 1] and (mj["bs_b"], mj["bs_head"], mj["tokens_exact"], mj["tokens_exact_frames"]) == (2, 8, False, 0) and mj["b_source"]["kind"] == "b_state" and mj["b_source"]["sha_nodes"] == DU.state_sha(trained, "nodes.")
        frames3 = QE.val_frames()[:3]
        direct = lambda fr, kt=0.5, lt=None: E.score_preds([RO.frame_prediction(f_["tokens_np"], f_ if lt is None else RO.decode_variant(f_, f_["tokens_np"]["valid"], lt[0], kt, False, lt[1]), "rec", kt) for f_ in fr], frames3, log=lambda *x, **k: None)["graph"]  # noqa: E731
        own = direct(dj["frames"])
        cj = E.score(E.parse_args(["score", "--run", "j", "--live"] + base_args), runs, out)
        assert all(cj["metrics"][k] == own[k] for k in E.KEYS) and cj["metrics"] != c1["metrics"], "the joint run is scored on its own tokens"
        # a read_dump that takes the cache's tokens: caught
        with mutated(DU.read_dump, 'toks = [f["tokens_np"] for f in fr] if live else', 'toks = [ds[int(i)]["tokens_np"] for i in idx] if live else'):
            os.makedirs(os.path.join(tmp, "out_m"))
            try:
                cm = E.score(E.parse_args(["score", "--run", "j", "--live"] + base_args), runs, os.path.join(tmp, "out_m"))
                assert any(cm["metrics"][k] != own[k] for k in E.KEYS), "mutant survived: the cache's tokens give the same numbers"
            except (AssertionError, LaneError) as e:
                assert "mutant survived" not in str(e), e
        with patched((E, "SWEEP_GRIDS", grid1)):
            swj = json.load(open(E.sweep(E.parse_args(["sweep", "--run", "j", "--split", "val", "--grid", "perclass", "--live"] + base_args), runs, out)))
        assert swj["rows"][0]["topo_F1"] == direct(dj["frames"], 0.6, (0.3, 0.2))["topo_F1"] != sw["rows"][0]["topo_F1"], "the sweep reads the joint run's own tokens"
        # pairing: j (B' at bs 2) against h (bs 4) refused; against h2 (bs 2, the cache's tokens) paired by frame, with h2's live meta in the ref block
        refused_with(E.score, "another B' batch or device", E.parse_args(["score", "--run", "j", "--live", "--ref-run", "h"] + base_args), runs, out)
        dump_live(runs, "h2", 0.0, ("--bs", "2"))
        ch2 = E.score(E.parse_args(["score", "--run", "h2", "--live"] + base_args), runs, out)
        cj2 = E.score(E.parse_args(["score", "--run", "j", "--live", "--ref-run", "h2"] + base_args), runs, out)
        rf, pr = cj2["info"]["ref_run"], cj2["info"]["paired_vs_ref_run"]
        assert rf["dump"]["path"].endswith("token_val_live_n3.pkl") and rf["bs_b"] == 2 and rf["b_source"]["kind"] == "base" and abs(pr["topo_F1"]["diff"] - (cj["metrics"]["topo_F1"] - ch2["metrics"]["topo_F1"])) < 1e-12, rf
        # a z run (train_nodes 0) that carries a b_state equal to the base (jlive_train always writes one): accepted live, refused on the cache path
        joint(runs, "z0", {k: v.clone() for k, v in base.items()}, train_nodes=0)
        dump_live(runs, "z0")
        assert E.score(E.parse_args(["score", "--run", "z0", "--live"] + base_args), runs, out)["info"]["b_source"]["kind"] == "b_state"
        # the cache path refuses a joint run: dump, score (a cache dump under its name), graphs
        for name in ("j", "z0"):
            refused_with(PR.dump, "read only with --live", E.parse_args(["dump", "--run", name, "--cpu"] + base_args), runs)
        d = pickle.load(open(os.path.join(runs, "h", "token_val_n3.pkl"), "rb"))
        d["meta"]["run"] = "j"
        pickle.dump(d, open(os.path.join(runs, "j", "token_val_n3.pkl"), "wb"))
        refused_with(E.score, "read only with --live", E.parse_args(["score", "--run", "j"] + base_args), runs, out)
        refused_with(E.graphs, "read only with --live",
                     E.parse_args(["graphs", "--run", "j", "--seed", "0", "--max", "3", "--name", "J", "--out", os.path.join(tmp, "g.pkl")]), runs)
        # check_b: what ran must be what the run demands
        # into an empty folder: no stored card of the run answers first
        def refused(name, why):
            refused_with(E.score, why, E.parse_args(["score", "--run", name, "--live"] + base_args), runs, os.path.join(tmp, "out_r"))
        # the joint run read with runs/e292_a_s0: a fall-back of the loader
        joint(runs, "j2", trained)
        real_load = LN.LaneNet.from_checkpoint

        def base_only(path, device="cpu", K=512, b_run=None):                                            # a loader that leaves the run's own B' out
            net, ck = real_load(path, device, K, b_run)
            net.b.load_state_dict(torch.load(os.path.join(b_run, "model.pt"), map_location="cpu")["state"])
            return net, ck
        with patched((LN.LaneNet, "from_checkpoint", base_only)):
            dump_live(runs, "j2", 1.0)
        refused("j2", "did not run the run's own B'")
        joint(runs, "j3", {k: v.clone() for k, v in base.items()})                                       # a joint run whose node head did not move
        dump_live(runs, "j3", 1.0)
        refused("j3", "ran the node head of runs/e292_a_s0")
        pyr = next(k for k in sorted(trained) if not k.startswith("nodes.") and trained[k].is_floating_point())
        joint(runs, "j4", dict(trained, **{pyr: trained[pyr] + 0.01}))                                   # a joint run whose B' moved outside its node head
        dump_live(runs, "j4", 1.0)
        refused("j4", "outside its node head")
        joint(runs, "j5", trained, b_sha256="0" * 64)                                                    # a joint run that started from another B' file
        dump_live(runs, "j5", 1.0)
        refused("j5", "not the B' the run started from")
        # E393: a run started with --b-state-from is proven against the START run's b_state (here a start whose pyramid differs from the B' file); train_pyr:
        # the pyramid moved, the rest outside the node head as at the start
        pk = next(k for k in sorted(trained) if k.startswith("pyr.") and trained[k].is_floating_point())
        ok_ = next(k for k in sorted(trained) if not k.startswith(("nodes.", "pyr.")) and trained[k].is_floating_point())
        # the start differs from the B' file in the pyramid AND outside node head and pyramid
        start = dict(trained, **{pk: trained[pk] + 0.02, ok_: trained[ok_] + 0.02})
        joint(runs, "s0", start)
        s_sha = DU.file_id(os.path.join(runs, "s0", "model.pt"))["sha256"]
        st_args = dict(b_state_from="s0", b_state_sha256=s_sha)
        nodes_on = dict(start, **{key: start[key] + 0.01})                                               # the node head moved from the start
        for name, sd, extra in (("c1", nodes_on, {}), ("p1", dict(nodes_on, **{pk: nodes_on[pk] + 0.01}), dict(train_pyr=1))):
            joint(runs, name, sd, **st_args, **extra)
            dump_live(runs, name, 1.0)
            assert E.score(E.parse_args(["score", "--run", name, "--live"] + base_args), runs, out)["info"]["b_source"]["kind"] == "b_state", name
        for name, sd, extra, why in (("c2", dict(nodes_on, **{pk: nodes_on[pk] + 0.01}), {}, "outside its node head are not those of the start run s0"),
                                     ("c3", start, {}, "ran the node head of the start run s0"),
                                     ("c4", nodes_on, dict(b_state_sha256="0" * 64), "not the start run's file"),
                                     ("p2", nodes_on, dict(train_pyr=1), "ran the pyramid of the start run s0"),
                                     ("p3", dict(nodes_on, **{pk: nodes_on[pk] + 0.01, ok_: nodes_on[ok_] + 0.01}), dict(train_pyr=1),
                                      "outside its node head and pyramid are not those of the start run s0")):
            joint(runs, name, sd, **dict(st_args, **extra))
            dump_live(runs, name, 1.0)
            refused(name, why)
        joint(runs, "z", None, train_nodes=0)                                                            # a frozen-B' run read with a trained node head
        d = pickle.load(open(os.path.join(runs, "j", "token_val_live_n3.pkl"), "rb"))
        d["meta"]["run"] = "z"
        pickle.dump(d, open(os.path.join(runs, "z", "token_val_live_n3.pkl"), "wb"))
        refused("z", "did not run the node head of runs/e292_a_s0")
        shutil.copy(os.path.join(runs, "h", "token_val_n3.pkl"), os.path.join(runs, "j", "token_val_live_n3.pkl"))
        # the cache dump under the live name: no fall-back to the cache tokens
        refused("j", "not the dump of this read-out")
    print(f"live: same_tokens pairs a live read-out by frame only (two live ones of one B' batch and device), state_sha and b_shas, tokens_exact field by field over {len(PR.TOKEN_KEYS)} fields, the refusals of --ref-cache, --bs "
          f"(without --live, 0); live_source (the joint run's b_state, runs/e292_a_s0 for a cache-trained run, train_nodes without b_state refused); the stub source with the cache's tokens: 3 frames (chunk 3) and 10 frames "
          f"(two head batches, chunks 4 4 2) = the cache dump's records, tokens_exact, tokens_np = the cache's; the frame-order guard (its mutant accepts shuffled frames); score / sweep --live = the cache read-outs "
          f"with the live meta (topo F1 {c1['metrics']['topo_F1']:.4f}), the parity read with diff 0; the joint run (pos + 1 m, reversed, chunks 2 1): tokens_exact 0, scored on its own tokens (topo F1 {cj['metrics']['topo_F1']:.4f}; "
          f"the cache-token mutant caught), the sweep = a rebuild from its records, refused against a run of another B' batch, paired with one of the same; a z run with "
          "a base b_state accepted; refused: a joint run on the cache path (dump, score, graphs), a fall-back to runs/e292_a_s0 (live_source mutant), a node "
          "head that did not move, a moved pyramid, another b_sha256, a frozen "
          "run with a trained head, the cache dump under the live name; E393 (--b-state-from): the start run's b_state is the proof base (c and p accepted "
          "although the start's pyramid is not the B' file's), refused: a c run whose "
          "pyramid moved, a node head of the start, another start file, a p run whose pyramid did not move, a p run with a tensor outside node head and "
          "pyramid moved: ok")


def test_live_gt_free():
    """the predict step reads no ground truth: the real network of the champion's file (runs/e430_nms_s0: a joint run with the output snap) dumps 3 VAL
    frames live on the CPU without any ground truth: the GT store of GtGenerator is an empty folder (RESEARCH_DATA, read at every call: no lane graph, no
    listing of held frames) and the other GT readers of the path raise (the table cache `TokData.table`, the graph GT files of `frames.cache`); the records
    equal bit for bit those of the same dump through frames WITH their GT tables (the path before the switch, which reads a table per frame), the meta too
    (but the path of the copied model file)"""
    import pickle
    import shutil
    from unittest import mock
    import GtGenerator
    from lane_center.net.prep import frames as FR
    from lane_center.net.prep import lane_live_data as LLD
    from lane_center.net.prep import lane_tok_data as TD
    from lane_center.evaluation.tests.test_champion_gpu import same
    src = os.path.join(E.RUNS, "e430_nms_s0", "model.pt")
    if not CACHE_OK or not os.path.exists(src):
        print("live_gt_free: SKIPPED (no cache or runs/e430_nms_s0)")
        return

    def refuse(what):
        def f(*a, **k):
            raise RuntimeError(f"the predict step read ground truth: {what}")
        return f
    table, cache, reads = TD.TokData.table, FR.cache, []
    with_tables = (PR, "live_data", lambda split, seed, ident: LLD.LiveData(split, seed, ident, tables=True))
    counted = (TD.TokData, "table", lambda self, i: reads.append(i) or table(self, i))
    gt_free = ((TD.TokData, "table", refuse("a GT table")), (FR, "cache", lambda name, part: refuse(f"cache {name}")() if name == "gt" else cache(name, part)))
    dumps = []
    with tempfile.TemporaryDirectory() as tmp:
        for root, pt in (("tables", (with_tables, counted)), ("gt_free", gt_free)):
            runs = os.path.join(tmp, root)
            os.makedirs(os.path.join(runs, "c"))
            shutil.copyfile(src, os.path.join(runs, "c", "model.pt"))
            with patched(*pt), mock.patch.dict(os.environ, {"RESEARCH_DATA": os.path.join(tmp, "no_gt")} if root == "gt_free" else {}):
                assert root != "gt_free" or not GtGenerator.lane_tokens(), "the GT store of the GT-free run is not empty"
                dumps.append(pickle.load(open(PR.dump(E.parse_args(["dump", "--live", "--run", "c", "--cpu", "--seed", "0", "--max", "3"]), runs), "rb")))
    (a, b), strip = dumps, lambda m: dict(m, b_source={k: v for k, v in m["b_source"].items() if k != "file"})
    assert len(reads) == 3, f"the path with tables read {len(reads)} tables (3 frames): the GT-free run proves nothing"
    assert len(a["frames"]) == 3 and all(same(f, g) for f, g in zip(a["frames"], b["frames"])), "the records differ without the GT tables"
    assert same(strip(a["meta"]), strip(b["meta"])) and b["meta"]["b_source"]["kind"] == "b_state", "the meta differs without the GT tables"
    print(f"live_gt_free: 3 VAL frames of runs/e430_nms_s0 live on the CPU with an empty GT store and every other GT reader raising = the dump through the GT tables ({len(reads)} read "
          f"there), records and meta bit for bit ({sum(int(f['keep'].sum()) for f in b['frames'])} kept nodes): ok")


def test_lateral():
    """lateral_eval (D175) by hand: the distance across the line, the 20 - 70 deg bin, the match (within 2 m, heading cosine above 0.8) and the shares"""
    from lane_center.evaluation import lateral_eval as LE
    G1, T1 = LE.truth(dict(pts=[np.array([[0.0, -10.0], [0.0, 10.0]]), np.array([[20.0, 0.0], [40.0, 20.0]])]))
    assert abs(np.linalg.norm(T1, axis=1) - 1).max() < 1e-9 and len(G1) == 201 + 284, len(G1)
    c = np.sqrt(0.5)
    pos = np.array([[0.1, 2.0], [-0.4, 5.0], [30.0 - 0.3 * c, 10.0 + 0.3 * c], [3.0, 0.0], [0.05, -3.0], [25.0, 5.0]])
    dirv = np.array([[0, 1], [0, 1], [c, c], [0, 1], [0, -1], [c, c]], float)
    ok, lat, diag, t = LE.across(pos, dirv, G1, T1)
    assert ok.tolist() == [True, True, True, False, False, True], ok                   # 3 m off: no match; heading against the line: no match
    assert np.allclose(lat[[0, 1, 2, 5]], [0.1, 0.4, 0.3, 0.0], atol=1e-6) and diag.tolist() == [False, False, True, False, False, True], (lat, diag)
    s = LE.stats(lat[ok], diag[ok])
    assert s["all"]["n"] == 4 and abs(s["all"]["median"] - 0.2) < 1e-6 and s["all"]["within_015"] == 0.5 and s["axis"]["over_05"] == 0.0
    assert s["diag"]["n"] == 2 and abs(s["diag"]["median"] - 0.15) < 1e-6 and s["axis"]["n"] == 2 and LE.stats(lat[:0], diag[:0])["diag"] == dict(n=0)
    # D177: the drawn links (a short link at 0.3, a long one at 0.2, both ends kept) and their curves' distance to the line
    K = 4
    lp = torch.full((1, 2, K, K + 1), -30.0)
    lp[0, 0, 0, 1], lp[0, 1, 1, 2], lp[0, 0, 2, 3] = float(np.log(0.31)), float(np.log(0.21)), float(np.log(0.29))   # short 0 -> 1 drawn, long 1 -> 2 drawn, 2 -> 3 below 0.3
    out = dict(logp=lp, cand=torch.ones(1, 2, K, K, dtype=torch.bool), scale=torch.full((1, K, K, 2), 0.25))
    i, j, ab = LE.links(out, np.array([True, True, True, True]))
    assert sorted(zip(i.tolist(), j.tolist())) == [(0, 1), (1, 2)] and np.allclose(sorted(ab[:, 0].tolist()), [0.25, 1 / 3]), (i, j, ab)
    assert len(LE.links(out, np.array([True, False, True, True]))[0]) == 0, "a link to or from a dropped token is drawn"
    G, TG = (torch.as_tensor(x, dtype=torch.float32) for x in LE.truth(dict(pts=[np.array([[0.0, -10.0], [0.0, 10.0]])]), step=0.25))
    pos, up = torch.tensor([[0.0, 0.0], [0.0, 2.0], [0.2, 0.0], [0.2, 2.0]]), torch.tensor([0.0, 1.0]).expand(K, 2)
    d = LE.curve_dist(pos, up, torch.tensor([0, 2]), torch.tensor([1, 3]), torch.full((2, 2), 1 / 3), G, TG)
    assert abs(float(d[0])) < 1e-3 and abs(float(d[1]) - 0.2) < 1e-3, d
    print("lateral: across the line by hand, the angle bins, the match and the shares; the drawn links and their curves' distance: ok")


TESTS = [test_keep_rule, test_decode_fork, test_decode_variant, test_decode_perclass, test_dump_roundtrip, test_writer_no_gt, test_numbers, test_timing,
         test_sweep, test_every, test_score_max,
         test_graphs, test_ref_run, test_choose_cell, test_live, test_live_gt_free, test_lateral]

if __name__ == "__main__":
    want = [n if n.startswith("test_") else "test_" + n for n in sys.argv[1:]]
    assert all(n in {t.__name__ for t in TESTS} for n in want), want
    for t_ in TESTS:
        if not want or t_.__name__ in want:
            t_()
    print("test_jtoken_eval ok")
