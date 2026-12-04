"""The own path of every labelled GT pair of the live label step (E469, the curve loss's `own`, `curves.pair_cost`): the GT lane centre between the two matched GT nodes, as points with
their travel tangents. A labelled pair (i, j) says that token j stands for a successor node b of the node a of token i; its curve belongs on the way a -> b, not on any lane near it.

    fp = frame_paths(g)                          # per frame, in the loader: the GT points of every link of the node table and of the ways beyond every node
    own = pair_paths(fp, table, tk, gt_id, K)    # in the label step: pairs (Q, 2) [i, j], path (Q,), pts / tan (U, L, 2), n (U,)

The links and their points are the GT tool's sparse map (`qtargets.node_table`, the order of the label table's nodes; a chain through nodes without a token is one pair, as
`lane_tok_data.sub_table` contracts it). A path goes on EXT m beyond both of its nodes along every way, since a curve starts and ends at its tokens, not at the nodes: without
that a token behind its node would pay for its place along the line, which the GT leaves free (R14). Test: net/tests/test_lane_net.py"""
import numpy as np

from lane_center.net.prep import lane_tokcache as LC
from lane_center.net.prep import polylines as PL
from lane_center.net.prep import qtargets as QT

DS = 0.5          # m: the spacing of a path's points, as the GT centre points of the curve loss
EXT = 3.0         # m: how far a path goes on beyond its two nodes (a token lies up to `lane_tokcache.R_NEAR` from its node and may move)


def _directed(p):
    """a polyline (n, 2) in travel direction -> (m, 4): its points every DS m and their unit tangents; none for a polyline without length"""
    q = PL.resample(p, DS)
    if len(q) < 2:
        return np.zeros((0, 4))
    t = np.gradient(q, axis=0)
    return np.concatenate([q, t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)], 1)


def _beyond(adj, other, rows, length, node, left, forward):
    """the `_directed` rows of the next `left` m from a node along every way, cut out of the links' own rows (rows, length: per link): forward = downstream (adj: the links out of a node,
    other: their ends), else upstream (the links into a node, their starts)"""
    out = []
    for l in adj[node]:
        r = rows[l]
        if len(r):                                                              # its points up to the first at or beyond `left` m from the node
            m = min(len(r), int(np.ceil(left * (len(r) - 1) / length[l])) + 1)
            out.append(r[:m] if forward else r[len(r) - m:])
        if length[l] < left:
            out += _beyond(adj, other, rows, length, other[l], left - max(length[l], 0.1), forward)
    return out


def _adjacency(n, src, dst):
    """(per node the links out of it, per node the links into it)"""
    outs, ins = [[] for _ in range(n)], [[] for _ in range(n)]
    for l, (a, b) in enumerate(zip(src, dst)):
        outs[a].append(l)
        ins[b].append(l)
    return outs, ins


def paths_of_table(nt):
    """a node table with the GT points of its links (`qtargets.node_table`: pos, src, dst, path = point ids into pts) -> dict: pos (M, 2), src, dst (L,), rows (N, 4) points and tangents,
    and the row ranges of every link (L, 2), of the EXT m before every node (M, 2: up) and after it (M, 2: down)"""
    src, dst = np.asarray(nt["src"], int), np.asarray(nt["dst"], int)
    seg = [np.asarray(nt["pts"], float)[p] for p in nt["path"]]
    M, L = len(nt["pos"]), len(seg)
    outs, ins = _adjacency(M, src, dst)
    rows = [_directed(p) for p in seg]
    length = [float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) for p in seg]
    parts = list(rows)
    for adj, other, forward in ((ins, src, False), (outs, dst, True)):
        parts += [np.concatenate([np.zeros((0, 4))] + _beyond(adj, other, rows, length, m, EXT, forward)) for m in range(M)]
    size = np.array([len(p) for p in parts], np.int64)
    ranges = np.stack([np.cumsum(size) - size, np.cumsum(size)], 1)
    return dict(pos=np.asarray(nt["pos"], float), src=src, dst=dst, rows=np.concatenate([np.zeros((0, 4))] + parts).astype(np.float32), link=ranges[:L], up=ranges[L:L + M],
                down=ranges[L + M:])


def frame_paths(g):
    """`paths_of_table` of a lane GT graph on the 2 m lattice of the token data's table (`lane_tok_data.frame_table`: the same nodes in the same order)"""
    with QT.lattice(2.0):
        return paths_of_table(QT.node_table(g))


def _chains(outs, dst, covered, a):
    """the covered nodes reached from node a through uncovered nodes only -> {b: the links of a shortest such chain} (the links of `lane_tok_data.sub_table` from a)"""
    found, seen, queue = {}, {a}, [[l] for l in outs[a]]
    for chain in queue:                                                          # grows while it is read: breadth first
        b = int(dst[chain[-1]])
        if covered[b]:
            if b != a:
                found.setdefault(b, chain)
        elif b not in seen:
            seen.add(b)
            queue += [chain + [l] for l in outs[b]]
    return found


def pair_paths(fp, table, tk, gt_id, K):
    """fp = `paths_of_table` of the frame, table its label table (pos, dirv), tk the frame's tokens as host arrays (pos, dirv, valid), gt_id (K,) the label step's one-to-one assignment ->
    dict(pairs (Q, 2) [i, j] int64: the target pairs of `lane_tokcache.label_frame`, path (Q,) int64: the path of each (-1: a way without length, its pair is measured as every other
    link), pts, tan (U, L, 2) float32 padded with 0, n (U,) int64, mid (U, 2) float32: the point half way from a to b, where the pair's map label is read (NaN: the way a -> b has no
    point)). Of several successor nodes b that a token j stands for, its pair takes the one nearest to it"""
    assert fp["pos"].shape == np.shape(table["pos"]) and np.allclose(fp["pos"], table["pos"]), "the paths are not of this label table's nodes (another GT or lattice)"
    near, d = LC.near_matrix(tk["pos"], tk["dirv"], tk["valid"], table["pos"], table["dirv"])
    covered = near[:K].any(0)
    outs = _adjacency(len(fp["pos"]), fp["src"], fp["dst"])[0]
    best, chain_of = {}, {}                                                      # (i, j) -> (distance of j from b, (a, b)); (a, b) -> its links
    for i in np.flatnonzero(np.asarray(gt_id)[:K] >= 0):
        a = int(gt_id[i])
        for b, chain in _chains(outs, fp["dst"], covered, a).items():
            chain_of[(a, b)] = chain
            for j in np.flatnonzero(near[:K, b]):
                key = (int(i), int(j))
                if i != j and (key not in best or d[j, b] < best[key][0]):
                    best[key] = (d[j, b], (a, b))
    cut = lambda r: fp["rows"][r[0]:r[1]]  # noqa: E731
    index, rows, mids = {}, [], []
    for _, (a, b) in best.values():
        if (a, b) not in index:
            way = np.concatenate([cut(fp["link"][l]) for l in chain_of[(a, b)]])      # the way a -> b alone, without the EXT m beyond its nodes
            r = np.concatenate([way, cut(fp["up"][a]), cut(fp["down"][b])])
            index[(a, b)] = len(rows) if len(r) else -1
            if len(r):
                rows.append(r)
                mids.append(way[len(way) // 2, :2] if len(way) else (np.nan, np.nan))
    n = np.array([len(r) for r in rows], np.int64)
    padded = np.zeros((len(rows), int(n.max()) if len(rows) else 0, 4), np.float32)
    for u, r in enumerate(rows):
        padded[u, : len(r)] = r
    keys = sorted(best)
    return dict(pairs=np.array(keys, np.int64).reshape(-1, 2), path=np.array([index[best[k][1]] for k in keys], np.int64), pts=padded[..., :2], tan=padded[..., 2:], n=n,
                mid=np.array(mids, np.float32).reshape(-1, 2))
