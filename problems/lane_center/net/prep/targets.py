"""Training targets of the grid head from the ground-truth lane points: what the head must output in every 1 m cell (shared by the losses and the oracle test).

Frame: the feature raster of the project, rows = x (right), columns = y (forward), 0.5 m cells on the input (200 x 200), 1 m cells on the head (100 x 100),
origin -50 m; GT lane points as `p16_data.gt_tensors`: g05 (B, G, 2) metres every 0.5 m, padded with 1e4, t05 (B, G, 2) the travel tangent.

cell_targets -> d (B, n, n) distance of the cell centre to the nearest lane point (m), off (B, 2, n, n) nearest point minus cell centre in cells,
                head (B, 2, n, n) tangent of that nearest point (unit), idx (B, n, n) index of that point.
heat(d, sigma) -> soft centre-lane target exp(-d^2 / 2 sigma^2).
Run the self-test: python -P -m lane_center.net.prep.targets
"""
import torch


def centres(n=100, res=1.0, origin=-50.0, device="cpu"):
    c = (torch.arange(n, device=device, dtype=torch.float32) + 0.5) * res + origin
    return torch.stack([c.view(n, 1).expand(n, n), c.view(1, n).expand(n, n)], -1).reshape(n * n, 2)


def cell_targets(g05, t05, n=100, res=1.0, origin=-50.0):
    B = g05.shape[0]
    c = centres(n, res, origin, g05.device)
    d, off, head, idx = [], [], [], []
    for b in range(B):                                                   # one frame at a time: (n * n, G) floats, not (B, n * n, G)
        # exact (the matrix product is off by 1e-3 m); padded points (1e4) are never the nearest. On the GPU the difference written out gives the
        # numbers of cdist(compute_mode="donot_use_mm_for_euclid_dist") bit for bit (the self-test) at 1/40 of its time (0.6 s -> 15 ms a batch of
        # 8: it was 85 % of a step of stage 0's phase 1); on the CPU it differs in the last bit, so the CPU keeps cdist
        if g05.is_cuda:
            dist = ((c[:, None, :] - g05[b][None, :, :]) ** 2).sum(-1).sqrt()
        else:
            dist = torch.cdist(c, g05[b], compute_mode="donot_use_mm_for_euclid_dist")
        dm, im = dist.min(1)
        d.append(dm.view(n, n))
        off.append(((g05[b][im] - c) / res).T.reshape(2, n, n))
        head.append(t05[b][im].T.reshape(2, n, n))
        idx.append(im.view(n, n))
    return torch.stack(d), torch.stack(off), torch.stack(head), torch.stack(idx)


def heat(d, sigma=1.0):
    return torch.exp(-(d * d) / (2 * sigma * sigma))


def _selftest():
    g = torch.stack([torch.zeros(120), torch.linspace(-29.8, 29.7, 120)], 1)[None]       # a lane along y at x = 0, heading +y, points at y = -29.8 + 0.5 k
    g = torch.cat([g, torch.full((1, 10, 2), 1e4)], 1)
    t = torch.cat([torch.tensor([0.0, 1.0]).expand(120, 2), torch.zeros(10, 2)], 0)[None]
    d, off, head, idx = cell_targets(g, t)
    # cell (49, 70) has its centre at x = -0.5, y = 20.5: the nearest lane point is (0, 20.7) -> offset (+0.5, +0.2) cells, distance 0.54
    assert abs(float(d[0, 49, 70]) - (0.5 ** 2 + 0.2 ** 2) ** 0.5) < 1e-4 and abs(float(off[0, 0, 49, 70]) - 0.5) < 1e-4, (d[0, 49, 70], off[0, :, 49, 70])
    assert torch.allclose(head[0, :, 49, 70], torch.tensor([0.0, 1.0]))
    # the y offset too (a sign error of one axis stays under 1 m and is invisible to the metrics): cell centre y = 20.5, nearest lane point y = 20.7
    assert abs(float(off[0, 1, 49, 70]) - 0.2) < 1e-4, off[0, :, 49, 70]
    assert float(d[0, 10, 10]) > 20 and float(heat(d)[0, 10, 10]) < 1e-6                 # far from the lane
    assert float(heat(d)[0, 49, 70]) > 0.8
    # the GPU's written-out distance is cdist's exact mode bit for bit (where there is a GPU)
    gen = torch.Generator().manual_seed(0)
    for dev in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        g = (torch.rand(2, 300, 2, generator=gen) * 96 - 48).to(dev)
        g[:, 250:] = 1e4
        c = centres(device=dev)
        d, _, _, idx = cell_targets(g, torch.zeros_like(g))
        for b in range(2):
            dm, im = torch.cdist(c, g[b], compute_mode="donot_use_mm_for_euclid_dist").min(1)
            assert torch.equal(d[b].flatten(), dm) and torch.equal(idx[b].flatten(), im), dev
    print("targets selftest ok")


if __name__ == "__main__":
    _selftest()
