"""The pixel-output review of the pyramid (plan: PLAN_pyramid.md, U3): how well and how precisely do the maps of a pyramid reproduce the lane ground truth, inside and outside
the lane GT's intersections? A diagnostic beside a run (never TEST, not part of the evaluator hash).

    from lane_center.evaluation import pyramid_review as PR
    r = PR.review(lambda x: pyramid(x), n=300)              # the pyramid: x (B, 39, 200, 200) -> dict with centre1, lines05, road2
    python -P -m lane_center.evaluation.pyramid_review --run <runs>/<run> [--state state.pt] [--n 300] [--json out.json]     # B' of a run's model.pt (+ the options in its args)

Reads the 1 m lane-centre map against the GT points (every 0.5 m along the lane lines with their travel tangent): a cell is a lane cell when it is within 0.75 m of a GT point
(a prediction within 1.5 m counts for precision) and the map says p > 0.5. Numbers, each for the cells inside / outside an intersection polygon (`GtGenerator.load_lane(token)
["areas"]["intersection"]`, a cell counts as inside when its centre is inside any polygon):
  recall, precision, f1                 micro counts over the frames
  head_med, head_gt30                   the angle between the map's heading and the tangent of the nearest GT point at the matched cells (degrees): the median and the
                                        share above 30 degrees
  pos_med, across_med                   the position error of the matched cells (the vertex = cell centre + 0.5 tanh(offset) against the nearest GT point, metres): the
                                        median and its part across the line
and overall: road_iou, inter_iou (the 2 m maps), lines_f1 (lane divider, road divider, road boundary masks at 0.5 m), events_f1 (split, merge, stop, exit, start, end heat
maps at 1 m). Test: python -P -m lane_center.evaluation.tests.test_pyramid_review"""
import argparse
import json

import numpy as np
import torch

from lane_center.net.prep import targets as TG

ZONES = ("outside", "inside")


def new_acc():
    return dict(tp_r=np.zeros(2), n_t=np.zeros(2), tp_p=np.zeros(2), n_p=np.zeros(2), road=np.zeros(2), inter=np.zeros(2), ln=np.zeros((3, 3)), ev=np.zeros((6, 3)),
                ang=[[], []], pos=[[], []], acr=[[], []])


@torch.no_grad()
def accumulate(acc, P, b, ins):
    """one batch: P the pyramid's outputs (centre1, lines05, road2), b the batch (g05, t05 GT points and tangents (B, G, 2), lines_mask, events1, road2), ins (B, 100, 100)
    bool: the cells inside an intersection"""
    d, off_t, head_t, _ = TG.cell_targets(b["g05"], b["t05"], n=100)
    c1 = P["centre1"].float()
    p = c1[:, 0].sigmoid() > 0.5
    tgt = d <= 0.75
    pv = c1[:, 1:3] / c1[:, 1:3].norm(dim=1, keepdim=True).clamp_min(1e-6)
    ang = torch.rad2deg(torch.acos((pv * head_t).sum(1).clamp(-1, 1)))
    err = 0.5 * torch.tanh(c1[:, 3:5]) - off_t
    perp = torch.stack([-head_t[:, 1], head_t[:, 0]], 1)
    e_all, e_across = err.norm(dim=1), (err * perp).sum(1).abs()
    for z, msk in ((0, ~ins), (1, ins)):
        m = p & tgt & msk
        acc["tp_r"][z] += m.sum().item()
        acc["n_t"][z] += (tgt & msk).sum().item()
        acc["tp_p"][z] += (p & (d <= 1.5) & msk).sum().item()
        acc["n_p"][z] += (p & msk).sum().item()
        acc["ang"][z].append(ang[m].cpu().numpy())
        acc["pos"][z].append(e_all[m].cpu().numpy())
        acc["acr"][z].append(e_across[m].cpu().numpy())
    for c, key in ((0, "road"), (1, "inter")):
        pr, gt = P["road2"][:, c].float().sigmoid() > 0.5, b["road2"][:, c] > 0.5
        acc[key] += np.array([(pr & gt).sum().item(), (pr | gt).sum().item()])
    for k in range(3):
        pr, gt = P["lines05"][:, k].float().sigmoid() > 0.5, b["lines_mask"][:, k] > 0.5
        acc["ln"][k] += np.array([(pr & gt).sum().item(), (pr & ~gt).sum().item(), (~pr & gt).sum().item()])
    for k in range(6):
        pr, gt = c1[:, 6 + k].sigmoid() > 0.5, b["events1"][:, k] > 0.5
        acc["ev"][k] += np.array([(pr & gt).sum().item(), (pr & ~gt).sum().item(), (~pr & gt).sum().item()])


def summarize(acc):
    f1 = lambda t: 2 * t[0] / max(2 * t[0] + t[1] + t[2], 1)  # noqa: E731
    r = {}
    for z, name in enumerate(ZONES):
        rec, pre = acc["tp_r"][z] / max(acc["n_t"][z], 1), acc["tp_p"][z] / max(acc["n_p"][z], 1)
        an, po, ac = (np.concatenate(acc[k][z]) if acc[k][z] else np.zeros(0) for k in ("ang", "pos", "acr"))
        med = lambda a: round(float(np.median(a)), 3) if len(a) else None  # noqa: E731
        r[name] = dict(recall=round(float(rec), 4), precision=round(float(pre), 4), f1=round(float(2 * rec * pre / max(rec + pre, 1e-9)), 4), head_med=med(an),
                       head_gt30=round(float((an > 30).mean()), 4) if len(an) else None, pos_med=med(po), across_med=med(ac), n_matched=int(len(an)))
    r["road_iou"], r["inter_iou"] = round(float(acc["road"][0] / max(acc["road"][1], 1)), 4), round(float(acc["inter"][0] / max(acc["inter"][1], 1)), 4)
    r["lines_f1"] = [round(float(f1(acc["ln"][k])), 4) for k in range(3)]
    r["events_f1"] = [round(float(f1(acc["ev"][k])), 4) for k in range(6)]
    return r


def inside_mask(tokens, device="cpu"):
    """(B, 100, 100) bool: the 1 m cells whose centre is inside an intersection polygon of the frame's lane GT"""
    from matplotlib.path import Path

    import GtGenerator

    cc = TG.centres(100).numpy()
    out = np.zeros((len(tokens), 100 * 100), bool)
    for j, tok in enumerate(tokens):
        for ar in GtGenerator.load_lane(tok)["areas"]["intersection"]:
            out[j] |= Path(np.asarray(ar["exterior"], float)[:, :2]).contains_points(cc)
    return torch.from_numpy(out.reshape(len(tokens), 100, 100)).to(device)


@torch.no_grad()
def review(pyramid, n=300, bs=25, device="cuda"):
    """the review of `pyramid` (a callable on x (B, 39, 200, 200)) on n evenly spaced VAL frames (`lane_gt_data.QData("val_clean")`, pixel targets) -> dict (module docstring)"""
    from lane_center.net.prep import lane_gt_data as LD

    ds = LD.QData("val_clean", map_mode="exact", pixels=True)
    ks = np.linspace(0, len(ds) - 1, min(n, len(ds))).astype(int)
    acc = new_acc()
    for i in range(0, len(ks), bs):
        b = LD.collate([ds[int(k)] for k in ks[i:i + bs]])
        bd = {k: v.to(device).float() for k, v in b.items() if k in ("g05", "t05", "lines_mask", "events1", "road2")}
        P = pyramid(b["x"].to(device).float())
        accumulate(acc, P, bd, inside_mask(b["token"], device))
    return dict(n_frames=int(len(ks)), **summarize(acc))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="a stage-0 run folder (its model.pt: state + args) or a folder with such a model.pt")
    ap.add_argument("--state", default=None, help="a state dict of the pyramid alone (e.g. a structure arm's weights) to load over the run's pyramid")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    from lane_center.net.model import lane_net as LN

    b = LN.load_b(a.run, device="cuda")
    if a.state:
        b.pyr.load_state_dict(LN.load_checkpoint(a.state))
    r = review(b.pyr.eval(), n=a.n)
    print(json.dumps(r, indent=1))
    if a.json:
        json.dump(r, open(a.json, "w"), indent=1)
    return r


if __name__ == "__main__":
    main()
