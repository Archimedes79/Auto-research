# A. How to repeat the result

**Needs** (not in git, where the machine file says): the GaussianCaR features and the graph ground truth under
`<data root>/lane_center/b123/`; the frozen lane head B' `<runs root>/lane_center/e292_a_s0` and `_s1`, its token cache `e365_cache/` and
the label tables `e357_cache/`. One RTX 3060 (12 GB), WSL, conda environment `gcar`.

**Commands** (from `autoresearch/`):

```
python3 -m research tests lane_center
python3 -m research anchor lane_center E396.champ_s0
python3 -m research check lane_center E398
python3 -m research start lane_center E398 --seeds 0
python3 -m research start lane_center E398 --seeds 1      # once seed 0 is in stage 2 (GPU memory)
python3 -m research status lane_center
python3 -m research judge lane_center E398 --write
python3 -m research report lane_center ../problems/lane_center/experiments/E398_champion_retrained/report
```

A run that exists is never started again: to repeat the training, make a new experiment (`research new`) with the same card.

**Checks that tell a rebuild is right.** Stage 1: first loss {{first0}} / {{first1}} (seed 0 / 1) and at step 100 a total loss of
{{s100_0}} / {{s100_1}}. Stage 2: the first five batches hold the frames of the original runs. The numbers to reach are those of chapter 5.
