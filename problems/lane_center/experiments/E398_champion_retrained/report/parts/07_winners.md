# 7. The winning systems

The champion stays **E396.champ** (decision D120); this experiment proposes no adoption. Its two-stage recipe is the base config
`training/configs/base.json`, its drawing is in chapter 2.

| | seed 0 | seed 1 |
|---|---|---|
| topo F1 / junction F1 | {{c0_topo}} / {{c0_junc}} | {{c1_topo}} / {{c1_junc}} |
| F1 at 1 m / lanes found | {{c0_f1}} / {{c0_found}} | {{c1_f1}} / {{c1_found}} |
| weights | `<runs root>/lane_center/E396.champ_s0` | `<runs root>/lane_center/E396.champ_s1` |
| retrained copy | `<runs root>/lane_center/E398.retrain_s0` | `<runs root>/lane_center/E398.retrain_s1` |

2.323 M parameters; 16.2 ms per frame on an RTX 3060 from cached features, batch 1, quiet machine (measured before the move to this system,
`PROBLEM.md`). The features of GaussianCaR are not part of that time: their extraction takes about 0.4 s per frame.

Table: The champion against the earlier system E324 s, which has five rule steps (`PROBLEM.md`; VAL, seeds 0 / 1). The champion gave up some quality for a simpler and faster system (decisions D113 and D120).

| system | topo F1 | F1 at 1 m | lanes found | ms per frame |
|---|---|---|---|---|
| **champion** | **0.6682 / 0.6813** | **0.8459 / 0.8476** | **0.7232 / 0.7214** | **16.2** |
| E324 s | 0.6912 / 0.6948 | 0.8777 / 0.8786 | 0.7653 / 0.7648 | 19.7 |
