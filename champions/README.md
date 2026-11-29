# champions - the facts of each problem's best network and its comparison networks

**The one place that says who is champion.** `research adopt` (a compared arm with a KEEP) or `research register` (a measured network), both
on the owner's decided decision, write what is here; a problem's `PROBLEM.md` points here and copies no champion numbers. Protected
(`research grant` under a decided decision for a hand edit).

**No code here.** A champion's code is in its problem folder (`../problems/<name>/`), exactly in its experiment's snapshot tag; `research anchor`
repeats its evaluation step with the working tree and must give its numbers. Weights and predictions are in the runs root of the machine file.

```
<name>/
  README.md           who is champion, the comparison networks, their numbers and where their weights come from: written from the files
                      below and the runs' records, not by hand. A problem without champions.json has no registered network yet (a README
                      it has until then is replaced by the first registration)
  champions.json      who is champion, who is a comparison network, and the history with the decision of each entry
  <experiment>.<arm>/
    network.json      per seed: the run, its config, the weights (run folder, checkpoint, sha256), split, frames, scenes, the key numbers
                      (score, guards, control floor), the per-scene counts (paired comparisons and report tables without running the
                      network), the evaluation's identity, the cost the evaluation measured; a champion also its recipe, the base config as
                      it was when it became champion (`research tests <name>` compares the base config with it)
    architecture.svg  the problem's drawing at adoption, when it has one (training/architecture.svg)
```
A report (`research report`) takes numbers and counts from here and draws its pictures again from the stored predictions and the raw data.
A replaced champion stays as a comparison network. Rules: `../autoresearch/research/README.md`.
