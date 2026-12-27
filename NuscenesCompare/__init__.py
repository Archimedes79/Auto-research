"""NuscenesCompare: a result on nuScenes under a published protocol, run from its authors' own code, beside the numbers the papers report.

THE INTERFACE (all of it; README.md has the setup, the protocol in words and what a number says):

    from NuscenesCompare import Benchmark

    bench = Benchmark()                                                # the protocol "cgnet"; nuScenes and the store from the machine file
    result = bench.score(graphs, "my network", frame="ego:CAM_FRONT")  # graphs: {sample token: dict(lines=[polylines (n, 2), metres], links=[(i, j)])}
    print(bench.table([result]))                                       # its row beside the published ones (markdown)

    Benchmark(protocol="cgnet", dataroot=None, version="v1.0-trainval", store=None, closed=(), stand_in=False)
      .check()                      [(what, ok, text)]: nuScenes, the packages, the protocol's code at the pinned commit
      .truth(tokens)                {sample token: dict(scene, location, ego, lidar, graph)}: the protocol's ground truth, built by its builder and kept
      .score(graphs, name, frame, axes="right-forward", tokens=None, spacing=None, workers=4, out=None, note=None, replace=False)      the result (a dict)
      .score_against(truth, graphs, name, ...)                         `score` with the ground truth handed in
      .table(results=(), published=True)                               markdown; a result is the dict or the path of its .json
      .close(tokens, why)           keep sample tokens closed on this machine (<store>/closed.json): every later use refuses them, the command line too
                                    (with a `store` of your own: every later use of that store)
      .close_scenes(names, why)     the same for whole scenes ("scene-0103"): every key frame of them
      .closed                       the sample tokens that are refused: those given, those kept in this store and those kept in the machine's own store
    Closed                          the error for a sample token of the closed list (a holdout): raised before anything of it is read
    KitMissing                      the error for a missing clone or package, with the command that fetches it
    PROTOCOLS, PUBLISHED            the protocols of the suite; the published rows

The same on the command line: `python -m NuscenesCompare check | score | close | table | published | selftest` from the repository root (cli.py).

A problem reaches the suite through these names. A run of an experiment does not import it: its numbers are diagnostics beside the papers, never a record,
and the snapshot of a run does not hold this folder."""
from NuscenesCompare.api import PROTOCOLS, Benchmark, Closed
from NuscenesCompare.cgnet_kit import KitMissing
from NuscenesCompare.published import ROWS as PUBLISHED

__all__ = ["Benchmark", "Closed", "KitMissing", "PROTOCOLS", "PUBLISHED"]
