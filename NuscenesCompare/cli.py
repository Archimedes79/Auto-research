"""Command line of the suite, from the repository root: `python -m NuscenesCompare COMMAND ...` (`COMMAND --help` has the options). Every command is one
method of `Benchmark` (api.py), so what the command line does is what Python does.

    check                     is everything there (nuScenes, the protocol's code, its two packages)? Exit 1 when not, with the command for what is missing
    score GRAPHS              a file of graphs ({sample token: dict(lines, links)}, .json or pickle) against the protocol -> its row, and <name>.json
    table [RESULT.json ...]   results beside the published rows, as markdown
    published                 the published rows alone
    selftest                  the tests of the suite (seconds; the part with the protocol's code is skipped where its clone is not on the machine)

Exit codes: 0 done, 1 something asked about is not there (check), 2 wrong arguments or input (a message, no traceback; NUSCENESCOMPARE_TRACEBACK=1 shows it)."""
import argparse
import json
import os
import sys

from NuscenesCompare import cgnet_kit as K
from NuscenesCompare import graphs as G
from NuscenesCompare.api import Benchmark


def _parser():
    p = argparse.ArgumentParser(prog="python -m NuscenesCompare", description="results on nuScenes under a published protocol, beside the published numbers")
    sub = p.add_subparsers(dest="command", required=True)

    def places(q):
        q.add_argument("--dataroot", help="nuScenes (default: <data root>/nuscenes of the machine file)")
        q.add_argument("--store", help="where the protocol's ground truth is kept (default: <data root>/nuscenes_compare)")
        q.add_argument("--stand-in", action="store_true", help="match without the package rtree: numbers marked as not the protocol's")
    places(sub.add_parser("check", help="is everything there?"))
    q = sub.add_parser("score", help="score a file of graphs")
    q.add_argument("graphs", help="{sample token: dict(lines=[polylines], links=[(i, j)])} as .json or pickle")
    q.add_argument("--name", help="what the row is called (default: the file's name)")
    q.add_argument("--frame", default="protocol", help="the frame of the lines: protocol (default), ego:<CHANNEL> (ego:CAM_FRONT), global")
    q.add_argument("--axes", default="right-forward", choices=("right-forward", "forward-left"))
    q.add_argument("--tokens", help="a .json list of sample tokens: score these only")
    q.add_argument("--closed", help="a .json list of sample tokens that must not be scored (a holdout): the run is refused if the file of graphs names one")
    q.add_argument("--spacing", type=float, help="rewrite every line with a vertex every so many metres (default: its own vertices)")
    q.add_argument("--note", help="a text for the row: what the network read, what it was trained on")
    q.add_argument("--workers", type=int, default=4)
    q.add_argument("--out", help="the folder of the result file (default: <store>/results)")
    places(q)
    q = sub.add_parser("table", help="results beside the published rows")
    q.add_argument("results", nargs="*", help="result files of `score`")
    q.add_argument("--no-published", action="store_true")
    sub.add_parser("published", help="the published rows")
    sub.add_parser("selftest", help="the tests of the suite")
    return p


def _list(path):
    with open(path, encoding="utf-8") as f:
        return list(json.load(f))


def run(argv):
    a = _parser().parse_args(argv)
    if a.command == "selftest":
        from NuscenesCompare import selftest
        return selftest.main()
    if a.command == "published":
        print(Benchmark.table())
        return 0
    if a.command == "table":
        print(Benchmark.table(a.results, not a.no_published))
        return 0
    if a.command == "check":
        rows = Benchmark(dataroot=a.dataroot, store=a.store, stand_in=a.stand_in).check()
        for what, ok, text in rows:
            print(f"{'ok     ' if ok else 'MISSING'}  {what:14s} {text}")
        return 0 if all(ok or (a.stand_in and what == "rtree, utm") for what, ok, _ in rows) else 1
    b = Benchmark(dataroot=a.dataroot, store=a.store, closed=_list(a.closed) if a.closed else (), stand_in=a.stand_in)
    graphs = G.read(a.graphs)
    name = a.name or os.path.splitext(os.path.basename(a.graphs))[0]
    res = b.score(graphs, name, a.frame, a.axes, _list(a.tokens) if a.tokens else None, a.spacing, a.workers, a.out or os.path.join(b.store, "results"), a.note)
    print(res["file"])
    return 0


def main(argv=None):
    try:
        sys.exit(run(sys.argv[1:] if argv is None else argv))
    except (ValueError, OSError, K.KitMissing) as e:
        if os.environ.get("NUSCENESCOMPARE_TRACEBACK"):
            raise
        print(f"error: {e}", file=sys.stderr)
        sys.exit(2)
