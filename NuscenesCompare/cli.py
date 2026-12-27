"""The command line of the suite, from the repository root: `python -m NuscenesCompare COMMAND ...` (`COMMAND --help` has the options, README.md the use).
Every command is one method of `Benchmark` (api.py), so what the command line does is what Python does.

A holdout is known here by the closed lists of this machine alone (`close`, `--closed`): a problem's graphs go through the problem's own tool, which knows its
splits (lane_center: tools/protocol/compare.py).

Exit codes: 0 done; 1 something is missing (check); 2 wrong arguments or input (a message; NUSCENESCOMPARE_TRACEBACK=1 shows where it came from)."""
import argparse
import json
import os
import sys

from NuscenesCompare.api import Benchmark
from NuscenesCompare.cgnet_kit import KitMissing
from NuscenesCompare.frames import AXES
from NuscenesCompare.graphs import read


def _parser():
    parser = argparse.ArgumentParser(prog="python -m NuscenesCompare", description="results on nuScenes under a published protocol, beside the published numbers")
    commands = parser.add_subparsers(dest="command", required=True)

    def places(command, store=True):
        command.add_argument("--dataroot", help="nuScenes (default: <data root>/nuscenes of the machine file)")
        if store:
            command.add_argument("--store", help="where the protocol's ground truth is kept (default: <data root>/nuscenes_compare)")

    def stand_in(command):
        command.add_argument("--stand-in", action="store_true", help="match without the package rtree: numbers marked as not the protocol's")

    check = commands.add_parser("check", help="is everything there? what is missing comes with its command")
    places(check)
    stand_in(check)

    score = commands.add_parser("score", help="score a file of graphs")
    score.add_argument("graphs", help="{sample token: dict(lines=[polylines], links=[(i, j)])} as .json or pickle")
    score.add_argument("--frame", required=True, help="the frame the lines are in: ego:<CHANNEL> (the vehicle at that sensor's key frame: ego:CAM_FRONT), "
                       "protocol (the lidar) or global (the map). The wrong one gives a low number and no error")
    score.add_argument("--axes", default="right-forward", choices=AXES, help="x to the right and y ahead (default), or x ahead and y to the left")
    score.add_argument("--name", help="what the row, and the result file, is called (default: the file's name)")
    score.add_argument("--note", help="a text for the row: what the network read, what it was trained on")
    score.add_argument("--tokens", help="a .json list of sample tokens: score these only")
    score.add_argument("--closed", help="a .json list of sample tokens that must not be scored, besides those closed on this machine")
    score.add_argument("--spacing", type=float, help="rewrite every line with a vertex every so many metres (default: its own vertices)")
    score.add_argument("--workers", type=int, default=4, help="processes side by side, about 1 GB each (default: 4)")
    score.add_argument("--out", help="the folder of the result file (default: <store>/results)")
    score.add_argument("--replace", action="store_true", help="write over a result of the same name (default: refused, before anything is scored)")
    places(score)
    stand_in(score)

    close = commands.add_parser("close", help="keep a holdout closed on this machine; no command opens it again")
    close.add_argument("list", help="a .json list of sample tokens (with --scenes: of scene names, scene-0103)")
    close.add_argument("--scenes", action="store_true", help="the list names scenes: every key frame of them is closed")
    close.add_argument("--why", required=True, help="what the holdout is (kept with every token)")
    places(close, store=False)                                                   # always the machine's own list: one in another store would not hold elsewhere

    table = commands.add_parser("table", help="results beside the published rows, as markdown")
    table.add_argument("results", nargs="*", help="result files of `score`")
    table.add_argument("--no-published", action="store_true", help="the results alone")

    commands.add_parser("published", help="the published rows alone")
    commands.add_parser("selftest", help="the tests of the suite (seconds)")
    return parser


def _say(text):
    """a line that is there at once, also when the output goes into a file"""
    print(text, flush=True)


def _list(path):
    """the list a .json file holds; anything else would score, or close, something that was not meant"""
    with open(path, encoding="utf-8") as f:
        values = json.load(f)
    if not isinstance(values, list):
        raise ValueError(f"{path}: a .json list is meant, got {type(values).__name__}")
    return values


def check(args):
    rows = Benchmark(dataroot=args.dataroot, store=args.store, stand_in=args.stand_in).check()
    for what, ok, text in rows:
        print(f"{'ok     ' if ok else 'MISSING'}  {what:14s} {text}")
    needed = [ok for what, ok, _ in rows if not (args.stand_in and what == "rtree, utm")]
    return 0 if all(needed) else 1


def score(args):
    bench = Benchmark(dataroot=args.dataroot, store=args.store, closed=_list(args.closed) if args.closed else (), stand_in=args.stand_in)
    _say(f"{len(bench.closed)} sample tokens are closed on this machine or by --closed (a holdout): none of them is scored")
    result = bench.score(read(args.graphs), args.name or os.path.splitext(os.path.basename(args.graphs))[0], args.frame, axes=args.axes,
                         tokens=_list(args.tokens) if args.tokens else None, spacing=args.spacing, workers=args.workers,
                         out=args.out or os.path.join(bench.store, "results"), note=args.note, replace=args.replace, say=_say)
    _say(result["file"])
    return 0


def close(args):
    bench = Benchmark(dataroot=args.dataroot)
    added = (bench.close_scenes if args.scenes else bench.close)(_list(args.list), args.why)
    print(f"{added} sample tokens added to {os.path.join(bench.store, 'closed.json')}; {len(bench.closed)} are closed")
    return 0


def table(args):
    print(Benchmark.table(args.results, not args.no_published))
    return 0


def published(args):
    print(Benchmark.table())
    return 0


def selftest(args):
    from NuscenesCompare import selftest as tests
    return tests.main()


COMMANDS = dict(check=check, score=score, close=close, table=table, published=published, selftest=selftest)


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        sys.exit(COMMANDS[args.command](args))
    except (ValueError, OSError, ImportError, KitMissing) as e:
        if os.environ.get("NUSCENESCOMPARE_TRACEBACK"):
            raise
        print(f"error: {e}", file=sys.stderr)
        sys.exit(2)
