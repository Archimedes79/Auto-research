"""python -m H5AutoGt COMMAND (from the repository root, in the conda environment of the project)

    info FILE                                     the tables of the file, its frames and its labelled area
    convert FILE --y right|left [--out DIR]       every frame as a lane graph; DIR defaults to <FILE without ending>_autogt
        [--frames N ...]                          only these frames
        [--pictures [N ...]]                      also draw them as PNG into DIR/pictures (without numbers: 5 spread over the converted frames)
    selftest                                      the tests, on a made-up file
"""
import argparse
import collections
import os
import sys
import time

from H5AutoGt import reader


def _info(args):
    for line in reader.describe(args.file):
        print(line)
    rec = reader.Recording(args.file)
    print(f"{len(rec.frames)} frames" + (f", {rec.frames[0]} .. {rec.frames[-1]}" if rec.frames else ""))
    print(f"labelled area x_min, x_max, y_min, y_max: {rec.roi}")


def _convert(args):
    from H5AutoGt import picture, store
    out = args.out or os.path.splitext(args.file)[0] + "_autogt"
    frames = args.frames
    drawn = None
    if args.pictures is not None:
        chosen = frames or reader.Recording(args.file).frames
        drawn = set(args.pictures) or {chosen[round(i * (len(chosen) - 1) / 4)] for i in range(5)}
        if drawn - set(chosen):
            sys.exit(f"--pictures: {sorted(drawn - set(chosen))} are not among the converted frames")
        os.makedirs(os.path.join(out, "pictures"), exist_ok=True)
    count, wrong, started = collections.Counter(), collections.Counter(), time.time()

    def each(frame, graph):
        count.update(e["type"] for e in graph["events"])
        wrong.update(graph["params"]["skipped"])
        if drawn and frame in drawn:
            picture.draw(graph, os.path.join(out, "pictures", f"{graph['sample']}.png"))
    done = store.convert(args.file, out, args.y, frames=frames, each=each)
    print(f"{len(done)} frames -> {out} ({(time.time() - started) / max(len(done), 1) * 1000:.0f} ms a frame)")
    print("events: " + ", ".join(f"{k} {n}" for k, n in sorted(count.items())))
    print("Entry (stop) / exit and the intersection areas are GUESSED from the centre lines: check them (H5AutoGt/README.md)")
    for what, n in sorted(wrong.items()):
        print(f"WARNING: {n} {what}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m H5AutoGt", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    info = sub.add_parser("info", help="what a file holds")
    info.add_argument("file")
    conv = sub.add_parser("convert", help="a file -> lane graphs")
    conv.add_argument("file")
    conv.add_argument("--y", choices=("right", "left"), required=True, help="the side the file's +y points to; a wrong value mirrors everything")
    conv.add_argument("--out", help="folder of the graphs (default: beside the file)")
    conv.add_argument("--frames", type=int, nargs="+")
    conv.add_argument("--pictures", type=int, nargs="*")
    sub.add_parser("selftest", help="the tests")
    args = ap.parse_args(argv)
    if args.command == "selftest":
        from H5AutoGt import selftest
        return selftest.run()
    try:
        (_info if args.command == "info" else _convert)(args)
    except (ValueError, KeyError, ImportError, OSError) as e:
        sys.exit(f"error: {e.args[0] if isinstance(e, KeyError) else e}")
