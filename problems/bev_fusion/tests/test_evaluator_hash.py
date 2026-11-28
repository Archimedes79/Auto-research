"""The evaluator hash covers the scored path (a stored prediction -> its numbers); CPU, a second, no data.

Every module of this problem that the class interface's adapter evaluation/bev_eval.py imports, directly or through another module (EVERY import: inside a
function, a self-test or an `if __name__` block too), must be in `bev_adapter.SCORED_FILES` (the problem's part of NUMBER_PATHS): an edit of such a file can
move a scored number, and only a changed hash refuses to resume a store across it. NOT_SCORED names the modules where the walk stops, each with the reason why
no scored number passes through it; an entry the walk never reaches must be taken out. A file in the list that the path does not import is refused too. An
import runs the __init__.py of every package above the module: those are on the path as well (empty today; a line added to one changes the hash).
(The same test as the lane problem's evaluation/tests/test_evaluator_hash.py.)

    python -P -m bev_fusion.tests.test_evaluator_hash      (from the problem folder, with its module path)"""
import ast
import os

from bev_fusion.evaluation import bev_adapter

ROOT = bev_adapter.ROOT
PKG = os.path.basename(ROOT)                                       # bev_fusion: a module is <PKG>.<folders>.<module>
PREDICTS = "it makes a prediction; a stored prediction is scored without it, and its code is in the prediction's identity (bev_eval.identity)"
NOT_SCORED = {
    f"{PKG}.net.chain": "the network: " + PREDICTS,
    f"{PKG}.net.model.extract": "the box decoding of a prediction (bev_adapter.outputs_of): " + PREDICTS,
    f"{PKG}.evaluation.bev_free": "the Runner's prediction path without the ground truth: " + PREDICTS,
    f"{PKG}.net.model.camera_encoder": "the DualBEV image heads that BEVSubject.benchmark times: no scored number",
    f"{PKG}.net.model.bevfusion_camera": "the BEVFusion image heads that BEVSubject.benchmark times: no scored number",
    f"{PKG}.evaluation.bev_timing": "milliseconds per module (bev_eval.time): no scored number",
    f"{PKG}.evaluation.bev_modules": "the module probe (bev_eval.probe): no scored number",
}


def modules():
    """dotted module name -> file, for every module of the package (its records and documents left out)"""
    out = {}
    for dp, dn, fn in os.walk(ROOT):
        dn[:] = sorted(d for d in dn if d not in ("__pycache__", "experiments", "literature"))
        for f in sorted(fn):
            if f.endswith(".py") and f != "__init__.py":
                out[".".join([PKG] + os.path.relpath(os.path.join(dp, f[:-3]), ROOT).split(os.sep))] = os.path.join(dp, f)
    return out


def imported(path, mods):
    """the files of this problem that the file `path` imports (every import statement; `from <package> import <module>` names the module)"""
    found = set()
    for node in ast.walk(ast.parse(open(path, encoding="utf-8").read())):
        if isinstance(node, ast.Import):
            found |= {mods[a.name] for a in node.names if a.name in mods}
        elif isinstance(node, ast.ImportFrom) and node.module:
            for a in node.names:
                name = f"{node.module}.{a.name}"
                if name in mods or node.module in mods:
                    found.add(mods.get(name) or mods[node.module])
    return found


def packages(path):
    """the __init__.py files that an import of the module file `path` runs: of its folder and every folder above it up to the problem folder"""
    d, out = os.path.dirname(path), []
    while os.path.normpath(d).startswith(os.path.normpath(ROOT)):
        out.append(os.path.join(d, "__init__.py"))
        d = os.path.dirname(d)
    return out


def scored_path(start, mods, extra=None):
    """the files reached from `start` through the imports (with the __init__.py files they run), the walk stopped at NOT_SCORED -> (files, the
    NOT_SCORED modules that were reached). extra = {file: [more files it imports]}: planted imports (the proof that the walk bites)"""
    stop = {os.path.normpath(mods[n]): n for n in NOT_SCORED if n in mods}
    seen, hit, todo = set(), set(), [os.path.normpath(start)]
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        if f in stop:
            hit.add(stop[f])
            continue
        seen.add(f)
        todo += [os.path.normpath(p) for p in sorted(imported(f, mods)) + packages(f) + list((extra or {}).get(f, []))]
    return seen, hit


def main():
    mods = modules()
    rel = lambda fs: sorted(os.path.relpath(f, ROOT).replace(os.sep, "/") for f in fs)  # noqa: E731
    listed = {os.path.normpath(os.path.join(ROOT, f)) for f in bev_adapter.SCORED_FILES}
    assert len(listed) == len(bev_adapter.SCORED_FILES) and all(os.path.isfile(f) for f in listed), "SCORED_FILES names a file twice or one that does not exist"
    assert listed <= {os.path.normpath(p) for p in bev_adapter.NUMBER_PATHS}, "the scored files are part of the evaluator hash"
    start = mods[f"{PKG}.evaluation.bev_eval"]
    path, hit = scored_path(start, mods)
    assert not path - listed, f"on the scored path and not in the evaluator hash (bev_adapter.SCORED_FILES): {rel(path - listed)}"
    assert not listed - path, f"in the evaluator hash and not on the scored path: {rel(listed - path)}"
    assert hit == set(NOT_SCORED), f"NOT_SCORED names modules the scored path does not reach (take them out): {sorted(set(NOT_SCORED) - hit)}"
    # the walk bites: a module that a file of the path starts to import is reported; an import inside a function counts
    targets = os.path.normpath(mods[f"{PKG}.net.prep.targets"])
    planted, _ = scored_path(start, mods, extra={targets: [mods[f"{PKG}.net.prep.augment"]]})
    assert rel(planted - listed) == ["net/prep/augment.py"], rel(planted - listed)
    assert os.path.normpath(mods[f"{PKG}.evaluation.bev_adapter"]) in imported(start,
                                                                               mods), "an import inside a function counts (bev_eval reads the adapter there)"
    print(f"test_evaluator_hash passed: the {len(listed)} files of the scored path are in the evaluator hash {bev_adapter.evaluator_hash()} "
          f"({', '.join(rel(listed))}); the walk stops at {sorted(NOT_SCORED)}")


if __name__ == "__main__":
    main()
