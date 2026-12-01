"""A textual mutant in place of its module: the mutated copy of a module of the package is built from its text and registered under the module's
dotted name (and as its package's attribute) before it runs, so every importer gets the mutant, also one that imports it back; everything else
comes from the package itself. Used by the tests that run mutants in a child process (test_lane_tokcache.py, test_lane_net.py) and, in the
process, by test_jlive_train.py (`module`).

    python -P -m lane_center.net.tests.mutant <module> <mutated file> [args]                    the copy runs as the program (__main__) and is the module
    python -P -m lane_center.net.tests.mutant <module> <mutated file> --main <program> [args]   the copy is the module, the module <program> runs
    python -P -m lane_center.net.tests.mutant selftest

`unless_passed`: a test's mutant run is left out when the same inputs (every .py file of the problem, the core and GtGenerator, the split
file, the interpreter, torch and numpy versions) already had a run that killed every mutant; MUTANTS_FRESH=1 runs them anyway."""
import datetime
import hashlib
import importlib
import json
import os
import runpy
import subprocess
import sys
import tempfile
import types

FRESH = "MUTANTS_FRESH"


def inputs():
    """(roots, files) a mutant run of this problem depends on: every .py file of the problem and of every top folder of the repository but
    problems/, temp/, wsl/ and the hidden ones (the core: trainer.py imports trainkit; the ground truth: the token cache and its loaders
    import it), and the split file (the toy's TEST guard reads it)"""
    from lane_center.training import bflc_paths as BP
    top = sorted(d for d in os.listdir(BP.REPO) if os.path.isdir(os.path.join(BP.REPO, d)) and not d.startswith(".") and d not in ("problems", "temp", "wsl"))
    return [BP.ROOT] + [os.path.join(BP.REPO, d) for d in top], [os.path.join(BP.ROOT, "data", "splits.json")]


def sources_key(roots, files=()):
    """the sha256 (16 hex) of the interpreter, torch and numpy versions, of the path and bytes of every .py file below `roots` and of the
    bytes of `files` (a missing one counts as missing)"""
    import numpy
    import torch
    h = hashlib.sha256(f"{sys.version}|{torch.__version__}|{numpy.__version__}".encode())
    for i, root in enumerate(roots):
        for d, dirs, names in os.walk(root):
            dirs[:] = sorted(x for x in dirs if x != "__pycache__")
            for f in sorted(x for x in names if x.endswith(".py")):
                p = os.path.join(d, f)
                h.update(f"{i}:{os.path.relpath(p, root)}".replace(os.sep, "/").encode() + b"\0")
                with open(p, "rb") as fh:
                    h.update(fh.read() + b"\0")
    for i, p in enumerate(files):
        h.update(f"file {i}\0".encode())
        try:
            with open(p, "rb") as fh:
                h.update(fh.read() + b"\0")
        except FileNotFoundError:
            h.update(b"missing\0")
    return h.hexdigest()[:16]


def unless_passed(test, n, run, where=None, stamps=None):
    """run() -> the names of the mutants left (survived, crashed, not applied); not called when a run of `test` with the same inputs killed
    all `n` mutants (and MUTANTS_FRESH is unset); a run that kills all n with inputs unchanged during the run is noted in `stamps` (the
    problem's scratch: never a record). where = (roots, files), default `inputs()`"""
    from lane_center.training import bflc_paths as BP
    roots, files = where or inputs()
    stamps = stamps or os.path.join(BP.SCRATCH, "mutant_passes.json")
    key = sources_key(roots, files)
    rec = _read(stamps).get(test) or {}
    if not os.environ.get(FRESH) and rec.get("key") == key and rec.get("killed") == n:
        print(f"mutants of {test}: not run, all {n} were killed on {rec['when']} with the same inputs (key {key}; {FRESH}=1 runs them)", flush=True)
        return []
    left = run()
    if left:
        return left
    if sources_key(roots, files) != key:
        print(f"mutants of {test}: all {n} killed, not noted: an input changed during the run", flush=True)
        return left
    seen = _read(stamps)                                        # read again: another test may have noted its pass meanwhile
    seen[test] = dict(key=key, killed=n, when=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"))
    tmp = f"{stamps}.{os.getpid()}"
    try:
        os.makedirs(os.path.dirname(stamps), exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(seen, fh, indent=1)
        os.replace(tmp, stamps)
    except OSError as e:
        print(f"mutants of {test}: all {n} killed, not noted ({e})", flush=True)
    return left


def _read(stamps):
    try:
        with open(stamps, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def module(name, path, run_name=None):
    """the module built from the text of the file `path`, registered in sys.modules under `name` (and, for a dotted name, as its package's
    attribute) before its code runs; run_name: the __name__ its code sees (`__main__`: it runs as the program)"""
    mod = types.ModuleType(run_name or name)
    mod.__file__ = path
    mod.__package__ = name.rpartition(".")[0]
    sys.modules[name] = mod
    if run_name:
        sys.modules[run_name] = mod
    if "." in name:
        parent, _, leaf = name.rpartition(".")
        setattr(importlib.import_module(parent), leaf, mod)
    with open(path, encoding="utf-8") as fh:
        code = compile(fh.read(), path, "exec")
    exec(code, mod.__dict__)
    return mod


def run(argv):
    name, path, rest = argv[0], argv[1], argv[2:]
    if rest[:1] == ["--main"]:
        sys.argv = [rest[1]] + rest[2:]
        module(name, path)
        runpy.run_module(rest[1], run_name="__main__", alter_sys=True)
    else:
        sys.argv = [path] + rest
        module(name, path, run_name="__main__")


def selftest():
    """a copy stands in for its module (an importer gets it); an unmutated copy run as the program passes; a mutated one fails"""
    paths = "lane_center.training.bflc_paths"
    real = importlib.import_module(paths)
    with tempfile.TemporaryDirectory() as tmp:
        same, bad = os.path.join(tmp, "same.py"), os.path.join(tmp, "bad.py")
        src = open(real.__file__, encoding="utf-8").read()
        old = "    return os.path.join(ROOT, p)\n"
        assert src.count(old) == 1, old
        open(same, "w", encoding="utf-8").write(src)
        open(bad, "w", encoding="utf-8").write(src.replace(old, "    return p\n"))
        out = [subprocess.run([sys.executable, "-P", "-m", __spec__.name, paths, p], capture_output=True, text=True) for p in (same, bad)]
        assert out[0].returncode == 0 and "bflc_paths ok" in out[0].stdout, out[0].stderr[-800:]
        assert out[1].returncode != 0 and "AssertionError" in out[1].stderr, (out[1].returncode, out[1].stderr[-800:])
        mod = module(paths, bad)
        lane_train = importlib.import_module("lane_center.training.train.lane_train")
        assert lane_train.BP is mod is sys.modules["lane_center.training"].bflc_paths and mod.resolve("x") == "x", "the importer does not get the stand-in"
    fresh = os.environ.pop(FRESH, None)                         # the caller's MUTANTS_FRESH (a forced suite) must not change this selftest
    try:
        with tempfile.TemporaryDirectory() as tmp:
            _selftest_unless_passed(tmp)
    finally:
        if fresh is not None:
            os.environ[FRESH] = fresh
    print("mutant selftest ok: a copy stands in for its module, an unmutated copy passes as the program, a mutated one fails; a full mutant pass "
          "spares the next run of the same inputs (not a changed one, a failed one, one changed during the run or one with MUTANTS_FRESH)")


def _selftest_unless_passed(tmp):
    """unless_passed: a full pass is noted and spares the next run of the same inputs; a changed, renamed or added .py source (in either
    root), a changed listed file, MUTANTS_FRESH, a mutant left, another count or an input changed during the run run them again or note
    nothing; the defaults cover what the mutant tests load"""
    def write(p, text):
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(text)
    calls = []
    one_, two = os.path.join(tmp, "one"), os.path.join(tmp, "two")
    listed, stamps = os.path.join(tmp, "splits.json"), os.path.join(tmp, "stamps.json")
    os.makedirs(one_)
    os.makedirs(two)
    write(os.path.join(one_, "a.py"), "x = 1\n")
    write(os.path.join(one_, "notes.md"), "not a source\n")
    write(listed, "[1]\n")
    where = ([one_, two], [listed])

    def times(n=2, left=(), during=None):
        before = len(calls)

        def run():
            calls.append(1)
            if during:
                during()
            return list(left)
        assert unless_passed("t", n, run, where, stamps) == list(left)
        return len(calls) - before
    assert (times(), times(), times(n=3)) == (1, 0, 1), "a pass of the same inputs does not spare the next run (or a new count does)"
    write(os.path.join(one_, "notes.md"), "changed, still not a source\n")
    assert times(n=3) == 0, "a file that is neither a .py file nor listed changes the key"
    for change, what in ((lambda: write(os.path.join(one_, "a.py"), "x = 2\n"), "a changed source"),
                         (lambda: os.rename(os.path.join(one_, "a.py"), os.path.join(one_, "b.py")), "a renamed source"),
                         (lambda: write(os.path.join(two, "c.py"), ""), "a source in the second root"),
                         (lambda: write(listed, "[2]\n"), "a changed listed file")):
        change()
        assert times(n=3) == 1 and times(n=3) == 0, f"{what} does not run the mutants again"
    os.environ[FRESH] = "1"
    try:
        assert times(n=3) == 1, f"{FRESH} does not run the mutants"
    finally:
        del os.environ[FRESH]
    write(os.path.join(two, "d.py"), "")
    assert times(n=3, left=["m"]) == 1 and times(n=3, left=["m"]) == 1, "a run with a mutant left is noted as a pass"
    assert times(n=3, during=lambda: write(os.path.join(two, "d.py"), "y = 1\n")) == 1 and times(n=3) == 1, "a pass with an input changed during the run is noted"
    assert unless_passed("u", 1, lambda: calls.append(1) or [], where, stamps) == [] and set(_read(stamps)) == {"t", "u"}, "a second test's pass loses the first's"
    # the defaults: every file the mutant tests mutate or load from outside the problem lies below a root, the split file is listed
    from lane_center.training import bflc_paths as BP
    roots, files = inputs()
    need = [os.path.join(BP.ROOT, *p.split("/")) for p in ("training/train/jlive_train.py", "net/model/lane_net.py", "net/prep/lane_tokcache.py",
                                                           "net/tests/mutant.py", "net/tests/test_jlive_train.py", "net/tests/test_lane_net.py")]
    need += [os.path.join(BP.REPO, "autoresearch", "trainkit", "control.py")]
    loaded = [m.__file__ for m in list(sys.modules.values()) if os.path.isabs(getattr(m, "__file__", None) or "")]   # (torch's op namespaces say "_ops.py")
    need += [p for p in loaded if p.startswith(os.path.abspath(BP.REPO) + os.sep) and p.endswith(".py")]      # every repository module this test loaded
    assert len(need) > 12, need
    for p in need:
        assert os.path.isfile(p) and any(os.path.commonpath([os.path.abspath(p), os.path.abspath(r)]) == os.path.abspath(r) for r in roots), f"{p} is no input of the key"
    assert os.path.join(BP.ROOT, "data", "splits.json") in files, "the split file is no input of the key"


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        selftest()
    else:
        run(sys.argv[1:])
