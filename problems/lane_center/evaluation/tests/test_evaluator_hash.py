"""The evaluator hash covers the scored path (stored dump -> prediction -> numbers); CPU, a second, no data.

Every module of this problem that evaluation/adapter.py imports, directly or through another module (EVERY import: inside a function, a self-test or
an `if __name__` block too), must be in `adapter.EVALUATOR_FILES`: an edit of such a file can move a scored number, and only a changed hash keeps the
judge from accepting a `from` control across it. NOT_SCORED names the modules where the walk stops, each with the reason why no scored number passes
through it; an entry the walk never reaches must be taken out. A file in the list that the path does not import is refused too. An import runs the
__init__.py of every package above the module: those are on the path as well (empty today; a line added to one changes the hash).

The GT tool is closed the same way. Every public name of it that a file of the path uses (`GtGenerator.<name>`, an alias of the package, `from GtGenerator import <name>`)
is in exactly one table below: DATA_READS (stored GT and the signatures that name it: data, named in a record by the lane signature and the file hash of the graph GT),
TOOL_DERIVED (a computation the scorer runs: the file of the tool that owns it is in the evaluator hash) or TOOL_CONSTANTS. A name in no table fails the test, so a new use of
the tool is classified by someone who reads what it does; an entry the path never uses is refused. A file of the tool in the hash may import only the files in the hash and
TOOL_DATA (the modules that give stored GT and signatures): another import of the tool brings code the hash does not cover.

    python -P -m lane_center.evaluation.tests.test_evaluator_hash        (with the module path: README.md; `research tests lane_center` runs it)"""
import ast
import os
import tempfile

from lane_center.evaluation import adapter

ROOT = adapter.ROOT
PKG = os.path.basename(ROOT)                                       # lane_center: a module is <PKG>.<folders>.<module>
NOT_SCORED = {
    f"{PKG}.training.bflc_paths": "where code, data and runs are: no number",
    f"{PKG}.net.model.jtoken": "the token head: `lane_readout.batch_dump` reads its `probs` / `decode` when the predict step WRITES a dump; reading and "
                               "decoding a stored dump calls neither",
    f"{PKG}.net.prep.lane_tok_data": "the GT tables of the token cache build and of the label step (`lane_tokcache.label_frame`, `build`): a stored dump is "
                                     "decoded without them",
    f"{PKG}.net.model.jtok": "the pair gate of the token cache build's command line (`lane_tokcache.py build`)",
    f"{PKG}.net.model.lane_net": "the network of the token cache build's command line (`lane_tokcache.py build`)",
}
# the package of the GT tool (a line of interface_selftest.NAMED_ONLY: this test names the folder as a whole to read which of its public names the scored path uses)
TOOL = "GtGenerator"
DATA_READS = ("load_lane", "lane_tokens", "lane_signature")
TOOL_DERIVED = ("sparse_map", "sparse_grid_maps", "sparse_link_scales", "sparse_link_curves", "hermite_curve")
TOOL_CONSTANTS = {"SPARSE_FLAGS": "sparse_map"}                    # a constant of the module of a derived product: counts when that product is used (its file is hashed then)
TOOL_DATA = ("lane_gt", "gt_api")                                  # tool modules a hashed tool file imports for stored GT and signatures (`signature`, `load`), never in a computation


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


def tool():
    """the GT tool's package: the one place of this file that holds it as a value"""
    import GtGenerator
    return GtGenerator


def tool_names(files):
    """{public name of the GT tool: the files that use it} for the modules `files`: `X.<name>` for every alias X of the package, `from <package> import <name>`"""
    used = {}
    for f in files:
        tree = ast.parse(open(f, encoding="utf-8").read())
        alias = {a.asname or a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names if a.name == TOOL}
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in alias:
                used.setdefault(node.attr, set()).add(f)
            elif isinstance(node, ast.ImportFrom) and node.module == TOOL and not node.level:
                for a in node.names:
                    used.setdefault(a.name, set()).add(f)
    return used


def classify(used):
    """the names in `used` that no table of this file knows (the test fails for one), the entries of the tables that nothing uses (the test fails for one) and the constants
    whose derived product is not used: -> (unknown, unused, orphans)"""
    known = set(DATA_READS) | set(TOOL_DERIVED) | set(TOOL_CONSTANTS)
    return sorted(set(used) - known), sorted(known - set(used)), sorted(c for c, p in TOOL_CONSTANTS.items() if c in used and p not in used)


def tool_files(files, folder):
    """the files in `folder` (the GT tool) that the modules `files` run: the owners of the derived products they use"""
    pkg = tool()
    return {os.path.normpath(os.path.join(folder, getattr(pkg, name).__module__.rsplit(".", 1)[-1] + ".py")) for name in set(tool_names(files)) & set(TOOL_DERIVED)}


def tool_imports(path):
    """the modules of the GT tool that the tool file `path` imports (relative imports and `import <package>.<module>`, wherever in the file)"""
    out = set()
    for node in ast.walk(ast.parse(open(path, encoding="utf-8").read())):
        if isinstance(node, ast.ImportFrom) and node.level:
            out |= {node.module.split(".")[0]} if node.module else {a.name for a in node.names}
        elif isinstance(node, ast.Import):
            out |= {a.name.split(".")[1] for a in node.names if a.name.startswith(TOOL + ".")}
    return out


def main():
    mods = modules()
    rel = lambda fs: sorted(os.path.relpath(f, ROOT).replace(os.sep, "/") for f in fs)  # noqa: E731
    listed = {os.path.normpath(f) for f in adapter.EVALUATOR_FILES}
    assert len(listed) == len(adapter.EVALUATOR_FILES) and all(os.path.isfile(f) for f in listed), "EVALUATOR_FILES names a file twice or a file that does not exist"
    own = os.path.normpath(ROOT) + os.sep
    external = {f for f in listed if not f.startswith(own)}                                   # files of the GT tool
    listed -= external
    path, hit = scored_path(mods[f"{PKG}.evaluation.adapter"], mods)
    assert not path - listed, f"on the scored path and not in the evaluator hash (adapter.EVALUATOR_FILES): {rel(path - listed)}"
    assert not listed - path, f"in the evaluator hash and not on the scored path: {rel(listed - path)}"
    assert external, "the scorer builds the node table with the GT tool: its file must be in the evaluator hash"
    folders = {os.path.dirname(f) for f in external}
    assert len(folders) == 1, f"the GT tool's files in the evaluator hash are in one folder: {sorted(folders)}"
    folder = folders.pop()
    unknown, unused, orphans = classify(tool_names(path))
    assert not unknown, f"the scored path uses names of the GT tool that no table of this file classifies (DATA_READS, TOOL_DERIVED, TOOL_CONSTANTS): {unknown}"
    assert not unused, f"entries of the tables of this file that no file of the scored path uses (take them out): {unused}"
    assert not orphans, f"constants of the GT tool used without the derived product of their module: {orphans}"
    assert external == tool_files(path, folder), f"the GT tool's files in the evaluator hash {rel(external)} are not those the scored path runs {rel(tool_files(path, folder))}"
    allowed = {os.path.basename(f)[:-3] for f in external} | set(TOOL_DATA)
    for f in sorted(external):
        assert tool_imports(f) <= allowed, f"{os.path.basename(f)} imports tool modules the evaluator hash does not cover: {sorted(tool_imports(f) - allowed)} (the hash holds {sorted(allowed)})"
    assert hit == set(NOT_SCORED), f"NOT_SCORED names modules the scored path does not reach (take them out): {sorted(set(NOT_SCORED) - hit)}"
    # the walk bites: a module that a file of the path starts to import is reported; an import inside a function and a module taken from its package count
    readout = os.path.normpath(mods[f"{PKG}.net.model.lane_readout"])
    planted, _ = scored_path(mods[f"{PKG}.evaluation.adapter"], mods, extra={readout: [mods[f"{PKG}.net.model.qnodes"]]})
    assert rel(planted - listed) == ["net/model/qnodes.py"], rel(planted - listed)
    assert os.path.normpath(mods[f"{PKG}.evaluation.lane_dump"]) in imported(mods[f"{PKG}.evaluation.adapter"], mods), "an import inside a function counts (adapter reads the dump's reader there)"
    task = f"{PKG}.evaluation.lane_task"
    assert mods[f"{task}.measures"] in imported(mods[f"{PKG}.evaluation.qgraph_eval"], mods) and mods[f"{task}.geometry"] in imported(mods[f"{task}.measures"], mods)
    # the closed tables bite: a derived product, an alias of the package, a name that no table knows, a constant without its product, a tool file that imports more
    with tempfile.TemporaryDirectory() as tmp:
        def make(name, text):
            with open(os.path.join(tmp, name), "w") as f:
                f.write(text)
            return os.path.join(tmp, name)
        derived, reads, alias = (make("a.py", "import GtGenerator\nx = GtGenerator.hermite_curve\n"), make("b.py", "import GtGenerator\nx = GtGenerator.load_lane\n"),
                                 make("c.py", "import GtGenerator as G\nx = G.hermite_curve\n"))
        assert tool_files([derived], folder) == external and tool_files([alias], folder) == external and not tool_files([reads], folder), "a call of a derived product counts, a read of stored GT does not"
        assert classify(tool_names([derived, reads, alias])) == ([], sorted(set(DATA_READS) - {"load_lane"} | set(TOOL_DERIVED) - {"hermite_curve"} | set(TOOL_CONSTANTS)), [])
        new = make("d.py", "from GtGenerator import pixel_maps, SPARSE_FLAGS\n")
        assert classify(tool_names([new]))[0] == ["pixel_maps"] and classify(tool_names([new]))[2] == ["SPARSE_FLAGS"], "a name that no table knows and a constant without its product are found"
        assert tool_imports(make("e.py", "import numpy\nfrom . import lane_gt\nfrom .gt_api import load_lane\n")) <= allowed, "the modules for stored GT are allowed"
        assert tool_imports(make("f.py", "from . import layers\n")) == {"layers"} and tool_imports(make("g.py", "from .layers import AREAS\n")) == {"layers"}, "another module of the tool is found"
        assert tool_imports(make("h.py", f"import {TOOL}.layers\n")) == {"layers"}
    print(f"test_evaluator_hash passed: the {len(listed) + len(external)} files of the scored path are the evaluator hash {adapter.evaluator_now()} "
          f"({', '.join(rel(listed | external))}); the walk stops at {sorted(NOT_SCORED)}; the tool names used: {sorted(tool_names(path))}")


if __name__ == "__main__":
    main()
