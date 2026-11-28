"""Where the BEV code finds its data, from the data root of the machine (RESEARCH_DATA from the research worker, else `data` of the machine file):

    site()                <data root>/bev_fusion, the folder of the problem's data. It holds data/cache, models/pretrained and a link runs -> the problem's
                          run root; a config names its files relative to it. Without a data root it refuses with a message (there is no quiet fallback).
    at_site(path)         a file a config names, as the code opens it: a relative path below site(), an absolute one (and "", off) as it is. The code that
                          opens such a file resolves it here; nothing changes the working folder for it, only the trainer's entry function works in site().
    nuscenes_root(mini)   the raw nuScenes data as the code reads it (datasets/nuscenes/README.md): the view <data root>/nuscenes (trainval) or
                          <data root>/nuscenes_mini; where that view is not there, the link of older set-ups to the same folder, ~/data/nuscenes_full or
                          ~/data/nuscenes (what the stored configs name as data_root), and one printed line says so.
"""
import json
import os

VIEWS = {False: ("nuscenes", "~/data/nuscenes_full"), True: ("nuscenes_mini", "~/data/nuscenes")}      # mini? -> (view of the data root, the older link)


def machine_file():
    """the machine file: RESEARCH_MACHINE, else ~/.research/machine.json (the rule of autoresearch/research/paths.py machine_file, which the problem does not
    import at run time; tests/test_chain.py checks that the two agree)"""
    return os.path.abspath(os.path.expanduser(os.environ.get("RESEARCH_MACHINE") or "~/.research/machine.json"))


def _data_root():
    data = os.environ.get("RESEARCH_DATA", "")
    if not data:
        try:
            with open(machine_file(), encoding="utf-8") as f:
                data = json.load(f).get("data", "")
        except (OSError, ValueError):
            data = ""
    return data


def site():
    data = _data_root()
    if not data:
        raise RuntimeError(f"no data root: neither RESEARCH_DATA nor `data` in the machine file {machine_file()} (python3 -m research machine init ...); "
                           "the BEV code reads its caches, weights and runs below <data root>/bev_fusion")
    return os.path.join(data, "bev_fusion")


def at_site(path):
    return path if not path or os.path.isabs(path) else os.path.join(site(), path)


_SAID = set()                                                    # the fallbacks already reported (one line per root and process)


def nuscenes_root(mini=False):
    view, link = VIEWS[bool(mini)]
    data = _data_root()
    path = os.path.join(data, view)
    if data and os.path.isdir(path):
        return path
    old = os.path.expanduser(link)
    if old not in _SAID:
        _SAID.add(old)
        print(f"nuScenes: {'no view ' + path if data else 'no data root'}; reading {old}", flush=True)
    return old
