"""Where the suite reads nuScenes and keeps what it builds. The data root is RESEARCH_DATA (set by the research system for what it starts), else `data` of the
machine file (~/.research/machine.json, or the file RESEARCH_MACHINE names): the rule of GtGenerator/where.py and of the research core, read here without
importing either. nuScenes is <data root>/nuscenes; the store is <data root>/nuscenes_compare (a protocol's ground truth per key frame: made from the
nuScenes map, so it stays on the machine like nuScenes itself). `Benchmark(dataroot=..., store=...)` takes other places."""
import json
import os


class NoDataRoot(ValueError):
    """nothing on this machine names a data root: no RESEARCH_DATA and no machine file"""


def machine_file():
    """the machine file: RESEARCH_MACHINE, else ~/.research/machine.json"""
    return os.path.abspath(os.path.expanduser(os.environ.get("RESEARCH_MACHINE") or "~/.research/machine.json"))


def data_root():
    """the data root of this machine. NoDataRoot (with what to do) where nothing names one, ValueError where the machine file is there and cannot be used.
    There is no fallback into the repository"""
    data = os.environ.get("RESEARCH_DATA")
    if not data:
        path = machine_file()
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f).get("data")
        except FileNotFoundError:
            raise NoDataRoot(f"no data root: RESEARCH_DATA is not set and there is no machine file {path}. Make one (`research machine`), or give the "
                             "places: --dataroot and --store") from None
        except (OSError, ValueError, AttributeError) as e:
            raise ValueError(f"the machine file {path} cannot be read ({type(e).__name__}): repair it, it says where the closed list is") from None
    if not data or not isinstance(data, str) or not os.path.isabs(data):
        raise ValueError(f"the data root must be an absolute path, got {data!r} (RESEARCH_DATA, or `data` of {machine_file()})")
    return data


def nuscenes():
    return os.path.join(data_root(), "nuscenes")


def store():
    return os.path.join(data_root(), "nuscenes_compare")
