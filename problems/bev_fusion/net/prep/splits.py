"""The scene lists of the training splits (`../splits/<name>.json`) and what a run records of them. Standard library only.

    python -P -m bev_fusion.net.prep.splits resolve                  stdin: a config (json) -> stdout: the config with the lists of its "split" filled in
                                                       (what the config readers do: net/chain.py read_raw)
    python -P -m bev_fusion.net.prep.splits names NAME               the scene names of a split, one per line (train, then val)
    python -P -m bev_fusion.net.prep.splits manifest RUN_DIR [--card RUN_JSON]
                                                       writes RUN_DIR/manifest.json: the split, GT, code and card of a run, read from the files it wrote
    python -P -m bev_fusion.net.prep.splits split-json RUN_DIR OUT_DIR
                                                       writes OUT_DIR/split.json (the scene lists of the run, nulls and a note when it wrote no config.json)

A config says `"split": "large"` instead of carrying 500 scene names (the base config does). `resolve` replaces the key by `train_scenes` / `val_scenes` (and
the comment key `_split`, which the config classes ignore); both config readers call it (net/chain.py read_raw), so the trainer and the evaluation see the exact
lists, and the config the trainer copies into the run folder holds them.
A config without `"split"` is returned as it is (stored configs with inline lists keep working); `"split": null` drops the key and keeps the lists the config
has (without a list it is refused: the run would silently take the whole official split); a split and a non-empty list together are refused (which one would
win?), empty lists next to a split are no lists.
"""
import argparse
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SPLITS = os.path.join(HERE, "..", "..", "splits")             # bev_fusion/splits/
LISTS = ("train_scenes", "val_scenes")                              # the config keys the lists go to


def load(name, splits_dir=SPLITS):
    """{"about", "gt", "train", "val"} of the split file <name>.json; ValueError for an unknown name or lists that overlap or repeat a scene"""
    if not re.fullmatch(r"[a-z0-9_]+", str(name)):
        raise ValueError(f"split {name!r}: lower-case letters, digits and _ only")
    path = os.path.join(splits_dir, name + ".json")
    if not os.path.isfile(path):
        have = sorted(f[:-5] for f in os.listdir(splits_dir) if f.endswith(".json")) if os.path.isdir(splits_dir) else []
        raise ValueError(f"no split {name!r} in {splits_dir} (there are: {', '.join(have) or 'none'})")
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    train, val = d.get("train"), d.get("val")
    if not (isinstance(train, list) and isinstance(val, list) and train and val):
        raise ValueError(f"{path}: needs the non-empty lists train and val")
    if len(set(train)) != len(train) or len(set(val)) != len(val) or set(train) & set(val):
        raise ValueError(f"{path}: a scene is listed twice or in train and val")
    return d


def resolve(cfg, splits_dir=SPLITS):
    """cfg with the lists of its "split" filled in (a copy); a config without the key is returned as it is"""
    if "split" not in cfg:
        return cfg
    out = {k: v for k, v in cfg.items() if k != "split"}
    name = cfg["split"]
    # "split": null = no split, the config keeps its own lists (e.g. a base with a split + a preset that brings a small set)
    if name is None:
        if not any(out.get(k) for k in LISTS):
            raise ValueError("split null and no train_scenes / val_scenes: the run would take the whole official split; name a split or give the lists")
        return out
    if not isinstance(name, str):
        raise ValueError(f"split must be a split name (a string) or null, got {name!r}")
    if any(out.get(k) for k in LISTS):
        raise ValueError(f"split {name!r} and inline train_scenes / val_scenes in one config: keep one. Base with lists + a split: --set train_scenes=[] --set "
                         f"val_scenes=[] --set split={name}; base with a split + a preset that brings lists (small_set): --set split=null")
    d = load(name, splits_dir)
    out.update(_split=name, train_scenes=d["train"], val_scenes=d["val"])
    return out


def list_hash(names):
    """12 hex digits of the set of names (the order of a list does not matter to the trainer)"""
    return hashlib.sha1("\n".join(sorted(names)).encode()).hexdigest()[:12]


def name_of(train, val, splits_dir=SPLITS):
    """the split whose lists are exactly these (as sets): its name; "official" for no lists (the whole official nuScenes split), else "inline" """
    if not train and not val:
        return "official"
    for f in sorted(os.listdir(splits_dir)) if os.path.isdir(splits_dir) else []:
        if f.endswith(".json"):
            d = load(f[:-5], splits_dir)
            if set(d["train"]) == set(train) and set(d["val"]) == set(val):
                return f[:-5]
    return "inline"


def _read(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _write(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")
    os.replace(path + ".tmp", path)


def _run_files(run_dir, splits_dir=SPLITS):
    """(config, gt) of a run folder: the config the trainer ran with and gt.json ({} when the run has none)"""
    cfg = _read(os.path.join(run_dir, "config.json"))
    if cfg is None:
        raise ValueError(f"{run_dir}: no readable config.json")
    return resolve(cfg, splits_dir), _read(os.path.join(run_dir, "gt.json")) or {}


def manifest(run_dir, card=None, splits_dir=SPLITS):
    """the minimal manifest of a run, from the files it wrote: config.json (the resolved config, so the lists) and gt.json; `card` = the run's record (its
    run.json) adds hypothesis / prediction / rule, else null"""
    cfg, gt = _run_files(run_dir, splits_dir)
    train, val = cfg.get("train_scenes") or [], cfg.get("val_scenes") or []
    rec = _read(card) if card else None
    return {"run": os.path.basename(os.path.normpath(run_dir)),
            "split": {"name": name_of(train, val, splits_dir), "train": {"n": len(train), "hash": list_hash(train)},
                      "val": {"n": len(val), "hash": list_hash(val)}},
            "gt": {"signature": gt.get("gt_signature"), "version": gt.get("gt_version")},
            "card": {k: rec.get(k) for k in ("hypothesis", "prediction", "rule")} if rec else None}


def write_split_json(run_dir, out_dir, frames=None, splits_dir=SPLITS):
    """OUT_DIR/split.json: the scene lists the run trained and validated on (from its config.json), the split name, the GT version and the official nuScenes
    split names; `frames` = the keys of the evaluation frames when the caller has them (the evaluation card holds their count and hash only), else null. A run
    folder without config.json (an older run that wrote none) gets nulls for the lists and the split and a `note`; a folder that does not exist is refused
    (ValueError). -> the path"""
    if not os.path.isdir(run_dir):
        raise ValueError(f"{run_dir}: no run folder")
    cfg = _read(os.path.join(run_dir, "config.json"))
    cfg = resolve(cfg, splits_dir) if cfg is not None else None      # a config that names its split (a run that only imported a network)
    gt = _read(os.path.join(run_dir, "gt.json")) or {}
    train, val = (cfg.get("train_scenes") or [], cfg.get("val_scenes") or []) if cfg is not None else (None, None)
    cfg = cfg or {}
    out = {"run": os.path.basename(os.path.normpath(run_dir)), "split": None if train is None else name_of(train, val, splits_dir),
           "official_split": {"train": cfg.get("train_split"), "val": cfg.get("val_split")},
           "gt": {"signature": gt.get("gt_signature"), "version": gt.get("gt_version")},
           "train": None if train is None else list(train), "val": None if val is None else list(val),
           "evaluation_frames": None if frames is None else list(frames),
           "note": "no config.json: scene lists unknown" if train is None else None}
    path = os.path.join(out_dir, "split.json")
    _write(path, out)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("resolve", help="stdin: a config (json) -> stdout: the config with the lists of its split")
    p = sub.add_parser("names", help="the scene names of a split (train, then val), one per line: the format of GtGenerator --scenes-file")
    p.add_argument("split")
    p = sub.add_parser("manifest", help="write RUN_DIR/manifest.json")
    p.add_argument("run_dir")
    p.add_argument("--card", help="the run's record (its run.json): adds hypothesis / prediction / rule")
    p = sub.add_parser("split-json", help="write OUT_DIR/split.json")
    p.add_argument("run_dir")
    p.add_argument("out_dir")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "resolve":
            json.dump(resolve(json.load(sys.stdin)), sys.stdout)
        elif a.cmd == "names":
            d = load(a.split)
            print("\n".join(d["train"] + d["val"]))
        elif a.cmd == "manifest":
            path = os.path.join(a.run_dir, "manifest.json")
            _write(path, manifest(a.run_dir, a.card))
            print(f"written {path}")
        else:
            print(f"written {write_split_json(a.run_dir, a.out_dir)}")
    except (ValueError, OSError) as e:
        print(f"splits: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
