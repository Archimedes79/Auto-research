"""H5AutoGt: the lane ground truth of a centre-line HDF5 file, in the form of the nuScenes lane GT of GtGenerator.

THE INTERFACE (all of it; README.md has the input layout, the setup and what is missing compared with the nuScenes GT):

    from H5AutoGt import Recording, convert

    rec = Recording("drive.h5", y="right")   # y: the side the file's +y points to ("right" or "left"); the file is read once and only read
    rec.frames                               # the frame indices
    graph = rec.graph(100)                   # the lane graph of one frame, as GtGenerator.load_lane gives it (rig lane_center)
    rec.token(100)                           # "drive-000100", the name it is stored under

    convert("drive.h5", "out", y="right")    # every frame -> a store that GtGenerator.load_lane(token, data="out") reads

On the command line: `python -m H5AutoGt info | convert | selftest` from the repository root (cli.py)."""
from H5AutoGt.store import Recording, convert

__all__ = ["Recording", "convert"]
