"""The HDF5 layout of the centre-line files. Only this module knows it: a file laid out differently needs a change here and nowhere else.

Tables are 2D datasets whose attribute "columns" names the columns ("a; b; c"); without the attribute the order below is taken. Used:
    data          frame_idx; line_idx; ...                                      which lines a frame has
    keypoints     line_idx; x; y; z                                             the points of a line in driving direction (metres, x forward)
    connections   frame_idx; line_idx_a; point_idx_a; line_idx_b; point_idx_b   point a of line a and point b of line b are the same place
    roi           x_min; x_max; y_min; y_max; ...                               the labelled area (optional, one row for the file)
point_idx counts the points of a line in the order of the table, from 0.

A `.npz` with the same tables (`<name>` and, where the columns have names, `<name>_columns`) is read too: for a machine without h5py and for the tests.
"""
import numpy as np

NEEDED = {"data": ("frame_idx", "line_idx"),
          "keypoints": ("line_idx", "x", "y"),
          "connections": ("frame_idx", "line_idx_a", "point_idx_a", "line_idx_b", "point_idx_b")}
ORDER = {"data": ("frame_idx", "line_idx"),
         "keypoints": ("line_idx", "x", "y", "z"),
         "connections": ("frame_idx", "line_idx_a", "point_idx_a", "line_idx_b", "point_idx_b"),
         "roi": ("x_min", "x_max", "y_min", "y_max")}


def _names(columns):
    """the column names of the attribute "columns" as a tuple of str; () when there is none"""
    if columns is None:
        return ()
    if isinstance(columns, bytes):
        columns = columns.decode()
    if isinstance(columns, str):
        columns = columns.split(";")
    return tuple((c.decode() if isinstance(c, bytes) else str(c)).strip() for c in np.asarray(columns).ravel())


def read_tables(path):
    """{table name: (array, column names or ())} of every 2D or 1D dataset at the top of an .h5 or .npz file"""
    if str(path).endswith(".npz"):
        with np.load(path) as z:
            return {k: (z[k], _names(z[k + "_columns"]) if k + "_columns" in z.files else ()) for k in z.files if not k.endswith("_columns")}
    try:
        import h5py
    except ImportError:
        raise ImportError("reading .h5 needs the package h5py, which this Python does not have (H5AutoGt/README.md, 'Setup')") from None
    with h5py.File(path, "r") as f:
        return {k: (d[()], _names(d.attrs.get("columns"))) for k, d in f.items() if isinstance(d, h5py.Dataset) and d.ndim in (1, 2)}


def _columns(tables, table, path):
    """the needed columns of a table, as one array each, in the order of NEEDED[table]"""
    if table not in tables:
        raise ValueError(f"{path}: no table {table!r}; it has {sorted(tables)}")
    values, names = tables[table]
    values = np.atleast_2d(values)
    names = names or ORDER[table]
    missing = [c for c in NEEDED[table] if c not in names]
    if missing:
        raise ValueError(f"{path}: table {table!r} has no column {missing}; its columns are {list(names)}")
    if values.shape[1] < max(names.index(c) for c in NEEDED[table]) + 1:
        raise ValueError(f"{path}: table {table!r} has {values.shape[1]} columns, too few for {list(names)}")
    out = [values[:, names.index(c)] for c in NEEDED[table]]
    if not all(np.isfinite(np.asarray(c, float)).all() for c in out):
        raise ValueError(f"{path}: table {table!r} has values that are not numbers in {list(NEEDED[table])}")
    return out


def _by_key(key, *rest):
    """{key: array (n, len(rest))} of the rows with that key, in their order in the table"""
    if not len(key):
        return {}
    order = np.argsort(key, kind="stable")
    key, table = key[order], np.stack(rest, 1)[order]
    values, start = np.unique(key, return_index=True)
    return {int(v): rows for v, rows in zip(values, np.split(table, start[1:]))}


class Recording:
    """one file, read into memory at once

    frames     the frame indices, ascending
    roi        (x_min, x_max, y_min, y_max) in the file's coordinates, or None
    """

    def __init__(self, path):
        tables = read_tables(path)
        frame, line = (c.astype(int) for c in _columns(tables, "data", path))
        key, x, y = _columns(tables, "keypoints", path)
        link = [c.astype(int) for c in _columns(tables, "connections", path)]
        self._lines = _by_key(frame, line)
        self._points = _by_key(key.astype(int), x.astype(float), y.astype(float))
        self._links = _by_key(*link)
        self.frames = sorted(self._lines)
        self.roi = self._read_roi(tables, path)

    @staticmethod
    def _read_roi(tables, path):
        if "roi" not in tables:
            return None
        values, names = tables["roi"]
        values = np.atleast_2d(values)
        names = names or ORDER["roi"]
        if any(c not in names or names.index(c) >= values.shape[1] for c in ORDER["roi"]):
            raise ValueError(f"{path}: table 'roi' needs the columns {list(ORDER['roi'])}, it has {values.shape[1]} columns named {list(names)}")
        if len(values) != 1:
            raise ValueError(f"{path}: table 'roi' has {len(values)} rows; one labelled area for the whole file is all this tool knows")
        row = tuple(float(values[0, names.index(c)]) for c in ORDER["roi"])
        if not (row[0] < row[1] and row[2] < row[3]):
            raise ValueError(f"{path}: table 'roi' is no area: {dict(zip(ORDER['roi'], row))}")
        return row

    def lines(self, frame):
        """{line index: (n, 2) points x, y in the file's coordinates} of a frame"""
        if frame not in self._lines:
            raise KeyError(f"no frame {frame} in the file (frames {self.frames[0]} .. {self.frames[-1]})")
        return {int(i): self._points.get(int(i), np.zeros((0, 2))) for i in self._lines[frame][:, 0]}

    def connections(self, frame):
        """pairs ((line, point), (line, point)) of a frame that are one place"""
        return [((int(a), int(i)), (int(b), int(j))) for a, i, b, j in self._links.get(frame, [])]


def describe(path):
    """one line per table of the file: name, shape, column names"""
    return [f"{name}: shape {values.shape}, {values.dtype}, columns {list(columns) if columns else 'unnamed'}" for name, (values, columns) in sorted(read_tables(path).items())]
