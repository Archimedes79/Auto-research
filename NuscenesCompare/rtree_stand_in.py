"""A stand-in for the two calls CGNet's matching makes of the package `rtree` (`index.Index()`, `insert(id, box)`, `intersection(box)`), for a machine where
that package is not installed (`Benchmark(stand_in=True)`, `--stand-in`). It answers a query with every inserted box that meets the query box, borders included, as rtree
does, in the order of the ids. rtree's own order is that of its tree: their matching sorts the pairs by distance with a stable sort, so where one node is
exactly as far from two others the pair taken can differ. Numbers made with this file are marked by the kit and are not the protocol's."""
import numpy as np


class Index:
    def __init__(self):
        self.ids, self.boxes, self.arr = [], [], None

    def insert(self, i, box):
        self.ids.append(i)
        self.boxes.append(box)
        self.arr = None

    def intersection(self, q):
        if not self.ids:
            return iter(())
        if self.arr is None:
            self.arr = np.asarray(self.boxes, float).reshape(-1, 4)
        a = self.arr
        hit = (a[:, 0] <= q[2]) & (a[:, 2] >= q[0]) & (a[:, 1] <= q[3]) & (a[:, 3] >= q[1])
        return iter([self.ids[k] for k in np.flatnonzero(hit)])


class index:                                                                         # `rtree.index.Index()` in their file
    Index = Index
