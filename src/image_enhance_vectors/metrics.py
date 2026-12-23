"""Edge scoring (docs/PLAN.md, section 6).

Coordinates follow synth.py: (x, y), pixel (i, j) centred at (j + 0.5, i + 0.5).

- **Step edges.** Both the output map and the truth are thinned to minimal 8-connected lines; then predicted edge
  pixels are matched one-to-one to truth edge pixels within a tolerance of d px
  (maximum bipartite matching), so a 3-px-wide response to a 1-px edge earns one match, not three. Precision is
  matches / predicted pixels, recall matches / truth pixels. Scores are returned as counts, so a dataset is scored by
  summing counts over images before dividing (a single threshold for the whole set, as the F-measure at the
  dev-optimal threshold needs).
- **Don't-care.** Truth below a minimum contrast is not required, and a predicted pixel left unmatched near it is
  not counted as a false positive; likewise near cable centrelines, which are scored separately by recall along the
  centreline (`line_detections`). A border band is left out on both sides: the frame's own edge is not a scene edge.
- **Localization.** Distance from sub-pixel output points to the true edge, measured along the truth's normal.
- `match` on two pixel sets is also the fidelity score on real images, against a full-resolution reference map.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from skimage.morphology import thin

from .synth import Truth


@dataclass(frozen=True)
class Counts:
    matched: int
    n_pred: int
    n_truth: int
    inside: int = 0  # unmatched output pixels excused as lying inside an object (surface texture); not in n_pred

    def __add__(self, other: "Counts") -> "Counts":
        return Counts(self.matched + other.matched, self.n_pred + other.n_pred, self.n_truth + other.n_truth,
                      self.inside + other.inside)

    @property
    def precision(self) -> float:
        return self.matched / self.n_pred if self.n_pred else 1.0

    @property
    def recall(self) -> float:
        return self.matched / self.n_truth if self.n_truth else 1.0

    @property
    def f(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r > 0 else 0.0


def mask_to_xy(mask: np.ndarray) -> np.ndarray:
    """Centres of the nonzero pixels of a mask, (N, 2) float64."""
    i, j = np.nonzero(mask)
    return np.column_stack([j + 0.5, i + 0.5]).astype(np.float64)


def points_to_pixels(xy: np.ndarray, value: np.ndarray, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """The pixels that contain the points (their centres), each with the largest `value` among its points."""
    if not len(xy):
        return np.zeros((0, 2)), np.zeros(0)
    ix, iy = np.floor(xy[:, 0]).astype(np.int64), np.floor(xy[:, 1]).astype(np.int64)
    ok = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
    lin = iy[ok] * width + ix[ok]
    uniq, inv = np.unique(lin, return_inverse=True)
    vmax = np.full(len(uniq), -np.inf)
    np.maximum.at(vmax, inv, np.asarray(value, np.float64)[ok])
    return np.column_stack([uniq % width + 0.5, uniq // width + 0.5]), vmax


def _inside_border(xy: np.ndarray, width: int, height: int, border: float) -> np.ndarray:
    return ((xy[:, 0] >= border) & (xy[:, 0] < width - border) &
            (xy[:, 1] >= border) & (xy[:, 1] < height - border))


def max_bipartite_matching(adj: list[list[int]], n_right: int) -> list[int]:
    """Maximum-cardinality matching of a bipartite graph by Hopcroft-Karp: adj[u] lists the right nodes of left
    node u. Returns, per left node, its matched right node or -1.

    Written here instead of scipy.sparse.csgraph.maximum_bipartite_matching, which (scipy 1.18.1) never returned on
    a 6235 x 5559 graph with 16344 edges from this scoring (dev scene s0000024), while the same graph transposed
    returned at once. Checked against a vertex cover of equal size (Koenig) in tests/test_metrics.py.
    """
    n_left = len(adj)
    match_l = [-1] * n_left
    match_r = [-1] * n_right
    for u in range(n_left):  # greedy start: most nodes of a geometric graph are matched here
        for v in adj[u]:
            if match_r[v] == -1:
                match_l[u], match_r[v] = v, u
                break
    while True:
        # BFS: layers of left nodes from the free ones, alternating unmatched and matched edges
        dist = [-1] * n_left
        queue = [u for u in range(n_left) if match_l[u] == -1]
        for u in queue:
            dist[u] = 0
        found = False
        qi = 0
        while qi < len(queue):
            u = queue[qi]
            qi += 1
            for v in adj[u]:
                w = match_r[v]
                if w == -1:
                    found = True
                elif dist[w] == -1:
                    dist[w] = dist[u] + 1
                    queue.append(w)
        if not found:
            return match_l
        # DFS along the layers from each free left node, iteratively; augment at the first free right node
        ptr = [0] * n_left
        for s in range(n_left):
            if match_l[s] != -1:
                continue
            stack, chosen = [s], []
            while stack:
                u = stack[-1]
                nbrs = adj[u]
                advanced = False
                while ptr[u] < len(nbrs):
                    v = nbrs[ptr[u]]
                    ptr[u] += 1
                    w = match_r[v]
                    if w == -1:
                        chosen.append(v)
                        for uu, vv in zip(stack, chosen):  # flip the path
                            match_l[uu], match_r[vv] = vv, uu
                        stack = []
                        advanced = True
                        break
                    if dist[w] == dist[u] + 1:
                        chosen.append(v)
                        stack.append(w)
                        advanced = True
                        break
                if not advanced:
                    dist[u] = -1  # dead end for this phase
                    stack.pop()
                    if chosen:
                        chosen.pop()


def match(pred: np.ndarray, truth: np.ndarray, d: float) -> np.ndarray:
    """Maximum one-to-one matching of predicted to truth points within distance d. Returns, per predicted point,
    whether it is matched."""
    if not len(pred) or not len(truth):
        return np.zeros(len(pred), bool)
    adj = cKDTree(pred).query_ball_tree(cKDTree(truth), r=d + 1e-9)
    return np.array(max_bipartite_matching(adj, len(truth))) >= 0


def match_counts(pred: np.ndarray, truth: np.ndarray, d: float) -> Counts:
    """Counts for two point sets (pixel centres), e.g. an output map against a full-resolution reference map."""
    return Counts(int(match(pred, truth, d).sum()), len(pred), len(truth))


def _near(points: np.ndarray, targets: np.ndarray, radius: np.ndarray | float) -> np.ndarray:
    """Whether each point lies within `radius` of some target (radius per target, or one for all)."""
    if not len(points) or not len(targets):
        return np.zeros(len(points), bool)
    radius = np.broadcast_to(np.asarray(radius, np.float64), (len(targets),))
    near = np.zeros(len(points), bool)
    tree = cKDTree(points)
    for r in np.unique(radius):
        hits = tree.query_ball_point(targets[radius == r], r=r + 1e-9)
        idx = [i for h in hits for i in h]
        near[np.asarray(idx, np.int64)] = True
    return near


def score_steps(pred_mask: np.ndarray, truth: Truth, *, d: float, min_contrast: float, contrast: str = "water",
                border: float = 4.0, dont_care_xy: np.ndarray | None = None,
                dont_care_r: np.ndarray | None = None, interior: np.ndarray | None = None) -> Counts:
    """Step-edge counts of a full-resolution binary edge map against the synthetic truth.

    dont_care_xy / dont_care_r: extra discs (e.g. marine snow) where truth is not required (truth pixels within
    r + 1 px) and an unmatched output edge within r + d px is not counted as false.

    interior: a mask of the pixels inside objects. Objects carry surface texture, which the picture contains and
    the truth does not list. An unmatched output pixel there that is not excused otherwise, and is farther than d
    from every required truth pixel, is not counted as false but in `Counts.inside`. An unmatched pixel within d
    of required truth (a doubled edge) stays false."""
    if pred_mask.shape != (truth.height, truth.width):
        raise ValueError(f"edge map is {pred_mask.shape[::-1]}, truth is {(truth.width, truth.height)}")
    w, h = truth.width, truth.height
    pred = mask_to_xy(thin(pred_mask))
    pred = pred[_inside_border(pred, w, h, border)]
    tpx, tc = points_to_pixels(truth.step_xy, truth.step_contrast(contrast), w, h)
    # Truth as minimal 8-connected lines, like the thinned output: counting every pixel an edge touches (a
    # 4-connected staircase) against thin output put an angle-dependent ceiling on recall (0.82 at 15 degrees).
    # Thinning does not depend on the scoring parameters, so it is kept on the truth object.
    cache = truth.__dict__.setdefault("_thin_cache", {})
    if "kept" not in cache:
        tmask = np.zeros((h, w), bool)
        ti, tj = (tpx[:, 1] - 0.5).astype(np.int64), (tpx[:, 0] - 0.5).astype(np.int64)
        tmask[ti, tj] = True
        cache["kept"] = thin(tmask)[ti, tj]
    tpx, tc = tpx[cache["kept"]], tc[cache["kept"]]
    inside = _inside_border(tpx, w, h, border)
    faint = tc < min_contrast
    has_discs = dont_care_xy is not None and dont_care_r is not None and len(dont_care_xy) > 0
    under_disc = _near(tpx, dont_care_xy, dont_care_r + 1.0) if has_discs else np.zeros(len(tpx), bool)
    valid = tpx[inside & ~faint & ~under_disc]
    # Faint truth anywhere, and truth under a disc, excuse a nearby output edge. Strong truth in the border band
    # does not (the M1 rule; kept so that M1's counts stand).
    dont_care = tpx[faint | under_disc]
    matched = match(pred, valid, d)
    loose = pred[~matched]
    dropped = _near(loose, dont_care, d) | _near(loose, truth.line_xy.astype(np.float64), truth.line_width / 2 + d)
    if has_discs:
        dropped |= _near(loose, dont_care_xy, dont_care_r + d)
    inside = 0
    if interior is not None:
        if interior.shape != (h, w):
            raise ValueError(f"interior mask is {interior.shape[::-1]}, truth is {(w, h)}")
        tex = ~dropped & interior[(loose[:, 1] - 0.5).astype(np.int64), (loose[:, 0] - 0.5).astype(np.int64)]
        tex &= ~_near(loose, valid, d)
        inside = int(tex.sum())
        dropped |= tex
    return Counts(int(matched.sum()), len(pred) - int(dropped.sum()), len(valid), inside)


@dataclass(frozen=True)
class LineDetections:
    """Per cable-centreline sample inside the border: whether an output edge lies within width/2 + d of it."""
    detected: np.ndarray
    width: np.ndarray
    contrast: np.ndarray

    def recall(self, width: float | None = None, min_contrast: float = 0.0) -> float:
        sel = self.contrast >= min_contrast
        if width is not None:
            sel &= self.width == width
        return float(self.detected[sel].mean()) if sel.any() else float("nan")


def line_detections(pred_mask: np.ndarray, truth: Truth, *, d: float, contrast: str = "water",
                    border: float = 4.0) -> LineDetections:
    w, h = truth.width, truth.height
    xy = truth.line_xy.astype(np.float64)
    keep = _inside_border(xy, w, h, border)
    xy, width, con = xy[keep], truth.line_width[keep], truth.line_contrast(contrast)[keep]
    pred = mask_to_xy(pred_mask)
    if not len(pred) or not len(xy):
        return LineDetections(np.zeros(len(xy), bool), width, con)
    dist, _ = cKDTree(pred).query(xy, k=1)
    return LineDetections(dist <= width / 2 + d + 1e-9, width, con)


def localization(points: np.ndarray, truth: Truth, *, d: float, min_contrast: float = 0.0,
                 contrast: str = "water") -> np.ndarray:
    """Distance (px) from each sub-pixel output point within d of a truth step edge to that edge, measured along the
    nearest truth sample's normal. Points farther than d are left out (they are detection errors, not localization)."""
    sel = truth.step_contrast(contrast) >= min_contrast
    sxy, sn = truth.step_xy[sel].astype(np.float64), truth.step_normal[sel].astype(np.float64)
    if not len(points) or not len(sxy):
        return np.zeros(0)
    dist, idx = cKDTree(sxy).query(points, k=1, distance_upper_bound=d + 1.0)
    ok = np.isfinite(dist)
    p, s, n = points[ok], sxy[idx[ok]], sn[idx[ok]]
    along_normal = np.abs(np.einsum("ij,ij->i", p - s, n))
    return along_normal[along_normal <= d]
