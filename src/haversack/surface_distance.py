"""The distance layer, measured to the surface itself rather than along the grid axes.

`ranked_build.distance_field` seeds each voxel beside a surface with its distance ALONG AN AXIS
and spreads from there, so every surface that is not grid-aligned reads too far: 0.13 voxel on
average for a 45 degree plane, 0.18 on the full diagonal, and the error travels outward because
the seeds are held. This module builds the surface as triangles and takes the nearest one.
The output is the same array: one byte a voxel, counting up from the truncation.

THE SURFACE. A grid cell with two winners among its corners is cut into the six tetrahedra around
its main diagonal. A vertex sits on an edge whose two ends have different winners, where the pair's
interpolated logits cross: along a grid edge, the same place `ranked_build._crossing_distance` puts
it. A cell with three or more is cut finer, through the centers of its faces, and there the interface
of each two structures is kept only where no other one leads (`_junctions`): near a triple line a
third structure often leads between two corners that it does not win. Every triangle parts exactly two
structures, and both measure to the same one.

WHAT IT COSTS A READER THAT RESEEDS. The ratio of the two distances across a grid edge finds the
crossing exactly only where the surface is flat. The axis seeds were partly the edge's own
crossings, so the old layer gave the ratio back even where the surface curves; this one reads 0.013
to 0.027 voxel off at the median, against 0.003 to 0.011. Logits are the better source.

A VOXEL MEASURES TO ITS OWN STRUCTURE'S BOUNDARY. Leaving a structure is the only way to reach
any other surface, so that boundary is the nearest one, and the rest need not be looked at.

WHAT LIES ACROSS IT comes with the distance (`distance_layers`): the winner on the far side of
that nearest point. The two together are the first level of a multiple-object distance field
(MGDM, Bogovic et al. 2013): signed distance for the structure a voxel is in and for the one it is
nearest to, so a surface has both of its sides. The runner-up in logits is not a substitute: on
three real scans it was another structure at 17 to 24 % of the band.

EXACT within the truncation: cells are visited in order of their distance from the voxel and a
voxel stops once no unvisited cell can hold anything nearer. Work follows the surface area. The grid
is done in tiles, a few at once, and a tile with much surface in it is halved, so memory beyond the
output grows with neither the grid nor the surface.
"""
from __future__ import annotations

import itertools
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

TILE = (16, 256, 256)       # voxels at a time, at most
CROWD = 1 << 16             # mixed cells at a time: a tile with more is halved
WORKERS = 8                 # tiles at once, at most; each holds its own triangles
CHUNK = 1 << 18             # point-triangle pairs evaluated at a time
CELLS = 1 << 12             # cells with three or more winners cut at a time
TIE = 1e-5                  # logits: what a gap stored as 0 counts for; the first step is 0.002

# corner c of a cell is (c >> 2 & 1, c >> 1 & 1, c & 1) in (z, y, x)
_CORNERS = np.array([(c >> 2 & 1, c >> 1 & 1, c & 1) for c in range(8)], np.int64)
# the six tetrahedra around the diagonal 0-7. Neighboring cells cut their shared face along the
# same diagonal, so the surface has no cracks
_TETS = np.array([(0, a, a | b, 7) for a in (1, 2, 4) for b in (1, 2, 4) if b != a], np.int64)


def _cases():
    """Per 4-bit mask of a tetrahedron's corners on one side: the ring of edges the surface crosses."""
    out = {}
    for mask in range(1, 15):
        one = [v for v in range(4) if mask >> v & 1]
        two = [v for v in range(4) if not mask >> v & 1]
        ring = [(a, b) for a in one for b in two]
        out[mask] = [ring[k] for k in (0, 1, 3, 2)] if len(ring) == 4 else ring
    return out


def _fine():
    """A cell cut through the centers of its faces: ``(24, 4)`` indices into `_NODES`."""
    out = []
    for axis in range(3):
        u, v = (1 << k for k in range(3) if k != axis)
        for side in (0, 1 << axis):
            loop = [side, side | u, side | u | v, side | v]
            out += [(8, 9 + 2 * axis + (side > 0), loop[k], loop[k - 1]) for k in range(4)]
    return np.array(out, np.int64)


_CASES = _cases()
# a cell's corners, its center and its faces' centers, each the mean of some corners
_NODES = np.concatenate([np.eye(8), np.full((1, 8), 1 / 8)]
                        + [np.array([[(c >> axis & 1) == side for c in range(8)]]) / 4
                           for axis in range(3) for side in (0, 1)])
_FINE = _fine()
_QUADS = [m for m, ring in _CASES.items() if len(ring) == 4]
_RINGS = np.array([(_CASES[m] + _CASES[m][:1])[:4] if m in _CASES else [(0, 0)] * 4 for m in range(16)])


def exact_distance_field(ranks, support, clip, spacing, truncation, levels=None):
    """``(Z, Y, X)`` uint8, the distance to the nearest surface in `distance_field`'s encoding:
    255 on the surface, 0 at or beyond ``truncation``, ``(1 - q / 255) * truncation`` between."""
    return distance_layers(ranks, support, clip, spacing, truncation, levels)[0]


def distance_layers(ranks, support, clip, spacing, truncation, levels=None):
    """``(distance, neighbor)``: `exact_distance_field`'s array, and beside it ``(Z, Y, X)`` in
    ``ranks``' dtype, the structure on the other side of the nearest surface as class + 1. It is 0
    exactly where the distance byte is."""
    from .ranked_build import DISTANCE_MAX, _lut

    ranks, support = np.asarray(ranks), np.asarray(support)
    h = np.asarray([float(v) for v in spacing], np.float32)
    lut = _lut(levels, clip)
    shape = ranks.shape[1:]
    out, across = np.zeros(shape, np.uint8), np.zeros(shape, ranks.dtype)
    if 1 in shape:
        # one sample thick: the field goes on unchanged across it, so a second copy says the same
        twice = [1 + (n == 1) for n in shape]
        got = distance_layers(np.tile(ranks, [1] + twice), np.tile(support, [1] + twice), clip,
                                   spacing, truncation, levels)
        return tuple(a[tuple(slice(0, n) for n in shape)] for a in got)
    reach = np.ceil(truncation / h).astype(int)

    def one(own):
        halo = tuple(slice(max(o.start - r, 0), min(o.stop + r, n)) for o, r, n in zip(own, reach, shape))
        cells = _mixed_cells(ranks[0][halo])
        crowd = np.count_nonzero(cells)
        if not crowd:
            return
        size = [o.stop - o.start for o in own]
        k = int(np.argmax(size))
        if crowd > CROWD and size[k] >= 16:
            half = own[k].start + size[k] // 2
            for part in (slice(own[k].start, half), slice(half, own[k].stop)):
                one(own[:k] + (part,) + own[k + 1:])
            return
        d, other = _tile(ranks[(slice(None),) + halo], support[(slice(None),) + halo], cells,
                         tuple(slice(o.start - a.start, o.stop - a.start) for o, a in zip(own, halo)),
                         h, float(truncation), reach, clip, lut)
        q = np.rint((1.0 - d / truncation) * DISTANCE_MAX)
        out[own] = np.where(d < truncation, np.clip(q, 0, DISTANCE_MAX), 0)
        across[own] = np.where(out[own] > 0, other, 0)

    # threads, because numpy lets go of the interpreter in every loop that costs anything here.
    # No tile writes what another reads, so the bytes do not depend on how many there are
    with ThreadPoolExecutor(min(WORKERS, os.cpu_count() or 1)) as pool:
        list(pool.map(one, itertools.product(*[[slice(a, min(a + t, n)) for a in range(0, n, t)]
                                               for n, t in zip(shape, TILE)])))
    return out, across


def _tile(ranks, support, cells, own, h, T, reach, clip, lut):
    """Distances in mm for the voxels ``own`` of this piece, ``T`` where nothing is nearer, and the
    winner across the nearest surface, 0 there. ``cells`` is `_mixed_cells` of it, not empty."""
    win = ranks[0]
    keys, start, tris, which, outer = _surface(ranks, support, cells, h, clip, lut)
    low = np.minimum.reduceat(tris.min(1)[which], start[:-1])
    high = np.maximum.reduceat(tris.max(1)[which], start[:-1])
    n_class = int(win.max()) + 1

    # cells by how near they can come to the voxel at their offset's origin
    grid = np.stack(np.meshgrid(*[np.arange(-r - 1, r + 1) for r in reach], indexing="ij"), -1)
    grid = grid.reshape(-1, 3)
    near = np.sqrt(((np.maximum(np.maximum(grid, -grid - 1), 0) * h) ** 2).sum(1))
    order = np.argsort(near, kind="stable")
    grid, near = grid[order[near[order] < T]], near[order[near[order] < T]]

    band = _reachable(cells, win.shape, reach)
    p = np.array(np.nonzero(band[own])) + np.array([[o.start] for o in own])
    best, across = np.full(p.shape[1], np.float32(T)), np.zeros(p.shape[1], win.dtype)
    # cells padded by what an offset can overrun, so a voxel's cells are found by one index
    pad = [(int(r) + 1, int(r) + 1) for r in reach]
    mixed = np.pad(cells, pad)
    stride = np.array([mixed.shape[1] * mixed.shape[2], mixed.shape[2], 1])
    flat = ((p + (reach + 1)[:, None]) * stride[:, None]).sum(0)
    mixed = mixed.ravel()
    cz, cy, cx = cells.shape
    label = win[p[0], p[1], p[2]].astype(np.int64)
    alive = np.arange(p.shape[1])
    seen = -1.0
    for o, floor in zip(grid, near):
        if floor > seen:                        # a new ring: drop the voxels it cannot improve
            alive = alive[best[alive] > floor]
            seen = floor
        at = alive[mixed[flat[alive] + int((o * stride).sum())]]
        if not at.size:
            continue
        c = p[:, at] + o[:, None]
        key = ((c[0] * cy + c[1]) * cx + c[2]) * n_class + label[at]
        i = np.searchsorted(keys, key)
        i[i == len(keys)] = 0
        hit = keys[i] == key                    # the voxel's own structure has a face in the cell
        at, i = at[hit], i[hit]
        if at.size:
            pts = (-o * h).astype(np.float32)   # the voxel, from the cell's own corner
            gap = np.maximum(np.maximum(low[i] - pts, pts - high[i]), 0)
            hit = (gap * gap).sum(1) < best[at] ** 2            # its box could hold a nearer point
            at, i = at[hit], i[hit]
        if at.size:
            _nearest(best, across, at, pts, start[i], start[i + 1], tris, which, outer)
    d, other = np.full(band[own].shape, np.float32(T)), np.zeros(band[own].shape, win.dtype)
    to = tuple(a - o.start for a, o in zip(p, own))
    d[to], other[to] = best, across
    return d, other


def _mixed_cells(win):
    """``(Z-1, Y-1, X-1)`` bool: the cell's eight corners do not all have one winner."""
    first = win[:-1, :-1, :-1]
    out = np.zeros(first.shape, bool)
    for dz, dy, dx in _CORNERS[1:]:
        out |= win[dz:dz + first.shape[0], dy:dy + first.shape[1], dx:dx + first.shape[2]] != first
    return out


def _reachable(cells, shape, reach):
    """Voxels within ``reach`` samples of a corner of a mixed cell."""
    b = np.zeros(shape, bool)
    b[:-1, :-1, :-1] = cells
    for axis, r in enumerate(reach):
        b = np.moveaxis(b, axis, 0).copy()
        src = b.copy()
        for k in range(1, int(r) + 2):          # r samples past the far corner, one cell on
            b[k:] |= src[:-k]
        for k in range(1, int(r) + 1):
            b[:-k] |= src[k:]
        b = np.moveaxis(b, 0, axis)
    return b


def _surface(ranks, support, cells, h, clip, lut):
    """The triangles of every mixed cell, and which of them bound each structure in it.

    Returns ``(keys, start, tris, which, outer)``: the sorted ``cell * classes + class`` of each piece,
    its triangles ``tris[which[start[i]:start[i + 1]]]``, ``(n, 3, 3)`` mm from the cell's first
    corner, and the winner on the far side of each, ``outer[start[i]:start[i + 1]]``.
    """
    win = ranks[0]
    Z, Y, X = win.shape
    flat = win.ravel()
    step = _CORNERS @ np.array([Y * X, X, 1])
    cz, cy, cx = np.nonzero(cells)
    base = (cz * Y + cy) * X + cx
    number = ((cz * (Y - 1) + cy) * (X - 1) + cx) * (int(win.max()) + 1)
    corner = flat[base[:, None] + step]
    rk, su = ranks.reshape(len(ranks), -1), support.reshape(len(support), -1)
    cross = _crossings(rk, su, win, step, clip, lut)
    size = _CORNERS * h                                                 # the cell's corners, mm

    order = np.sort(corner, 1)
    many = 1 + (order[:, 1:] != order[:, :-1]).sum(1)                   # winners in the cell
    tris, key, outer = [], [], []

    def add(rows, ring, la, lb):
        """The fan of a ring of points ``(n, k, 3)``, between structures ``la`` and ``lb``."""
        for k in range(1, ring.shape[1] - 1):
            tris.append(ring[:, [0, k, k + 1]].astype(np.float32))
            key.append((number[rows] + la, number[rows] + lb))
            outer.append((lb, la))

    pair = np.nonzero(many == 2)[0]
    one = corner[pair] == corner[pair, :1]
    for tet in _TETS:
        mask = one[:, tet] @ np.array([1, 2, 4, 8])
        for m, edges in _CASES.items():
            rows = pair[mask == m]
            if not rows.size:
                continue
            ring = []
            for i, j in edges:
                a, b = sorted((tet[i], tet[j]))
                t = cross[a ^ b][base[rows] + step[a]]
                ring.append(size[a] + t[:, None] * (size[b] - size[a]))
            add(rows, np.stack(ring, 1), corner[rows, tet[edges[0][0]]], corner[rows, tet[edges[0][1]]])
    for n in range(3, 9):
        all_n = np.nonzero(many == n)[0]
        for i in range(0, all_n.size, CELLS):
            rows = all_n[i:i + CELLS]
            _junctions(rk, su, base[rows], order[rows], n, step, size, clip, lut,
                       lambda at, *piece, rows=rows: add(rows[at], *piece))
    n = sum(len(t) for t in tris)
    key = np.concatenate([k[side] for side in (0, 1) for k in key])     # each triangle, from both sides
    outer = np.concatenate([o[side] for side in (0, 1) for o in outer])
    order = np.argsort(key, kind="stable")
    key = key[order]
    first = np.nonzero(np.concatenate([[True], key[1:] != key[:-1]]))[0]
    return key[first], np.append(first, len(key)), np.concatenate(tris), order % n, outer[order]


def _crossings(rk, su, win, step, clip, lut):
    """For each of a cell's seven edge directions, how far along the edge from each voxel the logits
    of its two ends' winners cross; unset where the winner is the same.

    Along a grid edge the interpolated logits are linear and the ends decide. Along a diagonal
    they are not: the midpoint of a face is the mean of its four corners, of the cell its
    eight. So a diagonal takes the parabola through its ends and that midpoint, which is
    exact on a face. Read off the ends alone, the average error on two 3 mm scans doubled."""
    from .ranked_build import _deficit_at

    flat = win.ravel()
    out = [None]
    for d in range(1, 8):
        near = tuple(slice(0, n - k) for n, k in zip(win.shape, _CORNERS[d]))
        at = np.nonzero(win[near] != win[tuple(slice(k, None) for k in _CORNERS[d])])
        at = (at[0] * win.shape[1] + at[1]) * win.shape[2] + at[2]
        p, q = flat[at], flat[at + step[d]]

        def lead(corner):
            """logit p - logit q there; the stored gaps' common reference cancels"""
            i = at + step[corner]
            r, s = rk[:, i], su[:, i]
            return _deficit_at(r, s, q, clip, lut) - _deficit_at(r, s, p, clip, lut)

        # a gap stored as 0 was not one: the encoder saw which end is whose. Left at 0 it would put
        # the surface on the voxel, wherever along a diagonal the parabola crosses
        f0, f1 = np.maximum(lead(0), TIE), np.minimum(lead(d), -TIE)
        t = f0 / (f0 - f1)
        if d & (d - 1):                                                 # more than one axis changes
            between = [c for c in range(1, d) if c & ~d == 0]
            mid = (f0 + f1 + sum(lead(c) for c in between)) / (2 + len(between))
            # f0 + b t + c t^2 through (0, f0), (1/2, mid), (1, f1): one root in [0, 1], in the form
            # that keeps its digits when c is near zero
            b, c = 4 * mid - 3 * f0 - f1, 2 * (f0 + f1) - 4 * mid
            t = np.clip(2 * f0 / (np.sqrt(np.maximum(b * b - 4 * c * f0, 0)) - b), 0, 1)
        along = np.empty(win.size, np.float32)
        along[at] = t
        out.append(along)
    return out


def _junctions(rk, su, base, order, n, step, size, clip, lut, add):
    """The interfaces inside cells with ``n`` winners, three or more, from all their logits.

    In each small tetrahedron the logits are linear, so where two are equal is a flat piece, and
    clipping it by every other structure's lead leaves the part that is a surface. The nodes that are
    not corners take the mean of theirs, which is what interpolation gives there."""
    from .ranked_build import _deficit_at

    fresh = np.concatenate([np.ones((len(order), 1), bool), order[:, 1:] != order[:, :-1]], 1)
    who = order[fresh].reshape(-1, n)                                   # the cell's structures
    lead = np.empty((len(base), 8, n), np.float32)                      # logits, less each corner's best
    for c in range(8):
        r, s = rk[:, base + step[c]], su[:, base + step[c]]
        for k in range(n):
            lead[:, c, k] = -_deficit_at(r, s, who[:, k], clip, lut)
    place = (_NODES @ size).astype(np.float32)
    node = np.einsum("nc,bck->bnk", _NODES.astype(np.float32), lead)
    # every (cell, small tetrahedron, pair of structures) whose two change places inside it, at once
    a, b = np.array(list(itertools.combinations(range(n), 2))).T
    ahead = node[:, :, a] >= node[:, :, b]
    mask = sum(ahead[:, _FINE[:, v]].astype(np.int8) << v for v in range(4))
    cell, tet, pair = np.nonzero((mask > 0) & (mask < 15))
    mask, a, b = mask[cell, tet, pair], a[pair], b[pair]
    ends = _FINE[tet[:, None, None], _RINGS[mask]]                      # (rows, 4 points, 2 ends)
    at = node[cell[:, None, None], ends]                                # their logits
    row = np.arange(len(cell))
    f = at[row[:, None, None], np.arange(4)[:, None], np.arange(2), a[:, None, None]] \
        - at[row[:, None, None], np.arange(4)[:, None], np.arange(2), b[:, None, None]]
    t = (f[..., 0] / (f[..., 0] - f[..., 1]))[..., None]
    ring = np.concatenate([place[ends[:, :, 0]] * (1 - t) + place[ends[:, :, 1]] * t,
                           at[:, :, 0] * (1 - t) + at[:, :, 1] * t], 2)
    count = np.where(np.isin(mask, _QUADS), 4, 3)
    # a rival that leads nowhere on a ring cuts nothing, and most lead nowhere
    for k in range(n):
        f = ring[:, :, 3 + k] - ring[np.arange(len(ring)), :, 3 + a]
        f[(a == k) | (b == k)] = 0
        cut = np.nonzero(((f > 0) & (np.arange(ring.shape[1]) < count[:, None])).any(1))[0]
        if not cut.size:
            continue
        got, had = _clip(ring[cut], count[cut], -f[cut])
        if got.shape[1] > ring.shape[1]:
            ring = np.pad(ring, ((0, 0), (0, got.shape[1] - ring.shape[1]), (0, 0)))
        ring[cut, :got.shape[1]], count[cut] = got, had
        live = count >= 3
        ring, count, cell, a, b = ring[live], count[live], cell[live], a[live], b[live]
    for sides in np.unique(count):
        x = np.nonzero(count == sides)[0]
        add(cell[x], ring[x, :sides, :3], who[cell[x], a[x]], who[cell[x], b[x]])


def _clip(ring, count, f):
    """Convex rings, ``count`` points of each row in use, cut to where ``f`` is not negative."""
    V = ring.shape[1]
    used = np.arange(V) < count[:, None]
    after = np.where(np.arange(V) + 1 < count[:, None], np.arange(V) + 1, 0)
    row = np.arange(len(ring))[:, None]
    g = f[row, after]
    keep, cuts = used & (f >= 0), used & ((f >= 0) != (g >= 0))
    t = np.divide(f, f - g, out=np.zeros_like(f), where=cuts)
    cross = ring + t[:, :, None] * (ring[row, after] - ring)
    both = np.stack([ring, cross], 2).reshape(len(ring), 2 * V, -1)     # each point, then its crossing
    have = np.stack([keep, cuts], 2).reshape(len(ring), 2 * V)
    count = have.sum(1)
    order = np.argsort(~have, 1, kind="stable")[:, :int(count.max())]
    return np.take_along_axis(both, order[:, :, None], 1), count


def _nearest(best, across, at, point, first, last, tris, which, outer):
    """Lower ``best[at]`` to the distance from ``point`` to the nearest of each one's triangles,
    and where that lowers it, set ``across[at]`` to the winner across that triangle."""
    n = last - first
    ends = np.cumsum(n)
    i = 0
    while i < at.size:
        done = ends[i - 1] if i else 0
        j = max(int(np.searchsorted(ends, done + CHUNK, side="right")), i + 1)
        count = n[i:j]
        where = np.repeat(np.arange(i, j), count)
        begin = np.concatenate([[0], np.cumsum(count)[:-1]])
        t = np.arange(where.size) - np.repeat(begin - first[i:j], count)
        d2 = _point_triangle2(point, tris[which[t]])
        low = np.minimum.reduceat(d2, begin)
        d = np.sqrt(low)
        won = d < best[at[i:j]]                             # a voxel is here once per call
        best[at[i:j][won]] = d[won]
        # of structures equally near, the lowest: a rule no order of the triangles can change
        far = np.where(d2 == np.repeat(low, count), outer[t], np.iinfo(outer.dtype).max)
        across[at[i:j][won]] = np.minimum.reduceat(far, begin)[won]
        i = j


def _point_triangle2(p, tri):
    """Squared distance from one point to each triangle, ``(n, 3, 3)``; degenerate ones included."""
    a, b, c = (tri[:, k] - p for k in range(3))
    ab, bc, ca = b - a, c - b, a - c
    dot = lambda u, v: u[:, 0] * v[:, 0] + u[:, 1] * v[:, 1] + u[:, 2] * v[:, 2]  # noqa: E731

    def edge(u, e):
        """To the segment from ``u`` along ``e``."""
        ee = dot(e, e)
        s = np.clip(np.divide(-dot(u, e), ee, out=np.zeros_like(ee), where=ee > 0), 0.0, 1.0)
        w = u + s[:, None] * e
        return dot(w, w)

    d = np.minimum(np.minimum(edge(a, ab), edge(b, bc)), edge(c, ca))
    nrm = np.stack([ab[:, 1] * bc[:, 2] - ab[:, 2] * bc[:, 1],
                    ab[:, 2] * bc[:, 0] - ab[:, 0] * bc[:, 2],
                    ab[:, 0] * bc[:, 1] - ab[:, 1] * bc[:, 0]], 1)

    def side(u, e):
        """The sign of the point against the edge's plane, positive on the triangle's side."""
        return (nrm[:, 0] * (e[:, 2] * u[:, 1] - e[:, 1] * u[:, 2])
                + nrm[:, 1] * (e[:, 0] * u[:, 2] - e[:, 2] * u[:, 0])
                + nrm[:, 2] * (e[:, 1] * u[:, 0] - e[:, 0] * u[:, 1]))

    over = (side(a, ab) >= 0) & (side(b, bc) >= 0) & (side(c, ca) >= 0)
    nn = dot(nrm, nrm)
    off = dot(a, nrm)
    # a sliver's normal is rounding, and its edges say the same to a hundred-thousandth of their length
    real = nn > 1e-9 * dot(ab, ab) * dot(bc, bc)
    plane = np.divide(off * off, nn, out=np.full_like(nn, np.inf), where=real & (nn > 0))
    return np.where(over, np.minimum(plane, d), d)
