"""The distance layer, measured to the surface itself rather than along the grid axes.

`ranked_build.distance_field` seeds each voxel beside a surface with its distance ALONG AN AXIS
and spreads from there, so every surface that is not grid-aligned reads too far: 0.13 voxel on
average for a 45 degree plane, 0.18 on the full diagonal, and the error travels outward because
the seeds are held. This module builds the surface as triangles and takes the nearest one.
The output is the same array: one byte a voxel, counting up from the truncation.

THE SURFACE. Every grid cell whose corners have more than one winner is cut into the six
tetrahedra around its main diagonal, and each structure present gets the boundary of its own
part. A vertex sits on an edge whose two ends have different winners, where THAT PAIR's interpolated
logits cross: along a grid edge, the same place `ranked_build._crossing_distance` puts it. The two
structures at a face therefore share its triangles exactly.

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
voxel stops once no unvisited cell can hold anything nearer. Work follows the surface area, and
slabs of slices bound the memory.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

SLAB = 16                   # slices of voxels at a time
WORKERS = 8                 # slabs at once, at most; each holds its own triangles
CHUNK = 1 << 18             # point-triangle pairs evaluated at a time

# corner c of a cell is (c >> 2 & 1, c >> 1 & 1, c & 1) in (z, y, x)
_CORNERS = np.array([(c >> 2 & 1, c >> 1 & 1, c & 1) for c in range(8)], np.int64)
# the six tetrahedra around the diagonal 0-7. Neighboring cells cut their shared face along the
# same diagonal, so the surface has no cracks
_TETS = np.array([(0, a, a | b, 7) for a in (1, 2, 4) for b in (1, 2, 4) if b != a], np.int64)


def _cases():
    """Per 4-bit inside mask of a tetrahedron: its triangles, each three (inside, outside) edges."""
    out = {}
    for mask in range(1, 15):
        ins = [v for v in range(4) if mask >> v & 1]
        outs = [v for v in range(4) if not mask >> v & 1]
        if len(ins) == 1:
            out[mask] = [[(ins[0], o) for o in outs]]
        elif len(outs) == 1:
            out[mask] = [[(i, outs[0]) for i in ins]]
        else:
            (a, b), (c, d) = ins, outs                      # the quad ac, ad, bd, bc
            out[mask] = [[(a, c), (a, d), (b, d)], [(a, c), (b, d), (b, c)]]
    return out


_CASES = _cases()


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

    def one(z0):
        z1 = min(z0 + SLAB, shape[0])
        lo, hi = max(z0 - reach[0], 0), min(z1 + reach[0], shape[0])
        d, other = _slab(ranks[:, lo:hi], support[:, lo:hi], z0 - lo, z1 - lo, h, float(truncation),
                         reach, clip, lut)
        q = np.rint((1.0 - d / truncation) * DISTANCE_MAX)
        out[z0:z1] = np.where(d < truncation, np.clip(q, 0, DISTANCE_MAX), 0)
        across[z0:z1] = np.where(out[z0:z1] > 0, other, 0)

    # threads, because numpy lets go of the interpreter in every loop that costs anything here.
    # No slab writes what another reads, so the bytes do not depend on how many there are
    with ThreadPoolExecutor(min(WORKERS, os.cpu_count() or 1)) as pool:
        list(pool.map(one, range(0, shape[0], SLAB)))
    return out, across


def _slab(ranks, support, z0, z1, h, T, reach, clip, lut):
    """Distances in mm for slices ``z0:z1`` of this piece, ``T`` where nothing is nearer, and the
    winner across the nearest surface, 0 there."""
    win = ranks[0]
    out = np.full((z1 - z0,) + win.shape[1:], np.float32(T))
    cells = _mixed_cells(win)
    if not cells.any():
        return out, np.zeros(out.shape, win.dtype)
    keys, start, tris, outer = _surface(ranks, support, np.array(np.nonzero(cells)), h, clip, lut)
    corners = tris.reshape(-1, 3)
    low = np.minimum.reduceat(corners, start[:-1] * 3)
    high = np.maximum.reduceat(corners, start[:-1] * 3)
    n_class = int(win.max()) + 1

    # cells by how near they can come to the voxel at their offset's origin
    grid = np.stack(np.meshgrid(*[np.arange(-r - 1, r + 1) for r in reach], indexing="ij"), -1)
    grid = grid.reshape(-1, 3)
    near = np.sqrt(((np.maximum(np.maximum(grid, -grid - 1), 0) * h) ** 2).sum(1))
    order = np.argsort(near, kind="stable")
    grid, near = grid[order[near[order] < T]], near[order[near[order] < T]]

    band = _reachable(cells, win.shape, reach)
    p = np.array(np.nonzero(band[z0:z1]))
    p[0] += z0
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
            _nearest(best, across, at, pts, start[i], start[i + 1], tris, outer)
    out[p[0] - z0, p[1], p[2]] = best
    other = np.zeros(out.shape, win.dtype)
    other[p[0] - z0, p[1], p[2]] = across
    return out, other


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
    """Triangles of every structure's boundary in every mixed cell.

    Returns ``(keys, start, tris, outer)``: the sorted ``cell * classes + class`` of each piece, and
    its triangles ``tris[start[i]:start[i + 1]]``, ``(n, 3, 3)`` mm from the cell's first corner,
    and the winner outside each of a triangle's vertices, ``(n, 3)``.
    """
    win = ranks[0]
    Z, Y, X = win.shape
    base = np.ravel_multi_index(tuple(cells), (Z, Y, X))
    step = _CORNERS @ np.array([Y * X, X, 1])
    corner = win.ravel()[base[:, None] + step].astype(np.int64)
    s = np.sort(corner, axis=1)
    fresh = np.ones(s.shape, bool)
    fresh[:, 1:] = s[:, 1:] != s[:, :-1]
    which, col = np.nonzero(fresh)
    label = s[which, col]                                   # one row per (cell, structure)
    cz, cy, cx = cells
    keys = ((cz * (Y - 1) + cy) * (X - 1) + cx)[which] * (int(win.max()) + 1) + label
    inside = corner[which] == label[:, None]
    mask = (inside[:, _TETS] * np.array([1, 2, 4, 8])).sum(-1).astype(np.int8)      # (pieces, 6)

    rk, su = ranks.reshape(len(ranks), -1), support.reshape(len(support), -1)
    owner, tris, outer = [], [], []
    for m, triangles in _CASES.items():
        piece, tet = np.nonzero(mask == m)
        if not piece.size:
            continue
        v = _TETS[tet]
        for tri in triangles:
            corners = np.empty((piece.size, 3, 3), np.float32)
            far = np.empty((piece.size, 3), win.dtype)
            for j, (a, b) in enumerate(tri):
                ca, cb = v[:, a], v[:, b]
                t = _crossing(rk, su, win.ravel(), base[which[piece]], ca, cb, step, clip, lut)
                corners[:, j] = (_CORNERS[ca] + t * (_CORNERS[cb] - _CORNERS[ca])) * h
                far[:, j] = corner[which[piece], cb]
            owner.append(piece)
            tris.append(corners)
            outer.append(far)
    owner = np.concatenate(owner)
    order = np.argsort(owner, kind="stable")
    start = np.concatenate([[0], np.cumsum(np.bincount(owner, minlength=len(keys)))])
    return keys, start, np.concatenate(tris)[order], np.concatenate(outer)[order]


def _crossing(rk, su, win, base, ca, cb, step, clip, lut):
    """How far along the edge from corner ``ca`` to ``cb`` their two winners' logits cross.

    Along a grid edge the interpolated logits are linear and the ends decide. Along a diagonal
    they are not: the midpoint of a face is the mean of its four corners, of the cell its
    eight. So a diagonal takes the parabola through its ends and that midpoint, which is
    exact on a face. Read off the ends alone, the average error on two 3 mm scans doubled."""

    from .ranked_build import _deficit_at

    p, q = win[base + step[ca]], win[base + step[cb]]

    def lead(corner, rows):
        """logit p - logit q there; the stored gaps' common reference cancels"""
        at = base[rows] + step[corner]
        return (_deficit_at(rk[:, at], su[:, at], q[rows], clip, lut)
                - _deficit_at(rk[:, at], su[:, at], p[rows], clip, lut))

    every = np.arange(ca.size)
    f0, f1 = lead(ca, every), lead(cb, every)                   # >= 0 and <= 0
    den = f0 - f1
    t = np.divide(f0, den, out=np.full_like(f0, 0.5), where=den > 1e-9)
    differ = ca ^ cb
    rows = np.nonzero(differ & (differ - 1))[0]                 # more than one axis changes
    a, d = ca[rows], differ[rows]
    total, n = f0[rows] + f1[rows], np.full(rows.size, 2, np.float32)
    for sub in range(1, 7):
        on = np.nonzero(((sub & ~d) == 0) & (sub != d))[0]
        total[on] += lead(a[on] ^ sub, rows[on])
        n[on] += 1
    f0, f1, mid = f0[rows], f1[rows], total / n
    # f0 + b t + c t^2 through (0, f0), (1/2, mid), (1, f1): one root in [0, 1], in the form
    # that keeps its digits when c is near zero
    b, c = 4 * mid - 3 * f0 - f1, 2 * (f0 + f1) - 4 * mid
    root = np.sqrt(np.maximum(b * b - 4 * c * f0, 0))
    den = root - b
    t[rows] = np.clip(np.divide(2 * f0, den, out=t[rows], where=den > 1e-9), 0, 1)
    return t[:, None]


def _nearest(best, across, at, point, first, last, tris, outer):
    """Lower ``best[at]`` to the distance from ``point`` to the nearest of each one's triangles,
    and where that lowers it, set ``across[at]`` to the winner outside that triangle."""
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
        d2 = _point_triangle2(point, tris[t])
        low = np.minimum.reduceat(d2, begin)
        d = np.sqrt(low)
        won = d < best[at[i:j]]                             # a voxel is here once per call
        best[at[i:j][won]] = d[won]
        k = np.nonzero((d2 == np.repeat(low, count)) & np.repeat(won, count))[0]
        k = k[np.unique(where[k], return_index=True)[1]]    # the first of equals
        # beside a triple line a triangle's vertices can face different structures: the vertex
        # nearest the voxel is the one nearest its foot point, so that one says
        v = ((tris[t[k]] - point) ** 2).sum(2).argmin(1)
        across[at[where[k]]] = outer[t[k], v]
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
    plane = np.divide(off * off, nn, out=np.full_like(nn, np.inf), where=nn > 1e-20)
    return np.where(over, np.minimum(plane, d), d)
