"""`haversack.surface_distance` on tensors, for the worker that holds the arrays on a CUDA device.

The numpy module is the reference and says what the surface is and why; this one builds the same
triangles and searches the same cells in the same order, in float32 throughout. The two agree to one
quantum of the distance byte, and on the neighbor except where two structures are equally near to
within rounding (tests/test_surface_distance.py).

WHAT DIFFERS is what a GPU wants. A cell with two winners reads the pair's lead at its own eight corners
rather than sharing each edge's crossing with its neighbors: the arithmetic repeats, but nothing is
as large as the grid. Tables replace the loops over a tetrahedron's cases. The grid is one tile unless
its surface is large.

ON AN A10 five real parts of 7 to 58 Mvoxel take 0.3 to 1.0 s and at most 1.5 GiB beyond the arrays,
where the numpy module takes 5 to 13 s on the same machine (2026-12-31). Two thirds of it is the distance from
points to triangles. On an M2's GPU they take 2.4 to 8.7 s and up to 4 GiB, where numpy takes 3.3 to
14 s: not enough to share the GPU's memory for, so a local build uses numpy.
"""
from __future__ import annotations

import itertools

import numpy as np
import torch

from . import surface_distance as sd

# mixed cells at a time: a tile with more is halved. Every tile pays for the whole search's launches: on
# an A10 half this is up to 1.7x slower on real parts, and twice it at most 1.4x faster for more memory
CROWD = 1 << 19
PAIRS = 1 << 22             # point-triangle pairs evaluated at a time
CUTS = 1 << 15              # pairs of structures, over all the cells cut at a time; eight winners are 28

# a cell's 19 edges, each from a corner to one that is further along one axis or more
_EDGES = [(a, b) for a in range(8) for b in range(a + 1, 8) if a & ~b == 0]
_EDGE_OF = np.zeros((8, 8), np.int64)
for _e, (_a, _b) in enumerate(_EDGES):
    _EDGE_OF[_a, _b] = _EDGE_OF[_b, _a] = _e
# the corners between an edge's ends: none on a grid edge, two on a face's diagonal, six on the cell's
_BETWEEN = np.array([[c not in (a, b) and a & ~c == 0 and c & ~b == 0 for c in range(8)] for a, b in _EDGES])


def distance_layers(ranks, support, clip, spacing, truncation, levels=None, device=None):
    """``(distance, neighbor)`` as numpy arrays: `surface_distance.distance_layers`, on ``device``.

    ``ranks`` and ``support`` may be tensors already there."""
    from .ranked_build import DISTANCE_MAX, _lut
    from .resample import best_device

    dev = torch.device(device) if device is not None else best_device()

    def on_device(a):
        return (a if isinstance(a, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(a))).to(dev)

    ranks, support = on_device(ranks), on_device(support)
    wide = ranks.dtype == torch.uint16
    if wide:                                    # torch indexes few unsigned types; the bits are the same
        ranks = ranks.view(torch.int16)
    shape = tuple(ranks.shape[1:])
    if 1 in shape:                              # as the reference: a second copy says the same
        twice = [1] + [1 + (n == 1) for n in shape]
        ranks, support = ranks.repeat(twice), support.repeat(twice)
    full = tuple(ranks.shape[1:])
    h = np.asarray([float(v) for v in spacing], np.float32)
    T = float(truncation)
    reach = np.ceil(truncation / h).astype(int)
    k = _Constants(h, T, reach, float(clip), _lut(levels, clip), dev)
    out = torch.zeros(full, dtype=torch.uint8, device=dev)
    across = torch.zeros(full, dtype=ranks.dtype, device=dev)

    todo = [tuple(slice(0, n) for n in full)]
    while todo:
        own = todo.pop()
        halo = tuple(slice(max(o.start - r, 0), min(o.stop + r, n)) for o, r, n in zip(own, reach.tolist(), full))
        cells = _mixed_cells(ranks[0][halo])
        crowd = int(torch.count_nonzero(cells))
        if not crowd:
            continue
        size = [o.stop - o.start for o in own]
        axis = int(np.argmax(size))
        if crowd > CROWD and size[axis] >= 16:
            half = own[axis].start + size[axis] // 2
            todo += [own[:axis] + (part,) + own[axis + 1:]
                     for part in (slice(own[axis].start, half), slice(half, own[axis].stop))]
            continue
        piece = (slice(None),) + halo
        at, d, other = _tile(ranks[piece], support[piece], cells,
                             tuple(slice(o.start - a.start, o.stop - a.start) for o, a in zip(own, halo)), k)
        q = torch.round((1.0 - d / T) * DISTANCE_MAX).clamp_(0, DISTANCE_MAX)
        q = torch.where(d < T, q, 0.0).to(torch.uint8)
        at = tuple(a + b.start for a, b in zip(at, halo))
        out[at] = q
        across[at] = torch.where(q > 0, other, 0).to(across.dtype)

    first = tuple(slice(0, n) for n in shape)
    across = across[first].cpu().numpy()
    return out[first].cpu().numpy(), across.view(np.uint16) if wide else across


class _Constants:
    """What every tile needs, with the tables on the device."""

    def __init__(self, h, T, reach, clip, lut, dev):
        def table(a, dtype=torch.int64):
            return torch.as_tensor(np.asarray(a), dtype=dtype, device=dev)
        self.h, self.T, self.reach, self.clip, self.dev = h, T, reach, clip, dev
        self.lut = table(lut, torch.float32)
        size = sd._CORNERS * h.astype(np.float64)
        self.corners = table(size, torch.float32)                       # mm, as every point is
        self.places = table(sd._NODES @ size, torch.float32)
        self.nodes = table(sd._NODES, torch.float32)
        self.fine, self.tets, self.rings = table(sd._FINE), table(sd._TETS), table(sd._RINGS)
        self.sides = table([4 if m in sd._QUADS else 3 for m in range(16)])
        self.edge_a, self.edge_b = table([a for a, _ in _EDGES]), table([b for _, b in _EDGES])
        self.edge_of, self.between = table(_EDGE_OF), table(_BETWEEN.T, torch.float32)
        self.inside = table(_BETWEEN.sum(1), torch.float32)
        self.bits = table([1, 2, 4, 8])
        grid = np.stack(np.meshgrid(*[np.arange(-r - 1, r + 1) for r in reach], indexing="ij"), -1).reshape(-1, 3)
        near = np.sqrt(((np.maximum(np.maximum(grid, -grid - 1), 0) * h) ** 2).sum(1))
        order = np.argsort(near, kind="stable")
        order = order[near[order] < T]
        self.offsets = [(o, float(f)) for o, f in zip(grid[order], near[order])]


def _winner(a):
    """Class + 1 as int32, whichever type `ranks` came in."""
    return a.int() & 0xFFFF if a.dtype == torch.int16 else a.int()


def _mixed_cells(win):
    first = win[:-1, :-1, :-1]
    out = torch.zeros(first.shape, dtype=torch.bool, device=win.device)
    for dz, dy, dx in sd._CORNERS[1:].tolist():
        out |= win[dz:dz + first.shape[0], dy:dy + first.shape[1], dx:dx + first.shape[2]] != first
    return out


def _reachable(cells, shape, reach):
    b = torch.zeros(shape, dtype=torch.bool, device=cells.device)
    b[:-1, :-1, :-1] = cells
    for axis, r in enumerate(reach.tolist()):
        n = shape[axis]
        src = b.clone()
        for k in range(1, min(r + 2, n)):       # r samples past the far corner, one cell on
            b.narrow(axis, k, n - k).logical_or_(src.narrow(axis, 0, n - k))
        for k in range(1, min(r + 1, n)):
            b.narrow(axis, 0, n - k).logical_or_(src.narrow(axis, k, n - k))
    return b


def _tile(ranks, support, cells, own, k):
    """``(at, distance, across)`` for the voxels of ``own`` that a surface may be near: their indices
    in this piece, mm (``k.T`` where nothing is nearer), and the winner across, 0 there."""
    shape = tuple(ranks.shape[1:])
    pad = (k.reach + 1).tolist()                # what an offset can overrun, so one index finds a cell
    _, py, px = (n + 2 * p for n, p in zip(shape, pad))
    mixed = torch.nn.functional.pad(cells, (pad[2], pad[2] + 1, pad[1], pad[1] + 1, pad[0], pad[0] + 1)).ravel()
    cz, cy, cx = torch.nonzero(cells, as_tuple=True)
    base = (cz * shape[1] + cy) * shape[2] + cx
    number = ((cz + pad[0]) * py + cy + pad[1]) * px + cx + pad[2]
    n_class = int(_winner(ranks[0].max())) + 1 if ranks.dtype != torch.int16 else 1 << 16
    keys, start, tris, which, outer = _surface(ranks.reshape(len(ranks), -1), support.reshape(len(support), -1),
                                               shape, base, number, n_class, k)
    piece = torch.repeat_interleave(torch.arange(len(keys), device=k.dev), start[1:] - start[:-1])
    piece = piece[:, None].expand(-1, 3)
    box = torch.zeros((len(keys), 3), device=k.dev)
    low = box.scatter_reduce(0, piece, tris.amin(1)[which], "amin", include_self=False)
    high = box.scatter_reduce(0, piece, tris.amax(1)[which], "amax", include_self=False)
    del piece, box

    at = torch.nonzero(_reachable(cells, shape, k.reach)[own], as_tuple=True)
    at = tuple(a + o.start for a, o in zip(at, own))
    label = _winner(ranks[0][at]).long()
    flat = ((at[0] + pad[0]) * py + at[1] + pad[1]) * px + at[2] + pad[2]
    best = torch.full(flat.shape, k.T, device=k.dev)
    across = torch.zeros(flat.shape, dtype=torch.int32, device=k.dev)
    alive = torch.arange(len(flat), device=k.dev)
    seen = -1.0
    for o, floor in k.offsets:
        if floor > seen:                        # a new ring: drop the voxels it cannot improve
            alive = alive[best[alive] > floor]
            seen = floor
        there = flat[alive] + int((o[0] * py + o[1]) * px + o[2])
        hit = mixed[there]
        v, there = alive[hit], there[hit]
        if not len(v):
            continue
        key = there * n_class + label[v]
        i = torch.searchsorted(keys, key).clamp_(max=len(keys) - 1)
        point = (-o * k.h).astype(np.float32)   # the voxel, from the cell's own corner
        p = torch.as_tensor(point, device=k.dev)
        gap = torch.maximum(low[i] - p, p - high[i]).clamp_(min=0)
        # the voxel's own structure has a face in the cell, whose box could hold a nearer point
        hit = (keys[i] == key) & ((gap * gap).sum(1) < best[v] ** 2)
        v, i = v[hit], i[hit]
        if len(v):
            _nearest(best, across, v, point.tolist(), start[i], start[i + 1], tris, which, outer)
    return at, best, across


def _gaps(rk, su, at, want, k):
    """`ranked_build._deficit_at` for flat indices ``at``; ``want`` broadcasts against them."""
    out = torch.where(_winner(rk[0][at]) == want, 0.0, k.clip)
    for j in range(1, len(rk)):
        out = torch.where(_winner(rk[j][at]) == want, k.lut[su[j - 1][at].long()], out)
    return out


def _surface(rk, su, shape, base, number, n_class, k):
    """`surface_distance._surface`: ``(keys, start, tris, which, outer)``, keyed by
    ``number * n_class + class``."""
    step = (k.edge_a.new_tensor(sd._CORNERS) * k.edge_a.new_tensor([shape[1] * shape[2], shape[2], 1])).sum(1)
    corner = _winner(rk[0][base[:, None] + step])
    order = corner.sort(1).values
    fresh = torch.ones_like(order, dtype=torch.bool)
    fresh[:, 1:] = order[:, 1:] != order[:, :-1]
    many = fresh.sum(1)                                                 # winners in the cell
    pieces = []

    def add(rows, ring, count, la, lb):
        """The fans of rings ``(n, points, 3)``, ``count`` in use, between structures ``la`` and ``lb``."""
        last = torch.arange(1, ring.shape[1] - 1, device=k.dev)
        r, j = torch.nonzero(last < count[:, None] - 1, as_tuple=True)
        tri = torch.stack([ring[r, 0], ring[r, j + 1], ring[r, j + 2]], 1)
        pieces.append((tri, number[rows[r]] * n_class, la[r], lb[r]))

    pair = torch.nonzero(many == 2)[:, 0]
    if len(pair):
        _pairs(rk, su, base, pair, corner[pair], order[pair], step, k, add)
    for n in range(3, int(many.max()) + 1):
        for rows in torch.nonzero(many == n)[:, 0].split(max(2 * CUTS // (n * (n - 1)), 1)):
            _junctions(rk, su, base[rows], rows, order[rows][fresh[rows]].reshape(-1, n), step, k, add)

    tris, cell, la, lb = (torch.cat(x) for x in zip(*pieces))
    key, by = torch.cat([cell + la, cell + lb]).sort(stable=True)       # each triangle, from both sides
    keys, count = torch.unique_consecutive(key, return_counts=True)
    start = torch.cat([count.new_zeros(1), count.cumsum(0)])
    return keys, start, tris, by % len(tris), torch.cat([lb, la])[by]


def _pairs(rk, su, base, rows, corner, order, step, k, add):
    """Cells with two winners: the six tetrahedra, cut where the pair's logits cross on each edge
    (`surface_distance._crossings` has the reasons)."""
    p = corner[:, :1]
    q = order[:, :1] + order[:, -1:] - p                                # the sorted ends are the two
    at = base[rows][:, None] + step
    f = _gaps(rk, su, at, q, k) - _gaps(rk, su, at, p, k)               # logit p - logit q
    one = corner == p
    sign = torch.where(one[:, k.edge_a], 1.0, -1.0)                     # the lead of the first end's winner
    f0 = (f[:, k.edge_a] * sign).clamp_(min=sd.TIE)
    f1 = (f[:, k.edge_b] * sign).clamp_(max=-sd.TIE)
    mid = (f0 + f1 + (f @ k.between) * sign) / (2 + k.inside)
    b, c = 4 * mid - 3 * f0 - f1, 2 * (f0 + f1) - 4 * mid
    bent = (2 * f0 / ((b * b - 4 * c * f0).clamp_(min=0).sqrt() - b)).clamp_(0, 1)
    t = torch.where(k.inside > 0, bent, f0 / (f0 - f1))[..., None]
    a, z = k.corners[k.edge_a], k.corners[k.edge_b]
    where = a + t * (z - a)                                             # (cells, 19 edges, 3)
    mask = (one[:, k.tets] * k.bits).sum(2)
    cell, tet = torch.nonzero((mask > 0) & (mask < 15), as_tuple=True)
    mask = mask[cell, tet]
    ends = k.tets[tet[:, None, None], k.rings[mask]]
    ring = where[cell[:, None], k.edge_of[ends[..., 0], ends[..., 1]]]
    add(rows[cell], ring, k.sides[mask], p[cell, 0], q[cell, 0])


def _junctions(rk, su, base, rows, who, step, k, add):
    """`surface_distance._junctions`: each pair's interface, clipped by every other structure's lead."""
    n = who.shape[1]
    lead = -_gaps(rk, su, (base[:, None] + step)[..., None], who[:, None], k)       # (cells, 8, n)
    node = torch.einsum("nc,bck->bnk", k.nodes, lead)
    a, b = k.edge_a.new_tensor(list(itertools.combinations(range(n), 2))).T
    ahead = node[:, :, a] >= node[:, :, b]
    mask = (ahead[:, k.fine] * k.bits[:, None]).sum(2)
    cell, tet, pair = torch.nonzero((mask > 0) & (mask < 15), as_tuple=True)
    mask, a, b = mask[cell, tet, pair], a[pair], b[pair]
    ends = k.fine[tet[:, None, None], k.rings[mask]]                    # (rings, 4 points, 2 ends)
    at = node[cell[:, None, None], ends]                                # their logits
    row = torch.arange(len(cell), device=k.dev)
    f = at[row, :, :, a] - at[row, :, :, b]
    t = (f[..., 0] / (f[..., 0] - f[..., 1]))[..., None]
    ring = torch.cat([k.places[ends[..., 0]] * (1 - t) + k.places[ends[..., 1]] * t,
                      at[:, :, 0] * (1 - t) + at[:, :, 1] * t], 2)
    count = k.sides[mask]
    del at, ahead, node
    for j in range(n):
        f = ring[:, :, 3 + j] - ring[torch.arange(len(ring), device=k.dev), :, 3 + a]
        rival = ((a != j) & (b != j))[:, None]
        used = torch.arange(ring.shape[1], device=k.dev) < count[:, None]
        cut = torch.nonzero(((f > 0) & used & rival).any(1))[:, 0]
        if not len(cut):
            continue
        got, had = _clip(ring[cut], count[cut], -f[cut])
        if got.shape[1] > ring.shape[1]:
            ring = torch.nn.functional.pad(ring, (0, 0, 0, got.shape[1] - ring.shape[1]))
        ring[cut, :got.shape[1]], count[cut] = got, had
        live = count >= 3
        ring, count, cell, a, b = ring[live], count[live], cell[live], a[live], b[live]
    add(rows[cell], ring[:, :, :3], count, who[cell, a], who[cell, b])


def _clip(ring, count, f):
    """Convex rings, ``count`` points of each row in use, cut to where ``f`` is not negative."""
    n, V = f.shape
    point = torch.arange(V, device=f.device)
    used = point < count[:, None]
    after = torch.where(point + 1 < count[:, None], point + 1, 0)
    g = f.gather(1, after)
    keep, cuts = used & (f >= 0), used & ((f >= 0) != (g >= 0))
    t = torch.where(cuts, f / torch.where(cuts, f - g, 1.0), 0.0)[..., None]
    cross = ring + t * (ring.gather(1, after[..., None].expand_as(ring)) - ring)
    both = torch.stack([ring, cross], 2).reshape(n, 2 * V, -1)          # each point, then its crossing
    have = torch.stack([keep, cuts], 2).reshape(n, 2 * V)
    count = have.sum(1)
    place = torch.arange(2 * V, device=f.device)
    order = torch.where(have, place, place + 2 * V).argsort(1)[:, :int(count.max())]
    return both.gather(1, order[..., None].expand(-1, -1, both.shape[2])), count


def _nearest(best, across, at, point, first, last, tris, which, outer):
    """Lower ``best[at]`` to the distance from ``point`` to the nearest of each one's triangles,
    and where that lowers it, set ``across[at]`` to the winner across that triangle."""
    ends = (last - first).cumsum(0)
    total = int(ends[-1])
    cuts = [0, len(at)]
    if total > PAIRS:
        marks = torch.arange(PAIRS, total, PAIRS, device=ends.device)
        cuts = sorted({0, *(torch.searchsorted(ends, marks) + 1).tolist(), len(at)})
    for i, j in zip(cuts, cuts[1:]):
        v, count = at[i:j], (last - first)[i:j]
        row = torch.repeat_interleave(torch.arange(len(v), device=at.device), count)
        t = torch.arange(len(row), device=at.device) + (first[i:j] - (ends[i:j] - count - (ends[i - 1] if i else 0)))[row]
        d2 = _point_triangle2(point, tris[which[t]])
        low = torch.full(v.shape, torch.inf, device=at.device).scatter_reduce_(0, row, d2, "amin")
        d = low.sqrt()
        won = d < best[v]
        best[v] = torch.where(won, d, best[v])
        # of structures equally near, the lowest, as the reference
        none = torch.iinfo(torch.int32).max
        far = torch.full(v.shape, none, dtype=torch.int32, device=at.device)
        far.scatter_reduce_(0, row, torch.where(d2 == low[row], outer[t], none), "amin")
        across[v] = torch.where(won, far, across[v])


def _point_triangle2(p, tri):
    """`surface_distance._point_triangle2`: squared distance from ``p`` to each triangle."""
    ax, ay, az, bx, by, bz, cx, cy, cz = (tri[:, i, j] - p[j] for i in range(3) for j in range(3))
    abx, aby, abz = bx - ax, by - ay, bz - az
    bcx, bcy, bcz = cx - bx, cy - by, cz - bz
    cax, cay, caz = ax - cx, ay - cy, az - cz

    def edge(ux, uy, uz, ex, ey, ez):
        """To the segment from ``u`` along ``e``."""
        ee = ex * ex + ey * ey + ez * ez
        s = -(ux * ex + uy * ey + uz * ez) / torch.where(ee > 0, ee, 1.0)
        s = torch.where(ee > 0, s, 0.0).clamp_(0, 1)
        x, y, z = ux + s * ex, uy + s * ey, uz + s * ez
        return x * x + y * y + z * z

    d = torch.minimum(torch.minimum(edge(ax, ay, az, abx, aby, abz), edge(bx, by, bz, bcx, bcy, bcz)),
                      edge(cx, cy, cz, cax, cay, caz))
    nx, ny, nz = aby * bcz - abz * bcy, abz * bcx - abx * bcz, abx * bcy - aby * bcx

    def side(ux, uy, uz, ex, ey, ez):
        """The sign of the point against the edge's plane, positive on the triangle's side."""
        return nx * (ez * uy - ey * uz) + ny * (ex * uz - ez * ux) + nz * (ey * ux - ex * uy)

    over = ((side(ax, ay, az, abx, aby, abz) >= 0) & (side(bx, by, bz, bcx, bcy, bcz) >= 0)
            & (side(cx, cy, cz, cax, cay, caz) >= 0))
    nn = nx * nx + ny * ny + nz * nz
    off = ax * nx + ay * ny + az * nz
    real = (nn > 1e-9 * (abx * abx + aby * aby + abz * abz) * (bcx * bcx + bcy * bcy + bcz * bcz)) & (nn > 0)
    plane = torch.where(real, off * off / torch.where(real, nn, 1.0), torch.inf)
    return torch.where(over, torch.minimum(plane, d), d)
