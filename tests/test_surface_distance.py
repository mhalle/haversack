"""haversack.surface_distance: the distance layer, against shapes whose distance is known.

Slanted surfaces are the point. The layer it replaces passed a plane along an axis exactly and a
sphere within a tolerance wide enough to hide a bias of a tenth of a voxel."""
from __future__ import annotations

import numpy as np
import pytest

from haversack import surface_distance as sd
from haversack.ranked_build import _lut, distance_field

rf = pytest.importorskip("rankfield")
torch = pytest.importorskip("torch")


def _field(logits, depth=6):
    code = rf.encode(torch.as_tensor(np.asarray(logits), dtype=torch.float32), depth=depth)
    return code.ranks, code.support, code.clip, rf.levels(code.meta)


def _grid(shape, h):
    return np.stack(np.meshgrid(*[(np.arange(n) - n / 2 + 0.37) * s for n, s in zip(shape, h)],
                                indexing="ij"))


def _mm(q, T):
    return (1.0 - q / 255.0) * T


def _errors(signed, h, compute=sd.exact_distance_field, crop=3):
    """Errors in mm where the truth is within the band, away from the edge of the grid."""
    T = 2.0 * min(h)
    ranks, support, clip, lv = _field(np.stack([signed * 2, -signed * 2]))
    q = compute(ranks, support, clip, h, T, levels=lv)
    c = (slice(crop, -crop),) * 3
    truth = np.abs(signed)[c]
    near = truth < 0.95 * T
    return (_mm(q[c], T) - truth)[near]


NORMALS = [(1, 0, 0), (0, 1, 1), (1, -1, 0), (1, 1, 1), (-1, 1, 1), (1, 0.6, 0.25), (0.2, -1, 0.7)]


@pytest.mark.parametrize("h", [(1.0, 1.0, 1.0), (2.5, 1.0, 0.8)])
@pytest.mark.parametrize("normal", NORMALS)
def test_a_plane_at_any_angle_is_exact(normal, h):
    n = np.array(normal, float) / np.linalg.norm(normal)
    signed = np.tensordot(n, _grid((20, 24, 28), h), 1)
    crop = 6                                   # the band's foot points stay inside the grid
    err = _errors(signed, h, crop=crop)
    assert err.size > 100
    assert np.abs(err).max() < 0.012 * min(h)                       # the byte is 0.008 voxel


def test_the_axis_seeds_are_what_was_wrong():
    signed = np.tensordot(np.ones(3) / 3 ** 0.5, _grid((24, 24, 24), (1.0,) * 3), 1)
    assert _errors(signed, (1.0,) * 3, distance_field, crop=6).mean() > 0.12


@pytest.mark.parametrize("radius,limit", [(15.0, 0.015), (6.0, 0.035), (3.0, 0.07)])
def test_a_sphere_is_within_a_few_hundredths_of_a_voxel(radius, limit):
    n = int(2 * radius + 12)
    signed = np.sqrt((_grid((n,) * 3, (1.0,) * 3) ** 2).sum(0)) - radius
    err = np.abs(_errors(signed, (1.0,) * 3))
    old = np.abs(_errors(signed, (1.0,) * 3, distance_field))
    assert err.mean() < limit and err.max() < 0.12
    assert err.mean() < old.mean() / 2


def _blobs(shape=(18, 21, 37), K=5, seed=3):
    """Several structures with steep, uneven logits: triple lines, thin parts, contact."""
    rng = np.random.default_rng(seed)
    g = _grid(shape, (1.0,) * 3)
    out = [np.zeros(shape)]
    for _ in range(K - 1):
        c = rng.uniform(-0.35, 0.35, 3) * np.array(shape)
        d = np.sqrt(((g - c[:, None, None, None]) ** 2 * rng.uniform(0.5, 2, 3)[:, None, None, None]).sum(0))
        out.append(rng.uniform(2, 9) * (rng.uniform(4, 8) - d))
    return np.stack(out)


def _by_brute_force(ranks, support, clip, h, T, lv):
    """Every triangle against every voxel of its structure: no cells, rings, boxes or slabs."""
    h = np.asarray(h, np.float32)
    win = ranks[0]
    cells = sd._mixed_cells(win)
    keys, start, tris, outer = sd._surface(ranks, support, np.array(np.nonzero(cells)), h, clip, _lut(lv, clip))
    n_class = int(win.max()) + 1
    out, sure = np.full(win.shape, T, np.float64), np.zeros(win.shape, int)
    for z, y, x in np.ndindex(win.shape):
        mine = np.nonzero(keys % n_class == win[z, y, x])[0]
        if not mine.size:
            continue
        cell = np.stack(np.unravel_index(keys[mine] // n_class, cells.shape), 1)
        t = np.concatenate([tris[start[i]:start[i + 1]] + (c * h).astype(np.float32)
                            for i, c in zip(mine, cell)])
        p = (np.array((z, y, x)) * h).astype(np.float32)
        d = np.sqrt(sd._point_triangle2(p, t))
        out[z, y, x] = min(T, d.min())
        # what is across, where every triangle that is about as near says the same
        named = np.unique(np.concatenate([outer[start[i]:start[i + 1]] for i in mine])[d < d.min() + 0.01])
        sure[z, y, x] = named[0] if len(named) == 1 else 0
    return out, sure


@pytest.mark.parametrize("h", [(1.0, 1.0, 1.0), (2.0, 1.0, 0.7)])
def test_the_search_finds_the_nearest_triangle(h):
    ranks, support, clip, lv = _field(_blobs((9, 11, 12), K=4))
    assert len(np.unique(ranks[0])) >= 3
    T = 2.0 * min(h)
    q, across = sd.distance_layers(ranks, support, clip, h, T, levels=lv)
    want, sure = _by_brute_force(ranks, support, clip, h, T, lv)
    np.testing.assert_allclose(_mm(q, T), want, atol=T / 255)
    ok = (q > 0) & (sure > 0)
    assert ok.sum() > 0.5 * (q > 0).sum() and len(np.unique(sure[ok])) >= 3
    np.testing.assert_array_equal(across[ok], sure[ok])


def test_point_to_triangle_against_dense_samples():
    rng = np.random.default_rng(0)
    tri = rng.normal(size=(60, 3, 3)).astype(np.float32)
    tri[0, 2] = tri[0, 1]                                           # a segment
    tri[1, 1:] = tri[1, 0]                                          # a point
    u, v = np.meshgrid(np.linspace(0, 1, 201), np.linspace(0, 1, 201))
    u, v = u[u + v <= 1 + 1e-9], v[u + v <= 1 + 1e-9]
    w = np.stack([1 - u - v, u, v], 1)
    p = np.array([0.3, -0.2, 0.4], np.float32)
    got = np.sqrt(sd._point_triangle2(p, tri))
    near = np.array([np.sqrt(((w @ t - p) ** 2).sum(1)).min() for t in tri.astype(float)])
    assert (got <= near + 1e-5).all() and (near - got).max() < 0.02


def test_slabs_and_threads_do_not_change_a_byte(monkeypatch):
    ranks, support, clip, lv = _field(_blobs())
    want = sd.distance_layers(ranks, support, clip, (1.2, 1, 1), 2.0, levels=lv)
    for slab, workers in ((1, 3), (5, 1), (64, 8)):
        monkeypatch.setattr(sd, "SLAB", slab)
        monkeypatch.setattr(sd, "WORKERS", workers)
        np.testing.assert_array_equal(
            sd.distance_layers(ranks, support, clip, (1.2, 1, 1), 2.0, levels=lv), want)


def test_mirrored_input_gives_the_mirrored_field():
    """The tetrahedra favor one diagonal; the surface they cut may not lean with it."""
    lg = _blobs()
    f = lambda a: sd.exact_distance_field(*_field(a)[:3], (1, 1, 1), 2.0, levels=_field(a)[3])  # noqa: E731
    a, b = f(lg), f(lg[..., ::-1].copy())[..., ::-1]
    assert np.abs(a.astype(int) - b).mean() < 1.0                   # quanta of 0.008 voxel


def test_one_structure_and_one_slice():
    ranks = np.ones((2, 6, 7, 8), np.uint8)
    ranks[1] = 0
    support = np.zeros((1, 6, 7, 8), np.uint8)
    assert not sd.exact_distance_field(ranks, support, 8.0, (1, 1, 1), 2.0).any()
    signed = np.broadcast_to(np.arange(12.0) - 5.3, (1, 9, 12))
    r, s, clip, lv = _field(np.stack([signed * 2, -signed * 2]))
    q = sd.exact_distance_field(r, s, clip, (1, 1, 1), 2.0, levels=lv)
    assert q.shape == (1, 9, 12)
    np.testing.assert_allclose(_mm(q, 2.0), np.minimum(np.abs(signed), 2.0), atol=0.012)


def test_the_neighbor_is_the_nearest_structure_not_the_runner_up():
    """Three slabs, 1 | 2 | 3 along x. Everywhere 3 is far behind and 1 the runner-up to 2, yet
    the voxels of 2 beside 3 have 3 across their nearest surface."""
    x = np.broadcast_to(np.arange(16.0), (6, 7, 16))
    l1, l2, l3 = 3 * (5.4 - x), np.zeros(x.shape), 40 * (x - 9.6)
    ranks, support, clip, lv = _field(np.stack([l1, l2, l3]), depth=2)
    q, across = sd.distance_layers(ranks, support, clip, (1, 1, 1), 2.0, levels=lv)
    assert across.dtype == ranks.dtype
    np.testing.assert_array_equal(across > 0, q > 0)
    assert not ((across == ranks[0]) & (q > 0)).any()
    row = across[3, 3]
    assert list(row[4:12]) == [2, 2, 1, 1, 3, 3, 2, 2]
