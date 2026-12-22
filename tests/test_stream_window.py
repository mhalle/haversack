"""The streamed sliding window (haversack.stream, a prototype, 2026-12-21).

Its claim is exact: the blocks it hands over, joined, are the bits ``predict_logits`` returns -
whatever the volume's length against the patch, the tile step, the batch and the block size -
and the field encoded from them is the field of the whole volume. A stand-in network that
depends on where in the patch a voxel sits (a convolution over a positional ramp) makes every
tile disagree with its neighbors, so a tile added to the wrong planes, added in another
order, or left in the ring for the next lap cannot come out right. A pointwise stand-in would
hide all three.
"""
import unittest
import weakref
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

pytest.importorskip("acvl_utils")
pytest.importorskip("nnunetv2")
import haversack.network as N  # noqa: E402
from haversack import stream  # noqa: E402

from conftest import device_names  # noqa: E402

K = 5
PATCH = (8, 6, 10)


class _Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(1)
        self.w = torch.nn.Parameter(torch.randn(K, 1, 3, 3, 3, generator=g), requires_grad=False)
        self.ramp = torch.nn.Parameter(torch.randn(1, K, *PATCH, generator=g), requires_grad=False)

    def forward(self, x):
        return torch.nn.functional.conv3d(x, self.w.to(x.dtype), padding=1) + self.ramp.to(x.dtype)


def _model(device="cpu", *, step=0.5, batch=1, net=None):
    from nnunetv2.inference.sliding_window_prediction import (compute_gaussian,
                                                              compute_steps_for_sliding_window)

    def slicers(shape):
        zs, ys, xs = compute_steps_for_sliding_window(shape, PATCH, step)
        return [(slice(None), *(slice(s, s + p) for s, p in zip((z, y, x), PATCH)))
                for z in zs for y in ys for x in xs]
    m = N.TorchModel.__new__(N.TorchModel)
    m.device, m.dtype, m.K, m.patch = torch.device(device), torch.float32, K, PATCH
    m.transpose_forward = m.transpose_backward = (0, 1, 2)
    m.accumulate, m.activation_reserve_gb, m.batch_size = "device", 0.0, batch
    m.accumulate_choice = m.batch_choice = None
    m.fold_params, m._load_fold = [None], lambda i: None
    m.predictor = SimpleNamespace(_internal_get_sliding_window_slicers=slicers)
    m.net = (net or _Net()).to(device)
    m._gaussian_cpu = compute_gaussian(PATCH, sigma_scale=1. / 8, value_scaling_factor=10,
                                       device=torch.device("cpu"))
    m.gaussian, m._on_device = m._gaussian_cpu.to(device), True
    return m


def _whole(m, x):
    # the CPU policy always answers "host", whose batch is always 1; this asks for the device loop
    with mock.patch.object(N, "choose_accumulate", lambda *a, **k: (True, "test")):
        return m.predict_logits(x)


def _volume(shape):
    return torch.randn(1, *shape, generator=torch.Generator().manual_seed(2))


SHAPES = [(8, 6, 10), (29, 11, 17), (40, 6, 10), (9, 20, 10),
          (3, 11, 17), (29, 4, 7)]                           # the last two are padded up to the patch


@pytest.mark.parametrize("device", device_names())
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("step", [0.5, 0.8])
@pytest.mark.parametrize("shape", SHAPES)
def test_the_blocks_are_the_whole_volumes_bits(shape, step, batch, device):
    m, x = _model(device, step=step, batch=batch), _volume(shape)
    want = _whole(m, x)
    assert tuple(want.shape) == (K, *shape)
    for planes in (1, 3, 100):
        got = []
        stream.stream_logits(m, x, got.append, planes=planes)
        assert max(b.shape[1] for b in got) <= planes
        assert m.batch_choice["batch"] == batch
        assert torch.equal(torch.cat(got, 1), want), planes


@pytest.mark.parametrize("device", device_names())
def test_the_field_is_the_whole_volumes(device):
    import rankfield as rf
    m, x = _model(device), _volume((29, 11, 17))
    want = rf.encode(_whole(m, x), depth=3, clip=2.0)
    got, _ = stream.encode(m, x, depth=3, clip=2.0)     # neither is rankfield's default
    for name in ("ranks", "support", "tail"):
        np.testing.assert_array_equal(getattr(got, name), getattr(want, name), err_msg=name)
    assert got.meta == want.meta


@pytest.mark.parametrize("device", device_names())
@pytest.mark.parametrize("paint", [False, True])
def test_labels_from_the_field_are_the_logits_labels_away_from_a_near_tie(paint, device):
    from haversack.grid import Grid
    from haversack.mapping import Mapping
    from haversack.restore import to_labels
    m, x = _model(device), _volume((29, 11, 17))
    logits = _whole(m, x)
    src, dst = Grid((29, 11, 17), spacing=(1.0, 1.0, 1.0)), Grid((44, 16, 25), spacing=(29 / 44, 11 / 16, 17 / 25))
    mapping, lut = Mapping.between(dst, src), np.array([0, 7, 3, 9, 4])
    outs = [torch.full(dst.shape, 200 if paint else 0, dtype=torch.uint8, device=device) for _ in range(2)]
    to_labels(logits, dst, mapping, interp="linear", outside="background", lut=lut, paint=paint, out=outs[0])
    code, _ = stream.encode(m, x, depth=K, clip=64.0)
    stream.restore(code, dst, mapping, lut=lut, paint=paint, out=outs[1])
    a, b = (o.cpu() for o in outs)
    # every class is kept, so all that separates the two is the gap byte's quantum
    assert (a != b).float().mean() < 0.02
    assert len(a.unique()) == K                              # the painted 200, or the 0, and four labels
    assert (200 in b) == paint and (0 in b) == (not paint)   # painting leaves class 0 as it was


class WhatItHoldsAndRefuses(unittest.TestCase):

    def test_a_block_is_let_go_and_the_ring_is_one_patch_deep(self):
        m, x, alive, peak = _model(), _volume((40, 6, 10)), [], []

        def put(b):
            peak.append(sum(r() is not None for r in alive))
            alive.append(weakref.ref(b))
        real = torch.zeros
        made = []
        with mock.patch.object(torch, "zeros", lambda *a, **k: made.append(tuple(a[0])) or real(*a, **k)):
            stream.stream_logits(m, x, put, planes=2)
        self.assertIn((K, PATCH[0], 6, 10), made)
        self.assertNotIn((K, 40, 6, 10), made)
        self.assertLessEqual(max(peak), 1)                   # the one the loop is about to replace

    def test_a_block_put_is_never_written_again(self):
        m, x, kept = _model(), _volume((29, 11, 17)), []
        stream.stream_logits(m, x, lambda b: kept.append((b, b.clone())), planes=3)
        for b, at_the_time in kept:
            self.assertTrue(torch.equal(b, at_the_time))

    def test_a_non_finite_logit_is_refused(self):
        net = _Net()
        net.ramp[0, 2, 1, 1, 1] = float("nan")
        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            stream.stream_logits(_model(net=net), _volume((29, 11, 17)), lambda b: None, planes=3)

    def test_what_it_cannot_stream_is_named(self):
        m = _model()
        self.assertIsNone(stream.cannot(m, "linear"))
        self.assertIn("linear", stream.cannot(m, "nearest"))
        self.assertIn("linear", stream.cannot(m, ("nearest", "linear", "linear")))
        m.transpose_forward = (2, 0, 1)
        self.assertIn("transposed", stream.cannot(m, "linear"))
        m = _model()
        m.fold_params = [None, None]
        self.assertIn("2 folds", stream.cannot(m, "linear"))
