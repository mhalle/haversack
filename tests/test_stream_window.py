"""The streamed sliding window (haversack.stream, 2026-12-21).

Its claim is exact, twice. The blocks it hands over, joined, are the bits ``predict_logits``
returns - whatever the volume's length against the patch, the tile step, the batch and the block
size. And the labels painted from them are ``to_labels``'s over the whole field, voxel for voxel,
which is what lets ``accumulate="auto"`` stream without a result depending on free memory. A
stand-in network that depends on where in the patch a voxel sits (a convolution over a positional
ramp) makes every tile disagree with its neighbors, so a tile added to the wrong planes, added in
another order, or left in the ring for the next lap cannot come out right. A pointwise stand-in
would hide all three. Its scores are close together everywhere, so a weight or a plane that is
slightly off changes labels too.
"""
import unittest
import warnings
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
from haversack.grid import Grid  # noqa: E402
from haversack.mapping import Mapping  # noqa: E402
from haversack.restore import to_labels  # noqa: E402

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


class _Blocks:
    """A sink that keeps what it is given, ``n`` planes a block at the most."""

    def __init__(self, n):
        self.n, self.got, self.closed, self.resets = n, [], False, 0

    def reset(self):
        self.got, self.resets = [], self.resets + 1

    def planes(self, K, Y, X):
        return self.n

    def put(self, block):
        self.got.append(block)

    def close(self):
        self.closed = True


def _streamed(m, x, sink):
    m.accumulate = "stream"
    assert m.predict_logits(x, sink=sink) is None
    assert m.accumulate_choice["where"] == "stream"
    return sink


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
        sink = _streamed(m, x, _Blocks(planes))
        assert sink.closed and max(b.shape[1] for b in sink.got) <= planes
        assert m.batch_choice["batch"] == batch
        assert torch.equal(torch.cat(sink.got, 1), want), planes


@pytest.mark.parametrize("device", device_names())
def test_the_host_accumulators_bits_are_the_same_too(device):
    """What "auto" would otherwise have fallen back to: streaming in its place changes nothing.

    In fp16, the default. An fp32 network's scores are added to the fp16 sum, which Metal rounds
    otherwise than the CPU does (29 % of random sums, torch 2.14), so there the host's labels already
    differed from the device's before anything streamed; the ring's are the device's."""
    m, x = _model(device), _volume((29, 11, 17))
    m.dtype, m.net, m.gaussian = torch.half, m.net.half(), m.gaussian.half()
    m._gaussian_cpu = m._gaussian_cpu.half()
    m.accumulate = "host"
    want = m.predict_logits(x)
    assert not m.accumulate_choice["on_device"]
    assert torch.equal(torch.cat(_streamed(m, x, _Blocks(3)).got, 1).cpu(), want)


SRC = (29, 11, 17)
# output grids finer, coarser and equal along z, and one that reaches past the model grid at both
# ends (an envelope crop's case: its first and last slices lie outside)
GRIDS = {"finer": ((71, 16, 25), Mapping((29 / 71, 11 / 16, 17 / 25), (-0.2, 0.1, 0.0))),
         "coarser": ((9, 7, 6), Mapping((29 / 9, 11 / 7, 17 / 6), (1.1, 0.3, 0.9))),
         "equal": (SRC, Mapping((1.0, 1.0, 1.0), (0.0, 0.0, 0.0))),
         "beyond": ((60, 20, 25), Mapping((0.7, 0.7, 0.8), (-6.3, -1.6, -2.0)))}
INTERPS = ["linear", "nearest", ("nearest", "linear", "linear"), ("linear", "nearest", "nearest")]
LUT = [0, 7, 3, 0, 4]                                        # an auxiliary class mapped to 0, too


@pytest.mark.parametrize("device", device_names())
@pytest.mark.parametrize("paint", [False, True])
@pytest.mark.parametrize("interp", INTERPS, ids=str)
@pytest.mark.parametrize("grid", sorted(GRIDS))
def test_the_labels_are_the_whole_fields(grid, interp, paint, device):
    shape, mapping = GRIDS[grid]
    dst = Grid(shape, spacing=(1.0, 1.0, 1.0))
    logits = torch.randn(K, *SRC, generator=torch.Generator().manual_seed(3)).half().to(device)

    def blank():
        return torch.full(shape, 200, dtype=torch.uint8, device=device)
    want = to_labels(logits, dst, mapping, interp=interp, outside="background", lut=LUT, paint=paint, out=blank())
    for sizes in ([29], [1] * 29, [3] * 9 + [2], [1, 13, 2, 13]):
        out = blank()
        labels = stream.Labels(K, SRC, dst, mapping, interp=interp, lut=LUT, paint=paint, out=out)
        for _ in range(2):                                   # and again, as a retry would
            labels.reset()
            out.fill_(200)
            for block in torch.split(logits, sizes, 1):
                labels.put(block)
            labels.close()
            assert torch.equal(out, want), sizes
    assert len(want.unique()) >= 4
    if grid == "beyond":                                     # or the case is not the one it says it is
        assert set(want[0].unique().tolist()) == set(want[-1].unique().tolist()) == {200 if paint else 0}


@pytest.mark.parametrize("device", device_names())
@pytest.mark.parametrize("stopped", [1, 5, 9, "at the close"])
def test_an_attempt_that_failed_leaves_no_label_under_a_unions_next(stopped, device):
    """Its background is transparent, so a voxel only the failed attempt labeled would keep that
    label and lose the earlier part's - if the attempts' scores differ, as they do by batch on
    CUDA and between Metal's sums and the host's in fp32 (found in review, 2026-12-22)."""
    from haversack.ranked import RankedSpec
    shape, mapping = GRIDS["finer"]
    dst = Grid(shape, spacing=(1.0, 1.0, 1.0))
    g = torch.Generator().manual_seed(4)
    earlier = torch.randint(0, 3, shape, dtype=torch.uint8, generator=g).to(device) * 90
    failed, scores = (torch.randn(K, *SRC, generator=g).half().to(device) for _ in range(2))
    want = to_labels(scores, dst, mapping, lut=LUT, paint=True, out=earlier.clone())
    out = earlier.clone()
    sink = stream.Sink(stream.Labels(K, SRC, dst, mapping, interp="linear", lut=LUT, paint=True, out=out),
                       RankedSpec(sink=None))
    sink.planes(K, *SRC[1:])
    for block in torch.split(failed, 3, 1)[:stopped if isinstance(stopped, int) else None]:
        sink.put(block)
    if stopped == "at the close":
        with mock.patch.object(type(sink._encoder), "close", side_effect=RuntimeError("out of memory")), \
                pytest.raises(RuntimeError, match="memory"):
            sink.close()
    assert not torch.equal(out, earlier)                     # it had painted
    sink.reset()
    assert torch.equal(out, earlier)
    for block in torch.split(scores, 3, 1):
        sink.labels.put(block)
    sink.labels.close()
    assert torch.equal(out, want)
    assert sink.labels._under == []                          # and what was kept goes with the run


def test_only_a_union_keeps_what_it_paints_over():
    dst = Grid(SRC, spacing=(1.0, 1.0, 1.0))
    for paint in (False, True):
        labels = stream.Labels(K, SRC, dst, GRIDS["equal"][1], interp="linear", lut=LUT, paint=paint,
                               out=torch.zeros(SRC, dtype=torch.uint8))
        labels.put(torch.zeros(K, 28, *SRC[1:]))
        assert bool(labels._under) is paint


def test_a_label_the_output_cannot_hold_is_refused_as_to_labels_does():
    dst = Grid(SRC, spacing=(1.0, 1.0, 1.0))
    for lut, dtype, says in (([0, 1, 2, 3, 300], torch.uint8, "300 does not fit"),
                             ([0, 1, 2, 3, -1], torch.uint8, "non-negative"),
                             ([0, 1, 2, 3, 300], torch.uint16, None)):
        args = dict(interp="linear", lut=lut, paint=False, out=torch.zeros(SRC, dtype=dtype))
        if says is None:
            stream.Labels(K, SRC, dst, GRIDS["equal"][1], **args)
            continue
        with pytest.raises(ValueError, match=says):
            to_labels(torch.zeros(K, *SRC), dst, GRIDS["equal"][1], **args)
        with pytest.raises(ValueError, match=says):
            stream.Labels(K, SRC, dst, GRIDS["equal"][1], **args)


@pytest.mark.parametrize("device", device_names())
@pytest.mark.parametrize("asked", [False, True])
def test_a_streamed_run_gives_the_labels_and_the_field_of_the_whole_one(asked, device):
    import rankfield as rf
    from haversack.ranked import RankedSpec
    m, x = _model(device), _volume(SRC)
    shape, mapping = GRIDS["finer"]
    dst, logits = Grid(shape, spacing=(1.0, 1.0, 1.0)), _whole(m, x)
    want = to_labels(logits, dst, mapping, lut=LUT)
    out = torch.zeros(shape, dtype=torch.uint8, device=device)
    spec = RankedSpec(sink=None, depth=3, clip=2.0) if asked else None      # neither is rankfield's default
    sink = stream.Sink(stream.Labels(K, SRC, dst, mapping, interp="linear", lut=LUT, paint=False, out=out), spec)
    _streamed(m, x, sink)
    assert torch.equal(out, want)
    if not asked:
        assert sink.code is None and sink.budget is None
        return
    field = rf.encode(logits, depth=3, clip=2.0)
    for name in ("ranks", "support", "tail"):
        np.testing.assert_array_equal(getattr(sink.code, name), getattr(field, name), err_msg=name)
    assert sink.code.meta == field.meta and sink.budget > 0


class WhatItHoldsAndRefuses(unittest.TestCase):

    def test_a_block_is_let_go_and_the_ring_is_one_patch_deep(self):
        m, x, alive, peak = _model(), _volume((40, 6, 10)), [], []

        class Watch(_Blocks):
            def put(self, b):
                peak.append(sum(r() is not None for r in alive))
                alive.append(weakref.ref(b))
        real = torch.zeros
        made = []
        with mock.patch.object(torch, "zeros", lambda *a, **k: made.append(tuple(a[0])) or real(*a, **k)):
            _streamed(m, x, Watch(2))
        self.assertIn((K, PATCH[0], 6, 10), made)
        self.assertNotIn((K, 40, 6, 10), made)
        self.assertLessEqual(max(peak), 1)                   # the one the loop is about to replace

    def test_labels_keep_one_plane_of_a_block_and_not_the_block(self):
        dst = Grid(SRC, spacing=(1.0, 1.0, 1.0))
        labels = stream.Labels(K, SRC, dst, GRIDS["equal"][1], interp="linear", lut=LUT, paint=False,
                               out=torch.zeros(SRC, dtype=torch.uint8))
        block = torch.randn(K, 10, *SRC[1:])
        gone = weakref.ref(block.untyped_storage())
        labels.put(block)
        self.assertEqual(labels.last.untyped_storage().nbytes(), block[:, :1].numel() * 4)
        del block
        self.assertIsNone(gone())

    def test_a_block_put_is_never_written_again(self):
        m, x, kept = _model(), _volume((29, 11, 17)), []

        class Copies(_Blocks):
            def put(self, b):
                kept.append((b, b.clone()))
        _streamed(m, x, Copies(3))
        for b, at_the_time in kept:
            self.assertTrue(torch.equal(b, at_the_time))

    def test_a_non_finite_logit_is_refused(self):
        net = _Net()
        net.ramp[0, 2, 1, 1, 1] = float("nan")
        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            _streamed(_model(net=net), _volume((29, 11, 17)), _Blocks(3))

    def test_a_stream_that_stops_short_is_not_a_result(self):
        dst = Grid(SRC, spacing=(1.0, 1.0, 1.0))
        labels = stream.Labels(K, SRC, dst, GRIDS["equal"][1], interp="linear", lut=LUT, paint=False,
                               out=torch.zeros(SRC, dtype=torch.uint8))
        labels.put(torch.zeros(K, 28, *SRC[1:]))
        with self.assertRaisesRegex(RuntimeError, "28 of 29 planes"):
            labels.close()

    def test_what_it_cannot_stream_is_named(self):
        m = _model()
        self.assertIsNone(stream.cannot(m))
        m.transpose_forward = (2, 0, 1)
        self.assertIn("transposed", stream.cannot(m))
        m = _model()
        m.fold_params = [None, None]
        self.assertIn("2 folds", stream.cannot(m))
        self.assertIn("sliding window", stream.cannot(object()))

    def test_the_backend_is_the_whole_fields_and_not_the_slabs(self):
        asked = []
        real = stream.backends.select

        def select(name, device, logits_shape, out_shape, **kw):
            asked.append((logits_shape, out_shape))
            return real(name, device, logits_shape, out_shape, **kw)
        dst = Grid((71, 16, 25), spacing=(1.0, 1.0, 1.0))
        with mock.patch.object(stream.backends, "select", select):
            labels = stream.Labels(K, SRC, dst, GRIDS["finer"][1], interp="linear", lut=LUT, paint=False,
                                   out=torch.zeros(dst.shape, dtype=torch.uint8))
            labels.put(torch.zeros(K, 29, *SRC[1:]))
        self.assertEqual(asked, [((K, *SRC), (71, 16, 25))])


GB = 10 ** 9


class WhenAutoStreams(unittest.TestCase):
    TORSO = {"K": 25, "shape": (473, 333, 333), "depth": 128}         # one part of ts.v2:total
    RING, WHOLE = (26 * n * 333 * 333 * 2 for n in (128, 473))

    def test_never_on_a_cpu_nor_where_the_ring_is_no_smaller(self):
        self.assertFalse(stream.choose(device=torch.device("cpu"), **self.TORSO)[0])
        with mock.patch.object(N, "device_budget_bytes", lambda d: 100 * GB):
            for n in (100, 128, 180):                                 # shorter, equal, and not enough longer
                ok, why = stream.choose(device=torch.device("cuda"), **{**self.TORSO, "shape": (n, 333, 333)})
                self.assertFalse(ok)
                self.assertIn("saves nothing", why)

    def test_on_a_card_the_ring_and_a_margin_must_fit(self):
        need = self.RING + 2 * stream.BLOCK_BYTES
        for held, margin in ((0, GB // 2), (8 * GB, 2 * GB)):
            for free, want in ((need + margin, True), (need + margin - 1, False)):
                with mock.patch.object(N, "device_budget_bytes", lambda d: free), \
                        mock.patch.object(N, "device_working_set_bytes", lambda d: held):
                    ok, why = stream.choose(device=torch.device("cuda"), **self.TORSO)
                self.assertEqual(ok, want, why)
                self.assertIn("128 of 473 planes", why)
        with mock.patch.object(N, "device_budget_bytes", lambda d: None):
            self.assertFalse(stream.choose(device=torch.device("cuda"), **self.TORSO)[0])

    def test_on_unified_memory_only_metals_ceiling_refuses(self):
        need = self.RING + 2 * stream.BLOCK_BYTES
        with mock.patch.object(torch.backends.mps, "is_available", lambda: True), \
                mock.patch.object(N, "device_budget_bytes", lambda d: 0):     # a host under pressure
            for left, want in ((need, True), (need - 1, False)):
                with mock.patch.object(N, "metal_ceiling_left_bytes", lambda: left):
                    self.assertEqual(stream.choose(device=torch.device("mps"), **self.TORSO)[0], want)

    def _run(self, fits, streams, *, accumulate="auto", sink=True):
        m, x, blocks = _model(), _volume((40, 6, 10)), _Blocks(3)
        want = _whole(m, x)
        m.accumulate = accumulate
        with mock.patch.object(N, "choose_accumulate", lambda *a, **k: (fits, "the policy")), \
                mock.patch.object(stream, "choose", lambda **k: (streams, "the ring")):
            got = m.predict_logits(x, **({"sink": blocks} if sink else {}))
        self.assertTrue(torch.equal(torch.cat(blocks.got, 1) if got is None else got.cpu(), want))
        return got is None, m.accumulate_choice

    def test_auto_streams_only_when_the_whole_does_not_fit_and_the_ring_does(self):
        self.assertFalse(self._run(True, True)[0])
        self.assertFalse(self._run(False, False)[0])
        streamed, choice = self._run(False, True)
        self.assertTrue(streamed)
        self.assertEqual(choice["where"], "stream")
        self.assertIn("the policy; streamed: the ring", choice["why"])

    def test_streaming_does_not_change_the_batch(self):
        """On CUDA the batch moves labels, so the ring's room must not raise it."""
        for held in (GB // 100, 4 * GB):
            asked = {}
            for how in ("device", "stream"):
                m = _model()
                m.accumulate, m.batch_size = how, "auto"
                real = N.choose_batch

                def spy(policy, **k):
                    k.update(device=torch.device("cuda"), held_bytes=held, budget_bytes=9 * GB)
                    asked[how] = k["accumulator_bytes"], real(policy, **k)
                    return 1, "test"
                with mock.patch.object(N, "choose_batch", spy), \
                        mock.patch.object(N, "choose_accumulate", lambda *a, **k: (True, "test")):
                    m.predict_logits(_volume((40, 6, 10)), sink=_Blocks(3))
            self.assertEqual(asked["device"], asked["stream"])
            self.assertEqual(asked["stream"][0], (K + 1) * 40 * 6 * 10 * 2)

    def test_autos_stream_runs_the_batch_of_the_host_path_it_stands_in_for(self):
        """Whatever batch was asked for: the host loop ignores it, and labels move with it."""
        seen = []

        class Net(_Net):
            def forward(self, x):
                seen.append(x.shape[0])
                return super().forward(x)
        for how, most in (("auto", 1), ("stream", 4)):
            m, seen[:] = _model(batch=4, net=Net()), []
            m.accumulate = how
            with mock.patch.object(N, "choose_accumulate", lambda *a, **k: (False, "no room")), \
                    mock.patch.object(stream, "choose", lambda **k: (True, "room")):
                self.assertIsNone(m.predict_logits(_volume((40, 6, 10)), sink=_Blocks(3)))
            self.assertEqual((max(seen), m.batch_choice["batch"]), (most, most))

    def test_planes_wider_than_half_a_block_are_counted(self):
        K, shape, depth = 118, (900, 1000, 1000), 128                 # 236 MB a plane
        plane = K * 1000 * 1000 * 2
        self.assertEqual(stream.need_bytes(K, shape, depth), stream.ring_bytes(K, shape, depth) + 4 * plane)
        self.assertEqual(stream.need_bytes(**self.TORSO), self.RING + 2 * stream.BLOCK_BYTES)

    def test_a_named_placement_is_kept_and_no_sink_is_no_stream(self):
        self.assertFalse(self._run(False, True, accumulate="host")[0])
        self.assertFalse(self._run(False, True, sink=False)[0])
        self.assertTrue(self._run(True, False, accumulate="stream")[0])


class _BatchNet(_Net):
    """Scores that move with the batch, as real ones do in their last bits on CUDA and on some CPUs."""

    def forward(self, x):
        return super().forward(x) + 0.25 * (x.shape[0] - 1)


class OutOfMemory(unittest.TestCase):
    """The step from the device to the host goes by way of the ring. Every run here ends at batch 1,
    so that is what its scores are held to: compared with a batch of 3 they passed on an M2 and
    failed on one CI machine (2026-12-21)."""

    def _run(self, failing, *, accumulate="device", batch=1, shape=(40, 6, 10)):
        m, x, sink = _model(batch=batch, net=_BatchNet()), _volume(shape), _Blocks(3)
        want = _whole(_model(net=_BatchNet()), x)
        m.accumulate, tried = accumulate, []

        def attempt(real, name):
            def run(*a, **k):
                b = k.get("batch", 1)
                tried.append((name(a), b))
                if (name(a), b) in failing:
                    if name(a) == "stream":
                        sink.put(torch.zeros(1))              # part-way
                    raise RuntimeError("MPS backend out of memory")
                return real(*a, **k)
            return run
        with mock.patch.object(N, "choose_accumulate", lambda p, **k: (p == "device", "test")), \
                mock.patch.object(m, "_accumulate", attempt(m._accumulate, lambda a: "device" if a[3] else "host")), \
                mock.patch.object(stream, "accumulate", attempt(stream.accumulate, lambda a: "stream")), \
                mock.patch.object(stream, "BLOCK_BYTES", 1), \
                warnings.catch_warnings():
            warnings.simplefilter("ignore")
            got = m.predict_logits(x, sink=sink)
        self.assertTrue(torch.equal(torch.cat(sink.got, 1) if got is None else got, want))
        return tried, m.accumulate_choice, sink

    def test_the_device_then_the_ring_then_the_host(self):
        tried, choice, sink = self._run({("device", 1)})
        self.assertEqual(tried, [("device", 1), ("stream", 1)])
        self.assertIn("streamed after an out-of-memory fallback", choice["why"])
        tried, choice, sink = self._run({("device", 1), ("stream", 1)})
        self.assertEqual(tried, [("device", 1), ("stream", 1), ("host", 1)])
        self.assertFalse(choice["on_device"])
        self.assertEqual(sink.got, [])                        # let go before the retry

    def test_a_batch_is_lowered_first_and_a_stream_stays_one(self):
        self.assertEqual(self._run({("device", 3)}, batch=3)[0], [("device", 3), ("device", 1)])
        self.assertEqual(self._run({("stream", 3)}, batch=3, accumulate="stream")[0],
                         [("stream", 3), ("stream", 1)])

    def test_a_batch_then_the_ring_at_batch_1_and_every_failure_is_named(self):
        tried, choice, _ = self._run({("device", 3), ("device", 1)}, batch=3)
        self.assertEqual(tried, [("device", 3), ("device", 1), ("stream", 1)])
        self.assertIn("batch 3, accumulator on cpu", choice["why"])
        self.assertIn("batch 1, accumulator on cpu", choice["why"])
        _, choice, _ = self._run({("device", 1), ("stream", 1)})
        self.assertIn("batch 1, accumulator on cpu", choice["why"])
        self.assertIn("batch 1, streamed on cpu", choice["why"])

    def test_a_ring_that_saves_nothing_is_passed_over(self):
        """As deep as the volume, or so near it that the blocks beside it make up the difference: a
        pass that would run out again (2026-12-22)."""
        for planes in (8, 10):
            self.assertEqual(self._run({("device", 1)}, shape=(planes, 11, 17))[0], [("device", 1), ("host", 1)])


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """A real (tiny, random) nnU-Net folder, and a CT whose model grid is several patches long."""
    pytest.importorskip("dynamic_network_architectures")
    import SimpleITK as sitk
    from test_multifold_surgery import make_model_folder
    folder = make_model_folder(tmp_path_factory.mktemp("tiny"), folds=(0, 1))
    zyx = np.random.default_rng(5).normal(40.0, 60.0, (41, 30, 36)).astype(np.float32)
    ct = sitk.GetImageFromArray(zyx)
    ct.SetSpacing((0.8, 0.8, 1.4))
    return folder, ct


@pytest.mark.parametrize("device", device_names())
@pytest.mark.parametrize("options", [{}, {"interp": "nearest"}], ids=str)
def test_segment_gives_the_same_labels_and_says_where_they_accumulated(options, device, tiny):
    import haversack
    from haversack.ranked import RankedSpec
    folder, ct = tiny
    runs, fields = {}, {}
    dtype = "fp32" if device == "cpu" else "fp16"            # see the host accumulator's test above
    for how in ("device", "stream", "host"):
        runs[how] = haversack.segment(ct, str(folder), device=device, dtype=dtype, accumulate=how, **options,
                                      probabilities=RankedSpec(sink=lambda part, code, h=how: fields.update({h: code})))
    where = {h: r.provenance["models"][0]["accumulate"] for h, r in runs.items()}
    assert where == {"device": "host" if device == "cpu" else "device", "stream": "stream", "host": "host"}
    for how in ("stream", "host"):
        np.testing.assert_array_equal(runs[how].array, runs["device"].array)
        np.testing.assert_array_equal(fields[how].ranks, fields["device"].ranks)
        assert fields[how].meta == fields["device"].meta
    assert len(np.unique(runs["stream"].array)) == 3
    # encoded while the network ran: a time of its own would be that of handing the field over
    timed = {h: any(k.startswith("probabilities:") for k in r.timings) for h, r in runs.items()}
    assert timed == {"device": True, "stream": False, "host": True}
    assert not [d for d in runs["stream"].provenance["deviations"] if "stream" in str(d)]


def test_an_ensemble_asked_to_stream_runs_as_auto_and_says_so(tiny):
    import haversack
    folder, ct = tiny
    got = haversack.segment(ct, str(folder), folds=(0, 1), device="cpu", dtype="fp32", accumulate="stream")
    want = haversack.segment(ct, str(folder), folds=(0, 1), device="cpu", dtype="fp32")
    np.testing.assert_array_equal(got.array, want.array)
    (d,) = [d for d in got.provenance["deviations"] if d["what"] == "accumulator placement"]     # said once
    assert (d["requested"], d["effective"]) == ("stream", "auto") and "ensemble of 2 folds" in d["why"]


def test_a_requested_stream_that_fell_back_to_the_host_says_so(tiny):
    import haversack
    folder, ct = tiny
    want = haversack.segment(ct, str(folder), device="cpu", dtype="fp32", accumulate="host")
    with mock.patch.object(stream, "accumulate", mock.Mock(side_effect=RuntimeError("out of memory"))), \
            warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = haversack.segment(ct, str(folder), device="cpu", dtype="fp32", accumulate="stream")
    np.testing.assert_array_equal(got.array, want.array)
    (d,) = [d for d in got.provenance["deviations"] if d["what"] == "accumulator placement"]
    assert (d["requested"], d["effective"]) == ("stream", "host") and "out of memory" in d["why"]
