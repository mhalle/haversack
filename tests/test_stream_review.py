"""What the streamed window's own tests would not have noticed breaking (2026-12-22).

A review ran 54 mutants of haversack.stream and what calls it against ``test_stream_window.py`` and
its neighbors, and 36 real ones survived: cancellation while streaming, the envelope's shift (the
one test that asked for an envelope had a CT with no air to cut), a crop stage's forced nearest and
its role, the outputs a forward pass must not run beside, and what the record says of each step
down. Each test here kills at least one of them.
"""
from unittest import mock

import numpy as np
import pytest
import torch

import test_cascade_union as U
import test_patch_output_release as P
import test_stream_window as W
from haversack import network as N, stream
from haversack.grid import Grid
from haversack.progress import CancelToken, Reporter
from haversack.ranked import RankedSpec


@pytest.mark.parametrize("batch", [1, 3])
def test_a_streamed_run_ticks_as_the_whole_one_does_and_can_be_cancelled(batch):
    x, seen = W._volume((40, 6, 10)), {}
    for how in ("device", "stream"):
        m, got = W._model(batch=batch), []
        m.accumulate = how
        with mock.patch.object(N, "choose_accumulate", lambda *a, **k: (True, "test")):
            m.predict_logits(x, sink=W._Blocks(3), report=Reporter(lambda p: got.append((p.step, p.n_steps))))
        seen[how] = got
    assert seen["stream"] == seen["device"] and len(seen["stream"]) >= 3
    token = CancelToken()
    m, sink = W._model(batch=batch), W._Blocks(3)
    m.accumulate = "stream"
    with pytest.raises(Exception) as e:
        m.predict_logits(x, sink=sink, report=Reporter(lambda p: token.cancel(), cancel=token))
    assert "ancel" in type(e.value).__name__ and not sink.closed


@pytest.mark.parametrize("batch", [1, 4])
def test_no_forward_pass_runs_beside_an_earlier_output_while_streaming(batch):
    net = P._Net()
    m = P._model(net, batch_size=batch)
    m.accumulate = "stream"
    assert m.predict_logits(P._volume(), sink=W._Blocks(3)) is None
    assert net.calls >= 3
    # the first patch's too
    assert {j: ks for j, ks in net.held.items() if ks} == {}


def _labels(device="cpu", shape=W.SRC):
    dst = Grid(shape, spacing=(1.0, 1.0, 1.0))
    return stream.Labels(W.K, shape, dst, W.GRIDS["equal"][1], interp="linear", lut=W.LUT, paint=False,
                         out=torch.zeros(shape, dtype=torch.uint8, device=device))


def test_a_block_is_no_larger_than_it_says():
    K, Y, X = W.K, 11, 17
    with mock.patch.object(stream, "BLOCK_BYTES", 7 * K * Y * X * 2):
        assert stream.Sink(_labels()).planes(K, Y, X) == 7
    with mock.patch.object(stream, "BLOCK_BYTES", 1):
        assert stream.Sink(_labels()).planes(K, Y, X) == 1


def test_the_encoder_gets_the_budget_that_is_recorded_and_a_block_is_its_slab():
    from rankfield.encode import choose_slab
    import rankfield
    made, real = [], rankfield.Encoder
    budget = 400_000
    with mock.patch.object(N, "ranked_encode_budget", lambda d: budget), \
            mock.patch.object(rankfield, "Encoder", lambda **k: made.append(k) or real(**k)):
        sink = stream.Sink(_labels(), RankedSpec(sink=None, depth=3, clip=2.0))
        n = sink.planes(W.K, 11, 17)
    assert made[0]["memory_budget"] == sink.budget == budget
    assert n == choose_slab(W.SRC, W.K, 3, 1, budget) and 1 <= n < W.SRC[0]


def test_auto_asks_about_the_ring_this_model_would_hold():
    m, asked = W._model(), []
    m.accumulate = "auto"
    with mock.patch.object(stream, "choose", lambda **k: asked.append(k) or (False, "the ring")):
        m.predict_logits(W._volume((40, 6, 10)), sink=W._Blocks(3))
    assert asked == [{"device": torch.device("cpu"), "K": W.K, "shape": (40, 6, 10), "depth": W.PATCH[0]}]
    assert "; not streamed: the ring" in m.accumulate_choice["why"]


class _StreamedCrop(U._Crop):
    streams, fold_params, transpose_forward = True, [None], (0, 1, 2)

    def predict_logits(self, crop, report=None, sink=None):
        self.accumulate_choice = {"on_device": True, "why": "test", "where": "stream"}
        self.received = crop.clone()
        logits = torch.zeros((2, *crop.shape[1:]))
        logits[0], logits[1][U.BOX] = 1.0, 1.1            # narrow: linear and nearest box it differently
        sink.planes(2, *crop.shape[2:])
        for block in torch.split(logits, 3, 1):
            sink.put(block)
        sink.close()


class _NarrowCrop(U._Crop):
    def predict_logits(self, crop, report=None):
        super().predict_logits(crop)
        logits = torch.zeros((2, *crop.shape[1:]))
        logits[0], logits[1][U.BOX] = 1.0, 1.1
        return logits


class _StreamedPart(U._Streamed):
    def predict_logits(self, crop, report=None, sink=None):
        sink.planes(2, *crop.shape[2:])
        return super().predict_logits(crop, report, sink)


def test_a_streamed_cascade_crops_and_emits_as_the_whole_one_does(tmp_path, monkeypatch):
    runs = {}
    for name, crop_cls, part in (("whole", _NarrowCrop, U._Part), ("stream", _StreamedCrop, _StreamedPart)):
        crop, fields = crop_cls(), {}
        crop.spacing_zyx = (3.0, 3.0, 3.0)
        a = part(U.ORGANS._props, cover=(slice(None),) * 3)
        b = part(U.RIBS._props, cover=(slice(0, 2), slice(None), slice(None)))
        with mock.patch.object(N, "ranked_encode_budget", lambda d: 12345):
            res, _ = U._run(tmp_path, monkeypatch, [crop, a, b], U._spec(), interp="linear",
                            probabilities=RankedSpec(sink=lambda p, c: fields.update({p: c})))
        runs[name] = res, fields
    (w, wf), (s, sf) = runs["whole"], runs["stream"]
    np.testing.assert_array_equal(s.array, w.array)
    assert s.provenance["crops"] == w.provenance["crops"]
    assert list(sf) == list(wf) and len(sf) == 3
    for p in wf:
        assert sf[p].meta == wf[p].meta, p
    assert [f.meta.get("role") for f in sf.values()][0] == "crop"
    assert [m["ranked_encode_budget_bytes"] for m in s.provenance["models"]] == [12345] * 3


def test_a_streamed_part_the_fused_kernel_cannot_take_is_recorded(tmp_path, monkeypatch):
    from haversack import backends
    real = backends.select
    monkeypatch.setattr(stream.backends, "select", lambda *a, **k: real(*a, **k)._replace(fallback="too big"))
    parts = [U._Streamed(p._props, cover=(slice(None),) * 3) for p in (U.ORGANS, U.RIBS)]
    res, _ = U._run(tmp_path, monkeypatch, [_StreamedCrop(), *parts], U._spec())
    (d,) = [d for d in res.provenance["deviations"] if d["what"] == "restore backend"]
    assert (d["effective"], d["why"]) == ("torch", "too big")


def test_a_named_device_that_was_streamed_says_so(tmp_path, monkeypatch):
    parts = [U._Streamed(p._props, cover=(slice(None),) * 3) for p in (U.ORGANS, U.RIBS)]
    res, _ = U._run(tmp_path, monkeypatch, [U._Crop(), *parts], U._spec(), accumulate="device")
    got = {(d["requested"], d["effective"]) for d in res.provenance["deviations"]
           if d["what"] == "accumulator placement"}
    assert ("device", "stream") in got


def test_the_command_line_offers_every_placement():
    import subprocess
    import sys
    out = subprocess.run([sys.executable, "-m", "haversack.cli", "segment", "--help"], capture_output=True, text=True)
    text = "".join(out.stdout.split())
    assert "[" + "|".join(N.ACCUMULATE) + "]" in text, out.stdout[:500] + out.stderr[:500]


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Metal")
def test_on_metal_the_labels_take_the_fused_kernel():
    assert _labels("mps").choice.name == "metal"


def test_a_lut_of_another_length_is_refused():
    with pytest.raises(ValueError, match="K=5"):
        stream.Labels(W.K, W.SRC, Grid(W.SRC, spacing=(1.0,) * 3), W.GRIDS["equal"][1], interp="linear",
                      lut=[0, 1], paint=False, out=torch.zeros(W.SRC, dtype=torch.uint8))


def test_a_reset_lets_the_encoder_go():
    sink = stream.Sink(_labels(), RankedSpec(sink=None, depth=3))
    sink.planes(W.K, 11, 17)
    sink.put(torch.zeros(W.K, 3, 11, 17))
    sink.reset()
    assert sink._encoder is None and sink.budget is None and sink.labels.plane == 0


def test_a_real_envelope_crop_streams_onto_the_same_voxels(tmp_path):
    import SimpleITK as sitk
    import haversack
    from test_multifold_surgery import make_model_folder
    folder = make_model_folder(tmp_path, folds=(0,))
    plans = folder / "plans.json"                         # air must survive the intensity clip to be seen
    text = plans.read_text()
    assert text.count('"percentile_00_5": -50.0') == 1
    plans.write_text(text.replace('"percentile_00_5": -50.0', '"percentile_00_5": -1000.0'))
    zyx = np.full((70, 60, 60), -1000.0, np.float32)
    zyx[38:66, 24:54, 20:50] = np.random.default_rng(5).normal(40.0, 60.0, (28, 30, 30))
    ct = sitk.GetImageFromArray(zyx)
    ct.SetSpacing((0.8, 0.8, 1.4))
    runs, metas = {}, {}
    for how in ("host", "stream"):
        runs[how] = haversack.segment(ct, str(folder), device="cpu", dtype="fp32", accumulate=how, envelope_mm=2.0,
                                      probabilities=RankedSpec(sink=lambda p, c, h=how: metas.update({h: c.meta})))
    start, stop = metas["host"]["envelope"]["start"], metas["host"]["envelope"]["stop"]
    assert min(start) > 0 and metas["stream"] == metas["host"], (start, stop)
    np.testing.assert_array_equal(runs["stream"].array, runs["host"].array)
    assert len(np.unique(runs["host"].array)) >= 2


def test_each_step_down_warns_and_a_requested_stream_says_what_its_ring_is():
    m = W._model()
    m.accumulate = "device"

    def full(*a, **k):
        raise RuntimeError("out of memory")
    with mock.patch.object(N, "choose_accumulate", lambda *a, **k: (True, "test")), \
            mock.patch.object(m, "_accumulate", full), \
            mock.patch.object(stream, "BLOCK_BYTES", 1), pytest.warns(UserWarning, match="streaming instead"):
        m.predict_logits(W._volume((40, 6, 10)), sink=W._Blocks(3))
    m = W._model()
    W._streamed(m, W._volume((40, 6, 10)), W._Blocks(3))
    assert m.accumulate_choice["why"].startswith("requested: ")


def test_progress_and_deviations_name_the_stream_once(tmp_path, monkeypatch):
    from haversack import backends
    real, seen = backends.select, []
    monkeypatch.setattr(stream.backends, "select", lambda *a, **k: real(*a, **k)._replace(fallback="too big"))
    parts = [U._Streamed(p._props, cover=(slice(None),) * 3) for p in (U.ORGANS, U.RIBS)]
    res, _ = U._run(tmp_path, monkeypatch, [_StreamedCrop(), *parts], U._spec(), progress=seen.append)
    said = [p.detail for p in seen if p.stage == "restore"]
    assert "stream accumulator" in said and "torch backend: too big" in said
    assert len([d for d in res.provenance["deviations"] if d["what"] == "restore backend"]) == 1


def test_a_slice_across_two_blocks_is_restored_from_two_planes():
    dst, seen = Grid((71, 16, 25), spacing=(1.0, 1.0, 1.0)), []
    labels = stream.Labels(W.K, W.SRC, dst, W.GRIDS["finer"][1], interp="linear", lut=W.LUT, paint=False,
                           out=torch.zeros(dst.shape, dtype=torch.uint8))
    real = labels.choice.module.run
    with mock.patch.object(labels.choice.module, "run", lambda x, *a, **k: seen.append(x.shape[1]) or real(x, *a, **k)):
        for block in torch.split(torch.zeros(W.K, *W.SRC), [10, 10, 9], 1):
            labels.put(block)
    assert seen == [10, 2, 10, 2, 9]


def test_a_sink_closed_early_refuses():
    sink = stream.Sink(_labels())
    sink.put(torch.zeros(W.K, 28, 11, 17))
    with pytest.raises(RuntimeError, match="28 of 29 planes"):
        sink.close()


def test_dividing_a_block_costs_a_block_and_not_a_ring():
    from torch.utils._python_dispatch import TorchDispatchMode
    made = []

    class Spy(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if func.overloadpacket.__name__ == "div" and isinstance(out, torch.Tensor):
                made.append(out.numel())
            return out
    m, x = W._model(), W._volume((40, 6, 10))
    m.accumulate = "stream"
    with Spy():
        m.predict_logits(x, sink=W._Blocks(2))
    assert made and max(made) == W.K * 2 * 6 * 10
