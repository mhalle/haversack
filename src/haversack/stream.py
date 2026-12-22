"""PROTOTYPE (2026-12-21): the sliding window as a stream of finished slices, encoded as it goes.

``TorchModel.predict_logits`` holds every class's score at every voxel of the model grid at once:
``(K + 1) x voxels x 2`` bytes, 2.6 GB for one 25-class part of ``ts.v2:total`` on a torso and
12 GB if one model held all 118 classes at 1.5 mm. Nothing after it needs them together. The
tiles already run in order along the network's first axis, so once the last tile starting at or
before a plane has been added, that plane is final; here a ring one patch deep holds the planes
that are not, and each finished block goes to ``put`` and is forgotten. :func:`encode` gives
them to rankfield's streaming ``Encoder``, and :func:`restore` paints labels from the field it
returns. The logits themselves are bit for bit ``predict_logits``'s (``tests/test_stream_window.py``);
the labels are the rank field's, so near a surface a few differ from the full logits' - which is
why this is opt-in (``accumulate="stream"``) and recorded as a deviation.

Not built: ensembles (each fold needs a ring of its own, or the folds' weights swapped at every
row of tiles), models with transposed axes (the stream would not run along z, which the
encoder needs), nnU-Net's separate-z export (``restore`` interpolates one way on every
axis), and any fallback when the ring itself does not fit. :func:`cannot` names the first three.
"""
from __future__ import annotations

from types import SimpleNamespace

import torch

from . import network


def cannot(model, how) -> str | None:
    """Why ``model``'s logits cannot be streamed to a restore interpolating ``how``; None if they can."""
    if len(model.fold_params) > 1:
        return f"an ensemble of {len(model.fold_params)} folds"
    if tuple(model.transpose_forward) != (0, 1, 2):
        return f"a model with transposed axes {tuple(model.transpose_forward)}"
    if how != "linear":
        return f"a restore that is not linear on every axis ({how})"
    return None


@torch.inference_mode()
def stream_logits(model, x: torch.Tensor, put, *, planes, report=None) -> None:
    """``model.predict_logits(x)``, handed to ``put`` as ``(K, n, Y, X)`` blocks in z order.

    ``planes`` is the most planes in a block, or a function of ``(K, Y, X)`` returning it that is
    asked once the ring and the network are resident. Every block is a tensor of its own: the
    ring is reused at once, and ``put`` may keep what it is given."""
    from acvl_utils.cropping_and_padding.padding import pad_nd_image

    model.to_device()
    x = x.to(model.dtype)
    padded, revert = pad_nd_image(x, model.patch, "constant", {"value": 0}, True, None)
    slicers = model.predictor._internal_get_sliding_window_slicers(padded.shape[1:])
    K, (Z, Y, X), P = model.K, (int(n) for n in padded.shape[1:]), int(model.patch[0])
    z_lo, z_hi, _ = revert[1].indices(Z)
    device = model.device

    first = [model._patch(padded, slicers[0])]       # resident while the batch is chosen, as in _sliding_window
    ring_bytes = (K + 1) * P * Y * X * 2
    model.accumulate_choice = {
        "on_device": True, "where": "stream",
        "why": f"streamed: a ring of {P} of {Z} planes, {ring_bytes / 1e9:.2f} GB of "
               f"{(K + 1) * Z * Y * X * 2 / 1e9:.2f} GB"}
    batch, why = network.choose_batch(
        model.batch_size, device=device, on_device=True,
        held_bytes=network.device_working_set_bytes(device),
        budget_bytes=network.device_budget_bytes(device), accumulator_bytes=ring_bytes)
    model.batch_choice = {"batch": batch, "why": why}
    acc = torch.zeros((K, P, Y, X), dtype=torch.half, device=device)       # plane z lives at z % P
    weight = torch.zeros((P, Y, X), dtype=torch.half, device=device)
    done = 0                                                               # planes handed over
    n_max = None

    def flush(to: int) -> None:
        nonlocal done, n_max
        if n_max is None:
            n_max = int(planes(K, Y, X)) if callable(planes) else int(planes)
        while done < to:
            r = done % P
            n = min(n_max, to - done, P - r)
            block = acc[:, r:r + n] / weight[r:r + n]
            if not network.all_finite(block):
                raise RuntimeError("non-finite logits after accumulation")
            acc[:, r:r + n] = 0
            weight[r:r + n] = 0
            a, b = max(done, z_lo), min(done + n, z_hi)
            if a < b:                                                      # the padding is not the volume's
                put(block[(slice(None), slice(a - done, b - done), *revert[2:])])
            done += n

    def add(pred, sl) -> None:
        z = sl[1].start
        flush(z)                                   # no later tile reaches a plane before this one's first
        r = z % P
        acc[:, r:, sl[2], sl[3]] += pred[:, :P - r]
        weight[r:, sl[2], sl[3]] += model.gaussian[:P - r]
        if r:
            acc[:, :r, sl[2], sl[3]] += pred[:, P - r:]
            weight[:r, sl[2], sl[3]] += model.gaussian[P - r:]

    add(first.pop(), slicers[0])
    rest = slicers[1:]
    if batch == 1:
        for i, sl in enumerate(rest):
            if report is not None:
                report.tick(i + 1, len(slicers))                           # the cancellation point
            pred = model._patch(padded, sl)
            add(pred, sl)
            del pred
    else:
        data = padded.to(device)
        for i in range(0, len(rest), batch):       # the same batches as _accumulate, so the same bits
            if report is not None:
                report.tick(min(i + batch, len(rest)) + 1, len(slicers))
            group = rest[i:i + batch]
            preds = model.net(torch.stack([data[sl] for sl in group]))
            preds *= model.gaussian
            for pred, sl in zip(preds, group):
                add(pred, sl)
            del preds, pred
    flush(Z)


def encode(model, x: torch.Tensor, *, depth: int, clip: float, report=None):
    """The rank field of ``model.predict_logits(x)``, without ever holding those logits."""
    import rankfield as rf
    from rankfield.encode import choose_slab

    enc, budget = None, None

    def planes(K, Y, X):
        # asked with the ring resident: what is left is what the encoder may use. A block is an
        # encoder slab, so that a slab is encoded as it came and not joined from pieces.
        nonlocal enc, budget
        budget = network.ranked_encode_budget(model.device)
        enc = rf.Encoder(depth=depth, clip=clip, memory_budget=budget, planes=int(x.shape[1]))
        return choose_slab(x.shape[1:], K, min(depth, K), 1, budget)

    stream_logits(model, x, lambda block: enc.put(block), planes=planes, report=report)
    return enc.close(), budget


def restore(code, ogrid, mapping, *, lut, paint: bool, out: torch.Tensor) -> None:
    """Labels from the rank field ``code`` into ``out``, as ``to_labels`` paints them from logits.

    rankfield's public ``restore`` starts from a stored part and allocates its own output; this
    needs its per-part step, which is private there. A real version asks rankfield for a door."""
    import dataclasses

    from rankfield.restore import _gpu_kernel, _restore_part
    part = SimpleNamespace(field=dataclasses.replace(code, labels=[int(v) for v in lut]), name="stream")
    gpu = _gpu_kernel(out.device, [part])
    _restore_part(part, ogrid, tuple((0, int(n)) for n in ogrid.shape), "linear",
                  out if gpu else out.numpy(), paint=paint, dev=out.device, slab_voxels=1 << 20,
                  gpu=gpu, mapping=mapping)
