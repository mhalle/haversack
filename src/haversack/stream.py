"""The sliding window as a stream of finished slices, so the class scores are never held whole.

``TorchModel.predict_logits`` holds every class's score at every voxel of the model grid at once:
``(K + 1) x voxels x 2`` bytes, 2.7 GB for one 25-class part of ``ts.v2:total`` on a torso and
12.5 GB if one model held all 118 classes at 1.5 mm. Nothing after it needs them together. The
tiles already run in order along the network's first axis, so once the last tile starting at or
before a plane has been added, that plane is final; here a ring one patch deep holds the planes
that are not (:func:`accumulate`), and each finished block goes to a :class:`Sink` and is
forgotten. The sink restores labels from it (:class:`Labels`) and, when the run was asked for its
rank field, hands it to rankfield's streaming ``Encoder``.

**The labels are those of the whole field accumulated on the device, voxel for voxel**
(2026-12-21), at the same batch; and those of the host's, at the default precision. An output slice
reads the two model planes around it and nothing else, so it can be painted as soon as the second
is final. What keeps it exact is that the coordinate tables are built once for the whole grids and
then sliced: the slab decides nothing about where a voxel samples, with what weight, or whether it
lies outside the model grid. The first prototype restored from the rank field instead, and
0.002-0.005 % of a torso's voxels came out different.

The batch is not the ring's to choose either: on CUDA it moves labels, so it is the one the path
it stands in for would have had (``TorchModel._sliding_window``).

That is why ``accumulate="auto"`` may choose this where the whole accumulator does not fit: a
result's cache key does not say how much memory the machine had free. :func:`choose` is the rule
and :func:`cannot` names what is not built: ensembles (each fold needs a ring of its own, or the
folds' weights swapped at every row of tiles) and models with transposed axes (their planes finish
along another axis than the output's slices).
"""
from __future__ import annotations

import dataclasses

import numpy as np
import torch

from . import backends, network
from .restore import transparency_mask
from .tables import build_tables

#: The most bytes of finished scores handed over at once when only labels are wanted. A block is
#: copied out of the ring, so it is memory on top of it. Chosen small, not measured against others.
BLOCK_BYTES = 256 << 20


def cannot(model) -> str | None:
    """Why ``model``'s scores cannot be streamed, or None if they can."""
    if not getattr(model, "streams", False):
        return "a model without haversack's own sliding window"
    if len(model.fold_params) > 1:
        return f"an ensemble of {len(model.fold_params)} folds"
    if tuple(model.transpose_forward) != (0, 1, 2):
        return f"a model with transposed axes {tuple(model.transpose_forward)}"
    return None


def ring_bytes(K: int, shape, depth: int) -> int:
    """What the ring holds: K channels and the weight map, ``depth`` planes of ``shape``, fp16."""
    return network.accumulator_bytes(K, (depth, *shape[1:]))


def need_bytes(K: int, shape, depth: int) -> int:
    """The ring and what is held beside it: a finished block and the sum it was divided from, or,
    where one plane is over half a block, the plane kept from the last block and the pair joined
    from it (measured on Metal, 2026-12-22: 10 MiB for 2.5 MiB planes and blocks of one)."""
    return ring_bytes(K, shape, depth) + max(2 * BLOCK_BYTES, 4 * K * int(shape[1]) * int(shape[2]) * 2)


def saves(K: int, shape, depth: int) -> bool:
    """Whether streaming holds less than the whole accumulator does."""
    return need_bytes(K, shape, depth) < network.accumulator_bytes(K, shape)


def choose(*, device: torch.device, K: int, shape, depth: int) -> tuple[bool, str]:
    """Whether ``"auto"``, having found that the whole accumulator does not fit on ``device``,
    streams instead of accumulating on the host. Returns ``(stream, why)``; asked after the first
    patch, like :func:`~haversack.network.choose_accumulate`, so the network is resident.

    On unified memory (MPS) the host's accumulator is the same RAM, so a ring that is smaller
    than the field is less to hold wherever it lives, and only Metal's own ceiling can refuse
    it. On CUDA the ring takes card memory the host path would not, until that path moves the
    whole field over to restore it; so the ring must fit what is free, with the margin the
    whole accumulator is held to."""
    ring, whole = ring_bytes(K, shape, depth), network.accumulator_bytes(K, shape)
    need = need_bytes(K, shape, depth)
    sizes = f"a ring of {min(depth, shape[0])} of {shape[0]} planes, {ring / 1e9:.2f} GB of {whole / 1e9:.2f} GB"
    if device.type not in ("mps", "cuda"):
        return False, f"{device.type} device: nothing to spare by streaming"
    if not saves(K, shape, depth):
        return False, f"{sizes}, saves nothing"
    if device.type == "mps":
        if not torch.backends.mps.is_available():
            return False, "no device budget reported"
        free, margin = network.metal_ceiling_left_bytes(), 0
    else:
        free = network.device_budget_bytes(device)
        if free is None:
            return False, "no device budget reported"
        margin = max(int(0.5e9), int(0.25 * (network.device_working_set_bytes(device) or 0)))
    fits = need + margin <= free
    return fits, f"{sizes}, {'fits' if fits else 'does not fit'} in {free / 1e9:.2f} GB free on {device}"


class Labels:
    """``to_labels(logits, ogrid, mapping, interp=, outside="background", lut=, paint=, out=)``,
    given the logits a block of planes at a time, in order.

    The backend is the one the whole field would take: past a kernel's addressing limit the
    torch backend restores it, whose rounding differs at a near-tie, and a slab that the kernel
    could take must not decide otherwise."""

    def __init__(self, K: int, src_shape, ogrid, mapping, *, interp, lut, paint: bool, out: torch.Tensor):
        self.src_shape = tuple(int(n) for n in src_shape)
        self.tables = build_tables(ogrid.shape, self.src_shape, mapping, interp=interp, outside="background")
        self.choice = backends.select("auto", out.device, (int(K), *self.src_shape), tuple(ogrid.shape))
        self.lut = np.asarray(lut, dtype=np.int64).reshape(-1)
        if self.lut.shape[0] != K:
            raise ValueError(f"lut must have K={K} entries; got {self.lut.shape[0]}")
        if self.lut.min() < 0:
            raise ValueError("labels must be non-negative")
        if self.lut.max() > torch.iinfo(out.dtype).max:                 # it would wrap
            raise ValueError(f"label {self.lut.max()} does not fit {out.dtype}")
        self.paint, self.out, self._under = bool(paint), out, []
        self.reset()

    def reset(self) -> None:
        """Start over at the first plane, as if nothing had been painted. A union's background is
        transparent, so without the slices kept from under it (``_under``, in host memory) a
        voxel this attempt had labeled and the next one calls background would keep the label;
        and the next one's scores can differ in their last bits, by their batch or by where they
        accumulate (2026-12-22). Painted opaque, every voxel is written again."""
        for r0, was in self._under:
            self.out[r0:r0 + was.shape[0]] = was.to(self.out.device)
        self._under = []
        self.plane, self.row, self.last = 0, 0, None

    def put(self, block: torch.Tensor) -> None:
        a, b = self.plane, self.plane + int(block.shape[1])
        tz = self.tables[0]
        # i1 never falls (a Mapping cannot flip), and an output slice is ready once i1 is here -
        # an outside one too, whose i1 is a valid index that nothing reads
        r0, r1 = self.row, int(np.searchsorted(tz.i1, b, side="left"))
        split = np.flatnonzero((tz.i0[r0:r1] >= 0) & (tz.i0[r0:r1] < a))   # these straddle the last block's end
        s = r0 + (int(split[-1]) + 1 if split.size else 0)
        if self.paint and r1 > r0:
            self._under.append((r0, self.out[r0:r1].to("cpu", copy=True)))
        if s > r0:
            self._run(torch.cat((self.last, block[:, :1]), 1), a - 1, r0, s)
        if r1 > s:
            self._run(block, a, s, r1)
        self.plane, self.row = b, r1
        self.last = block[:, -1:].clone() if b < self.src_shape[0] else None

    def _run(self, logits: torch.Tensor, base: int, r0: int, r1: int) -> None:
        tz, ty, tx = self.tables
        i0 = tz.i0[r0:r1]
        part = dataclasses.replace(tz, i0=np.where(i0 < 0, i0, i0 - base).astype(np.int32),
                                   i1=(tz.i1[r0:r1] - base).astype(np.int32), f=tz.f[r0:r1], f64=tz.f64[r0:r1])
        self.choice.module.run(logits, self.out[r0:r1], (part, ty, tx), self.lut.astype(np.int32), mode="argmax",
                               paint=self.paint, skip=transparency_mask(self.lut), background=0, threshold=0.0)

    def close(self) -> None:
        if self.plane != self.src_shape[0] or self.row != self.out.shape[0]:
            raise RuntimeError(f"streamed {self.plane} of {self.src_shape[0]} planes and "
                               f"{self.row} of {self.out.shape[0]} output slices")
        self._under = []


class Sink:
    """Where finished blocks go: ``labels`` (a :class:`Labels`), and, when ``spec`` (a
    :class:`~haversack.ranked.RankedSpec`) asks for the run's output distribution, the rank field.

    After a streamed run ``code`` is that field and ``budget`` the bytes its encoder was given;
    both are None when no field was asked for. ``reset`` lets go of what an attempt that ran out
    of memory left, and the same sink takes the next one."""

    def __init__(self, labels: Labels, spec=None):
        self.labels, self.spec = labels, spec
        self.reset()

    def reset(self) -> None:
        self.labels.reset()
        self._encoder = self.code = self.budget = None

    def planes(self, K: int, Y: int, X: int) -> int:
        """The most planes in a block; asked once an attempt, with the ring and network resident."""
        if self.spec is None:
            return max(1, BLOCK_BYTES // (K * Y * X * 2))
        import rankfield as rf
        from rankfield.encode import choose_slab
        # what is left is what the encoder may use. A block is an encoder slab, so that a slab
        # is encoded as it came and not joined from pieces
        shape = self.labels.src_shape
        self.budget = network.ranked_encode_budget(self.labels.out.device)
        self._encoder = rf.Encoder(depth=self.spec.depth, clip=self.spec.clip, memory_budget=self.budget,
                                   planes=shape[0])
        return choose_slab(shape, K, min(self.spec.depth, K), 1, self.budget)

    def put(self, block: torch.Tensor) -> None:
        self.labels.put(block)
        if self._encoder is not None:
            self._encoder.put(block)

    def close(self) -> None:
        if self._encoder is not None:
            self.code, self._encoder = self._encoder.close(), None
        self.labels.close()                 # last: until here a failure can still be undone


@torch.inference_mode()
def accumulate(model, padded: torch.Tensor, slicers, first: list, sink, revert, *, batch: int = 1,
               report=None) -> None:
    """``model._accumulate`` on the device, with the finished planes handed to ``sink`` as
    ``(K, n, Y, X)`` blocks in z order, the padding (``revert``, of the volume's axes) cut away.

    ``first`` is the first patch's output in a list that this empties (see ``_accumulate``). The
    same tiles are added in the same order and batches, so a block's bits are the whole
    accumulator's. Every block is a tensor of its own: the ring is reused at once, and ``sink``
    may keep what it is given."""
    K, (Z, Y, X) = model.K, (int(n) for n in padded.shape[1:])
    P = int(model.patch[0])
    z_lo, z_hi, _ = revert[0].indices(Z)
    acc = torch.zeros((K, P, Y, X), dtype=torch.half, device=model.device)       # plane z lives at z % P
    weight = torch.zeros((P, Y, X), dtype=torch.half, device=model.device)
    n_max = max(1, int(sink.planes(K, Y, X)))
    done = 0                                                                     # planes handed over

    def flush(to: int) -> None:
        nonlocal done
        while done < to:
            r = done % P
            n = min(n_max, to - done, P - r)
            block = acc[:, r:r + n] / weight[r:r + n]
            if not network.all_finite(block):
                raise RuntimeError("non-finite logits after accumulation")
            acc[:, r:r + n] = 0
            weight[r:r + n] = 0
            a, b = max(done, z_lo), min(done + n, z_hi)
            if a < b:                                                            # the padding is not the volume's
                sink.put(block[(slice(None), slice(a - done, b - done), *revert[1:])])
            done += n

    def add(pred, sl) -> None:
        z = sl[1].start
        flush(z)                                         # no later tile reaches a plane before this one's first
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
                report.tick(i + 1, len(slicers))                                 # the cancellation point
            pred = model._patch(padded, sl)
            add(pred, sl)
            del pred
    else:
        data = padded.to(model.device)
        for i in range(0, len(rest), batch):
            if report is not None:
                report.tick(min(i + batch, len(rest)) + 1, len(slicers))
            group = rest[i:i + batch]
            preds = model.net(torch.stack([data[sl] for sl in group]))
            preds *= model.gaussian
            for pred, sl in zip(preds, group):
                add(pred, sl)
            del preds, pred
    flush(Z)
    sink.close()
