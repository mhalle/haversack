# Streaming the sliding window

*Built and measured 2026-12-21 (`haversack.stream`), on nnU-Net 2.9.0, rankfield 0.3.12 and labelfield
0.1.5. `--accumulate auto` uses it when a model's class scores do not all fit on the GPU;
`--accumulate stream` asks for it by name.*

## What it is for

`TorchModel.predict_logits` holds every class's score at every voxel of the model grid:
`(K + 1) x voxels x 2` bytes. That is 1.6 GB for the 118 classes of `ts.v2:total_fast` on a torso at
3 mm and 2.7 GB for a 25-class part of `ts.v2:total` at 1.5 mm. TotalSegmentator keeps it that small
by splitting `total` into five models. One model holding all 118 classes at 1.5 mm would need 12.5 GB.

## How it works

The tiles already run in order along z, so a plane is final once the last tile that reaches it has
been added. `stream.accumulate` keeps a ring one patch deep, adds the same tiles in the same order
and batches as `_accumulate`, and hands each finished block to a `stream.Sink`:

- `stream.Labels` restores labels. An output slice reads the two model planes around it and nothing
  else, so it is painted when the second one is final. It keeps one plane of the last block for the
  slices that straddle two blocks.
- If the run was asked for its rank field, the same block goes to rankfield's streaming `Encoder`.
  Otherwise nothing is encoded.

A union's parts paint over one another, and their background is transparent. So while a part streams,
the output slices it paints over are kept in host memory (one byte a voxel, 0.4 GB for the torso below)
until the part is done. If the attempt runs out of memory they are put back before the next one. Without
that, a voxel the failed attempt had labeled and the retry calls background kept the failed attempt's
label.

## Why the labels are the same

The same as everything on the GPU gives, that is, at the same number of tiles per pass.

- **The scores are bit for bit `predict_logits`'s**: the same additions in the same order.
- **The coordinate tables are built once, for the whole grids, and then sliced.** A block decides
  nothing about where a voxel samples, with what weight, or whether it lies outside the model
  grid. Tables built per block would have to treat a block's edge as if it were the volume's.
- **The backend is the one the whole field would take.** Past a kernel's addressing limit the torch
  backend restores the whole field, and its rounding differs at a near-tie. A block is small enough
  for the kernel, and must not take it.

The first version restored labels from the rank field instead. 0.002 to 0.005 % of a torso's voxels
came out different, so `auto` could not use it: a result would have depended on how much memory the
machine had free, and its cache key does not say which path ran.

- **The batch is the one the whole accumulator would have had.** On CUDA the number of tiles per
  pass moves labels: 4 and 1 give scores that differ in their last bits. A ring leaves room for a
  larger batch, and the first build took it: 0.0036 % of the stand-in's voxels moved. Now
  `choose_batch` is asked about the whole accumulator either way. Where `auto` streams, the batch is
  1 even if `--batch-size` says otherwise, because the host accumulator it replaces always ran 1.

Two differences are older than this work, and are still there. On CUDA, `auto` picks the batch from
free memory, so a card with room (batch 4) and one without (batch 1) can disagree: on an A10, 0.0017 %
of a torso's voxels for `total_fast` and 0.0003 % for `total`. With `--dtype fp32` or `bf16` on Metal,
the host accumulator's labels can differ in a few voxels from the device's: the score is added to an
fp16 sum, which Metal and the CPU round differently. The ring's labels are the device's, so on a Mac
at those precisions `auto` now gives the device's labels where it used to give the host's. In fp16,
the default, all three are the same.

## When `auto` uses it

`stream.choose` is asked after the first patch, and only when the whole accumulator does not fit:

- The ring and the blocks beside it must be smaller than the whole. A scan little longer than a patch
  has nothing to gain.
- On CUDA the ring must fit in the card's free memory, with the margin the whole accumulator is
  held to. If it does not, the scores go to host memory as before.
- On Apple silicon host and GPU share one memory, so a smaller ring is always less to hold. Only
  Metal's own ceiling can refuse it.

A run that runs out of memory with everything on the GPU tries the ring before the host, if the ring
holds less.

## Measured

One CT, `idc:a05fb365-dfd2-4116-ab8e-a7262d2c169c` (709 x 768 x 768, 418 million voxels), fp16.

**Labels.** Streamed against everything on the GPU, 0 voxels differ in every case: `total_fast`,
`total` and the stand-in on an A10; `total_fast` on an M2; and the stand-in with `auto` on an A10
with 9 GB of its memory taken, where it streamed unasked.

**Other scans** (2026-12-22): 15 more pairs of a scan and a task, 9 scans from 12 to 219 million voxels,
CT and MR, slices of 0.8 to 5 mm, from `ts.v2`, `ts.v3`, `moose`, `mrsegmentator` and `totalvibe`, 8 on A10s
and 7 on an M2. 0 voxels differ in all 15, and the rank fields of the 11 pairs where they were compared
are identical. In 3 of them (`moose:clin_ct_ribs`, `totalvibe:body_regions`, `kidney_cysts`) the scan was no
longer than a patch, so the ring held all of it and they say little about streaming.

**A10 (24 GB)**, one run each, in one container per model, each mode asked for by name: with the card
empty, all of these fit, and `auto` would have used `device`. *GPU memory* is the most torch reserved,
restore included. The network column includes the restore when streaming.

| Run | Mode | GPU memory | Host memory | Network | Whole run |
|---|---|---|---|---|---|
| `total_fast` | device | 7.8 GB | 6.9 GB | 1.0 s | 35.8 s |
| | host | 2.3 GB | 9.2 GB | 2.6 s | 36.2 s |
| | stream | 7.1 GB | 6.9 GB | 1.4 s | 34.2 s |
| `total` | device | 9.7 GB | 7.8 GB | 37.4 s | 61.7 s |
| | host | 5.5 GB | 10.8 GB | 66.3 s | 91.3 s |
| | stream | 7.6 GB | 8.1 GB | 38.7 s | 61.7 s |
| stand-in | device | 15.2 GB | 7.3 GB | 9.9 s | 44.8 s |
| | host | 15.2 GB | 20.5 GB | 27.0 s | 61.5 s |
| | stream | 5.8 GB | 7.3 GB | 10.4 s | 44.3 s |

`total_fast` and `total` ran 4 tiles per pass on the device and streamed, 1 on the host; the stand-in
ran 1 throughout. `total`'s device and stream rows were measured again on 2026-12-22, when streaming
began to keep the slices a part paints over; that is the 0.3 GB more of host memory.

**M2, 16 GB**, one run each. *Footprint* is what macOS charges the process, GPU included.

| Run | Mode | Peak footprint | Whole run |
|---|---|---|---|
| `total_fast` | device | 6.2 GB | 46.7 s |
| | host | 7.7 GB | 45.8 s |
| | stream (what `auto` chose) | 6.3 to 6.4 GB | 44 to 45 s |
| stand-in | stream (what `auto` chose) | 8.6 GB | 329 s |

The stand-in was not run any other way on the M2: its scores alone are 12.5 GB. `total` was not run
there on this version; the first one, which also encoded a rank field, took it from 12.1 to 8.5 GB in
about the same 30 minutes.

The *stand-in* is the 3 mm 118-class model run on a 1.5 mm grid, for the memory and time of a model
nobody ships yet. Its labels mean nothing anatomically; only their agreement does.

## Not built

- **Ensembles.** Each fold needs a ring of its own, or the folds' weights swapped at every row of
  tiles. They accumulate as before.
- **Models with transposed axes.** Their planes finish along another axis than the output's slices.
- **Letting go of the input image early.** At 3 mm the scores are not what fills a Mac: when the
  network starts on that torso the process already holds about 5 GB, 1.7 GB of it the
  full-resolution image, kept to the end of the run, and about as much GPU memory that
  preprocessing has freed and torch still holds.
