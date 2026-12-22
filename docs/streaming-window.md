# Streaming the sliding window: a prototype

*Built and measured 2026-12-21 on branch `claude/streaming-window` (`haversack.stream`), on nnU-Net
2.9.0, rankfield 0.3.12 and labelfield 0.1.5. Opt-in: `segment --accumulate stream`. Nothing chooses
it by itself.*

## What it is for

`TorchModel.predict_logits` holds every class's score at every voxel of the model grid:
`(K + 1) x voxels x 2` bytes. That is 1.6 GB for the 118 classes of `ts.v2:total_fast` on a torso at
3 mm and 2.6 GB for a 25-class part of `ts.v2:total` at 1.5 mm. TotalSegmentator keeps it that small
by splitting `total` into five models. One model holding all 118 classes at 1.5 mm would need 12.5 GB.

The tiles already run in order along z, so a plane is final once the last tile that reaches it has
been added. `stream.stream_logits` keeps a ring one patch deep and hands each finished block on;
`stream.encode` gives the blocks to rankfield's `Encoder`; `stream.restore` paints labels from the
rank field.

## What is exact and what is not

- **The logits are bit for bit `predict_logits`'s**, on the CPU and Metal, over padded and unpadded
  shapes, tile steps 0.5 and 0.8, batches 1 and 3 and several block sizes
  (`tests/test_stream_window.py`). So is the rank field. A `ts.v2:total_fast` store written while
  streaming is byte-identical to today's (M2, an abdominal CT).
- **The labels are not.** They are restored from the rank field, not from the logits:

| Scan and task | Voxels that differ | Lowest Dice | Mean Dice |
|---|---|---|---|
| torso, `total_fast` | 0.0038 % | 0.9975 | 0.9995 |
| torso, `total` | 0.0019 % | 0.9986 | 0.9998 |
| torso, stand-in | 0.0050 % | 0.9959 | 0.9993 |

(A10; one CT, `idc:a05fb365-dfd2-4116-ab8e-a7262d2c169c`, 709 x 768 x 768. The M2's `total` differs by
the same 0.0019 %.)

The *stand-in* is the 3 mm 118-class model run on a 1.5 mm grid, for the memory and time of a model
nobody ships yet. Its labels mean nothing anatomically; only their agreement does.

## Measured

A10 (24 GB), each mode twice, alternated; the second run is shown, because the first one compiles
the rank-field restore kernel (9 to 20 s in a process, once per class count). *GPU memory* is the
most torch reserved during the network.

| Run | Mode | GPU memory | Network | Whole run |
|---|---|---|---|---|
| `total_fast` | today (device) | 7.8 GB | 0.8 s | 35.0 s |
| | stream | 7.1 GB | 1.4 s | 35.0 s |
| `total` | today (device) | 9.7 GB | 37.7 s | 60.6 s |
| | stream | 7.6 GB | 43.7 s | 65.9 s |
| stand-in | today (device) | 15.2 GB | 9.8 s | 43.3 s |
| | today (host) | 2.9 GB, 20.5 GB of RAM | 27.4 s | 63.1 s |
| | stream | 9.4 GB | 11.3 s | 44.2 s |

*Today (host)* then moves the whole field to the card to restore it, which took it to 15.2 GB too.

M2, 16 GB, one run each, on a machine already 13 to 16 GB into swap, so read the times loosely.
*Footprint* is what macOS charges the process, GPU included.

| Run | Mode | Peak footprint | Network | Whole run |
|---|---|---|---|---|
| `total_fast` | today (host) | 7.7 GB (6.6 in the network) | 24.4 s | 51.7 s |
| | today (device) | 6.2 GB | 24.2 s | 46.9 s |
| | stream | 6.5 GB | 26.4 s | 50.7 s |
| `total` | today (host) | 12.1 GB | 1774 s | 1802 s |
| | stream | 8.5 GB | 1822 s | 1840 s |
| stand-in | stream | 10.3 GB | 319 s | 344 s |

The stand-in was not run today's way on the M2: its scores alone are 12.5 GB.

## What it says

- **For one large model it does its job.** 38 % less GPU memory for 2 % more time, and where today's
  path would fall back to host memory, 30 % less time.
- **For today's models it buys little.** On the A10 `total` gives up 9 % of its time for 2 GB.
- **At 3 mm the scores are not what fills a Mac.** When the network starts on that torso the process
  is already at 4.5 GB: 1.7 GB is the full-resolution image, kept to the end of the run, and
  another 1.7 GB is GPU memory that preprocessing has freed and torch still holds. Letting go of the
  image is a separate and probably easier saving.
- **`auto` must not choose this as it stands.** The labels would then depend on how much memory a
  machine had free, and a result's cache key does not say which path ran.

## Next, if it is taken further

1. **Restore the labels from the streamed logits, not from the field.** An output slice needs only
   the two model planes around it, so the restore can run slab by slab beside the network. With the
   coordinate tables built once and sliced, the labels should be today's exactly - then `auto`
   could use streaming wherever the scores do not fit. nnU-Net 2.9's streaming predictor emits its
   labels this way. The rank field would then be encoded only when it is asked for.
2. Ensembles: a ring per fold, or the folds' weights swapped at every row of tiles.
3. A fallback when the ring does not fit; today that run fails with torch's out-of-memory error.
4. A public door in rankfield for restoring a field held in memory; `stream.restore` uses its
   private `_restore_part`. Step 1 would remove the need.

Not streamed, and run as `auto` runs them with a recorded deviation: ensembles, models with
transposed axes, nearest restores (a cascade's crop stage) and nnU-Net's separate-z export.
