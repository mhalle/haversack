# What is in this directory

A **ranked segmentation store**: the output *distribution* of one or more segmentation models,
not just the labels they chose. A labelmap answers *which class won*; this keeps the second
answer — *by how much* — for roughly a third of a byte per voxel.

It is a [zarr](https://zarr.dev) v3 hierarchy. Everything below is generic to the format; no
knowledge of the particular images, models, or anatomy is needed to read it.

---

## 1. Layout

```
zarr.json                  root group
parts/
  0/  1/  2/ ...           one group per MODEL that ran (a "part")
      zarr.json            the ranked metadata block for that part  <- read this first
      ranks/               (N, Z, Y, X)  uint8 or uint16
      support/             (N-1, Z, Y, X) uint8
      tail/                (Z, Y, X)     uint8   (may be absent)
      occupancy/           (K, Zb, Yb, Xb) uint8  a skip index; see §7.1 (may be absent)
```

**A part is one softmax, and that is the unit that matters.** The classes within a part competed
in a single normalization; classes in different parts did not. This is not the same as "one
task" — a five-model task like `total` is five separate softmaxes. See §3.1.

Parts are numbered, not named — a name lives in metadata (`part`). Some tasks are a single
model (one part); some composite several models covering different structures.

Read `parts/<i>/zarr.json` → `attributes.duckn.extensions.ranked` before touching the arrays.
It carries `classes`, `depth`, `clip`, `support_max`, `rank_sentinel`, `labels`, and the grid.

---

## 2. The three arrays

These three hold the data. `occupancy`, if present, is a derived skip index and carries no
information of its own — see §7.1; `distance`, if present, is a derived geometric view.

Every array is indexed `[..., Z, Y, X]` in **array order** (slowest axis first).

### `ranks` — who is here, best first

`ranks[j, z, y, x]` is **`class_index + 1`** of the *j*-th best class at that voxel.

- **Plane `j` is a rank, not a class.** `ranks[1]` means "the runner-up *here*", and the
  runner-up is a different class at different voxels. **Ranks are addresses, not values.**
- **`0` means "no class here"** (`rank_sentinel`). The `+1` shift exists because class `0` is
  usually a legitimate class (background), so a bare `0` could not mean "absent".
- **`ranks[0]` is the argmax and never holds the sentinel** — every voxel has a winner.
  Therefore **`ranks[0] - 1` *is* the labelmap**, with no special cases.

### `support` — how far behind, counting up from the clip

`support[j]` describes the class named by `ranks[j+1]` (so `support` has one fewer plane than
`ranks`; there is nothing to store for the winner, which trails by definition by zero).

Convert a stored byte to **logits behind the winner** through the part's level table -
`rankfield.levels(meta)`, 256 float32 values every reader indexes:

```
uniform (format 0.2, or gap_curve = "uniform"):   gap = (1 - s / 255) * range      range = clip
log     (format 0.3 default):                     gap = origin * expm1((1 - s / 255) * log1p(range / origin))
                                                  range = gap_range (64), origin = gap_origin (0.5)
```

- `support == 255` → gap 0 → **tied with the winner**.
- `support == 0` → gap = the range: at the clip (0.2) or the curve's far end (0.3). A kept
  class never stores 0 (the writer clamps to 1); 0 is the sentinel's own byte.

Counting *up from the range* rather than down from the winner is what makes `0` mean "nothing
here" in this array too. The log byte spends its resolution where the argmax is decided:
one step is 0.004 logits at a tie and 0.12 at the clip (uniform: 0.03 everywhere).

### `tail` — what was thrown away

`tail[z,y,x] / support_max` is the fraction of probability mass **outside** the top `N` classes.
Probabilities can be renormalized exactly with `Z = Z_top / (1 - tail)`.

It is often all zeros at useful depths and may be **absent entirely** (`exhaustive: true`, i.e.
`depth >= classes`, or the writer dropped it). Treat a missing `tail` as zero.

### `distance` — where the nearest surface is, in millimeters (optional)

Present only when the store was built with it. One 3-D field on the data grid, like `tail`: the
distance from this voxel to the **nearest surface** — the nearest place the argmax changes,
whichever pair of classes forms it. Two part-block fields decode it, and the array cannot be
read without them:

```python
d_mm = (1 - distance / distance_max) * distance_truncation   # distance_max = on the surface
```

Like `support`, it counts **up** from the far end: `distance_max` is at the surface, `0` is at
or beyond `distance_truncation`. No sign is stored — the field is unsigned magnitude, and
`ranks[0]` already says which side of the surface a voxel is on.

`distance_method` in the part block says how it was measured. `surface`: to the surface itself.
`axis`, or no such key: seeded with distances along the grid axes, which reads too far beside a
slanted surface, by 0.13 voxel on average at 45 degrees and 0.18 on the full diagonal.

**Scope: this is the distance to the nearest surface of the whole labelmap.** It renders the
whole scene, or any single structure, directly. For a **selection** of structures it is a
preview, not the answer: its zero set includes surfaces internal to the selection and surfaces
of everything else. `ranks[0]` and `ranks[1]` can classify the nearest surface (outer boundary
iff exactly one side is selected) for an instant preview-grade mask — but do **not** gate a
sub-voxel shell's opacity with any sampled membership mask: a voxel-quantized gate on a
sub-voxel surface renders as stipple, and no amount of supersampling removes it. The quality
path is to **re-seed**: on the fetched region, seed edges where selection membership flips,
propagate with the Eikonal update, and render that field with no gates anywhere — it is zero
exactly on the selection's boundary. Measured cost: about a second on a lungs-sized crop.

The sub-voxel crossing positions come from this array itself: at a flip edge,
`t = d_a / (d_a + d_b)` with the decoded distances on either side. For a locally planar
surface that is exact — the perpendicular-versus-along-edge cosine cancels in the ratio — so
the reseed needs only `ranks[0]` and `distance`. Where the surface curves within a voxel it is
not: a `surface` layer puts the crossing 0.013 to 0.027 voxel off at the median on 3 mm scans, an
`axis` one 0.003 to 0.011. With an `axis` layer, measured against deficit-derived crossings
on a real five-lobe selection: median 4 µm per edge, 1.4 % of the band moved more than a
tenth of a voxel, and about 1 % of rendered pixels differ, confined to thin seams where a
flip voxel's nearest surface is a different one (a fissure behind it). Seeding from the
deficits (`t = deficit_far / (deficit_far + deficit_near)`, gathered from `ranks`+`support`)
remains the exact option for those seams.

There is deliberately only one field. A second one keyed to the next *logit* rank was tried and
dropped: it measures the level set where `l_winner = l_third`, and since the runner-up is by
definition above the third class, that level set generically sits buried under it — a place no
surface is drawn. Note also that logit order and distance order genuinely disagree, at 9–15 %
of the voxels where both are close: the distance to a class's interface is its deficit divided
by the steepness of that pair's transition, and ranking by deficit ignores the divisor. This
field is immune, being found from the labelmap rather than from a rank.

It is a **derived view, not a replacement for `support`**. Distance says where a surface is;
it cannot say how confident the model was, what the alternatives were, or let you re-decide
after the fact. Everything that needs those still reads the logits. What distance buys is a
shared unit: margins are logits scoped to one softmax and are not comparable across parts, so a
five-part composite can only be combined by paint order — millimeters let the same parts be
combined by nearest surface, and make cross-part geometric questions answerable. It is stored
rather than derived on read because the derivation is **non-local** (a neighborhood of radius
`distance_truncation`, so per-brick derivation needs halos and whole-volume derivation costs
tens of seconds) and easy to get wrong in ways that render plausibly rather than raise.

Three cautions if you compute your own:

- **Find surfaces with the labelmap, not with a rank pair.** Watching the (winner, runner-up)
  pair for a sign change misses every argmax change where the class that overtakes is not the
  local runner-up. `ranks0[a] != ranks0[b]` across an edge is exact.
- **Do not divide the winner's margin by its own gradient.** That field is *folded* — it falls
  to zero at the surface and rises again beyond it — so a difference taken across the crossing
  measures the fold, not the slope, and at a symmetric fold it measures zero. Interpolate the
  *signed* field of the pair that actually swaps.
- **Propagate with an Eikonal (Godunov) update, not min-plus sweeps.** `min(d, neighbor + h)`
  measures a taxicab distance — up to √3 too large off-axis — and the error shades as facets.
  A planar test cannot catch either of the last two; a sphere against its analytic distance
  catches both.

The truncation is set by reconstruction, not by storage: a central difference for a normal
reaches 1.5 voxels and a trilinear corner reaches √3, so at `T` = 1 voxel neither can be
evaluated from the stored field. Two voxels is the floor.

### `neighbor` — what is across the nearest surface (optional)

`(Z, Y, X)` in `ranks`' dtype, as class + 1: the structure on the other side of the surface that
`distance` measures to. It is 0 exactly where `distance` is, never the voxel's own structure, and
1 where that side is background. Present beside a `surface` distance; a store without it lost
nothing else.

With `ranks[0]` it signs the distance for two structures at once, and for any **selection** `S`:

```python
inside, across = isin(ranks[0] - 1, S), isin(neighbor - 1, S)       # where distance > 0
signed_mm = where(inside & ~across, d_mm, where(~inside & across, -d_mm, UNKNOWN))
```

**`UNKNOWN` is common outside, and it is not "far".** The nearest surface is then one the
selection does not own, or one inside it, and all that is known is that the selection's boundary
is at least `d_mm` away. On three 3 mm scans the lookup answered 95 to 100 % of the band inside
most selections (69 % for two touching vertebra groups), but only 45 to 99 % outside. So it is
exact where it answers and quick for a first picture; the re-seed above is still the whole answer.

Do not put `ranks[1]` in its place: the runner-up in logits was a different structure at 17 to
24 % of the band.

### `junction` — where two structures divide a shared surface (optional)

Present only when the store was built with it, beside `distance`. Two arrays and three decode
fields in the part block, and the arrays cannot be read without them:

```
junction        (Z, Y, X)     uint8    signed distance to the interface between the pair
junction_pair   (2, Z, Y, X)  ranks'   the pair, as class + 1, lower class index first

s_mm = (junction - junction_zero) / junction_span * junction_truncation   # only where junction != 0
```

**What it answers that `distance` cannot.** `distance` is the distance to the nearest surface,
whichever it is. Along a **triple line** — where the interface between two structures comes up
to meet the surface against a third label, background included — the nearest surface is the
outer one, so `distance` is silent about where the two structures divide it. A reader deciding
which of the two owns a point on that shared surface then has only the labelmap, which is
voxel-quantized, and draws the division as a staircase. The information exists in the logits:
the margin between the two structures is continuous along the surface, its zero is the true
division at sub-voxel precision, and it continues *past* the surface into the third region as
a virtual sheet. `junction` is that sheet's signed distance, `(l_a - l_b) / |grad (l_a - l_b)|`,
in millimeters, **positive on the side of `junction_pair[0]`**, the lower class index.

**Where it is written.** Only within a few voxels of cells whose eight corners carry three or
more labels — the triple lines. Everywhere else, including along a plain two-structure
interface far from any third region, the byte is 0: there a reader's own pair field (the signed
`distance` of one structure) already places the interface exactly. The array is a set of thin
tubes and compresses to almost nothing.

**How to read it at a surface point.** Take the eight corners of the cell, keep those whose
`junction_pair` is the pair in question (in either order — flip the sign if the order is
reversed), renormalize their trilinear weights, and interpolate `s`. Do *not* interpolate across
corners carrying a different pair. The result is a signed distance along the surface to the
division between the two structures, continuous through the third region, so it can be
filtered at whatever width the display needs — one pixel's footprint — instead of being blended
at the voxel's width, which is a blur when close and nothing when far.

**Two cautions.**

- It is a deficit *difference* over its own gradient, never the winner's margin over its
  gradient: the winner's margin is folded and measures zero at a symmetric fold.
- The gradient is taken from the same two classes at every tap of the stencil, each read from
  that voxel's own rank list, whoever wins there. A class absent from a list is no better than
  the clip, so far from the interface the field saturates at the truncation. That is the
  intended reading: beyond the truncation there is nothing to divide.

### Zero means "nothing here" in every array

That is deliberate and load-bearing — in `distance` too, where 0 means "no surface within the
truncation": an unwritten chunk, a `calloc`'d buffer, a zero-cleared GPU texture, or a sparse
default all decode to the **safe** answer. It is also why the arrays are
tiny — regions where nothing is close to the winner (air, deep interiors) are uniformly zero and
compress away, and empty chunks are not stored at all.

---

## 3. Two different fields come out of the same bytes

This is the one trap in the format. Decoding gives you a per-class value, and there are **two**
of them, differing in exactly one place — the winner's own channel.

```
deficit  d_c = l_c - max_j     l_j      the winner is 0, everyone else negative
margin   m_c = l_c - max_{j!=c} l_j     the winner gets +its lead over the runner-up
```

**Use `deficit` to reconstruct labels.** It is the logits shifted by a per-voxel constant shared
by *every* channel — a gauge transformation — so interpolating it and taking the argmax is
exactly interpolating the logits and taking the argmax.

**Use `margin` to render or mesh one structure.** Its zero level set is that structure's surface,
it is positive inside by however much the class leads, and it has an interior gradient to shade
with. `deficit` is flat zero throughout the interior and has no usable isosurface.

**Do not substitute one for the other.** At voxel centers the winner wins either way, so an
argmax over margins looks correct — and then breaks once any interpolation stencil mixes voxels
with different winners, because the lead is added to a *different* channel at each voxel.
Nearest-neighbor resampling cannot expose this at all, which is how such a bug survives review.

---

### 3.1 A margin is scoped to one softmax

There is no absolute confidence in a class to threshold. Softmax has a gauge freedom — adding a
constant to every logit changes nothing — so only *differences* are identifiable, and every
stored value is a comparison against the classes that competed. "Certainty about the liver" is
always "certainty the liver beats whatever else is here."

**Which softmax is recorded.** Each part's `ranked.softmax` names the normalization its classes
competed in:

```json
"softmax": {"engine": "nnunetv2", "weights": "291", "classes": 25,
            "version": "v2.0.4", "sha256": "...", "folder": "..."}
```

Two parts share a softmax **only if this matches**. Do not infer it from the task name — a task
can be five models — nor from the folder name, which does not identify the weights version
(`Dataset297` ships as both v2.0.0 and v2.0.4 and unpacks to the same folder). `version` may be
`"unknown"` when the weights were installed by something other tha haversack and left no version
sidecar; that is reported rather than guessed, because guessing is wrong in exactly the case
versioning exists for.

**Within one part** the classes partition the volume: every voxel has exactly one winner. So

- a set `S` and its **complement** describe literally one surface — `m_S == -m_complement`,
  exactly, verified to 0.0;
- two disjoint sets never both claim a voxel, and where they touch there is no gap and no
  double claim (though other classes may lie between them, so two *proper* subsets do not in
  general share a surface).

**Across parts nothing enforces any of that.** Each part places its own zero level set against
its own competitors, in its own gauge. Two margins from different parts are not comparable
numbers, so overlaps cannot be arbitrated by confidence — they are resolved by paint order,
which is what `part_order` in the root metadata is for. Measured on a five-part task: 0.010 %
of voxels claimed by two parts, none by three. Small, but it is not zero and nothing makes it
zero.

Practically: compose freely inside a part, and treat any composite spanning parts — or spanning
tasks, which additionally means different grids — as needing an explicit resolution rule.

---

## 4. Decoding

**Never interpolate a stored plane directly.** Plane *j* does not mean a fixed thing across
voxels. Scatter to dense per-class first, then interpolate.

```python
import numpy as np, zarr

g    = zarr.open_group("<this directory>", mode="r")["parts/0"]
meta = g.attrs["duckn"]["extensions"]["ranked"]
K, clip = meta["classes"], meta["clip"]

ranks   = np.asarray(g["ranks"])                    # (N, Z, Y, X)  values are class + 1
support = np.asarray(g["support"])                  # (N-1, Z, Y, X)
from rankfield import levels
lut     = levels(meta)                              # bytes -> logits behind the winner
gap     = lambda s: lut[s]                          # (uniform over the clip for a 0.2 part)

n_rank = ranks.shape[0]
# what a class NOT named at this voxel is worth: the clip, the relevance threshold the
# writer applied (a 0.3 part may name classes further behind than that - a shell class
# keeps its true gap - but nothing unnamed is nearer than the clip)
floor = np.float32(-clip)

# Allocate K+1 channels and scatter with `ranks` UNSHIFTED. Because ranks holds class+1, the
# sentinel 0 lands in scratch channel 0 and every real class lands at class+1. Subtracting 1
# from ranks instead would send the sentinel to index -1, i.e. silently into the LAST class.
full = np.empty((K + 1,) + ranks.shape[1:], np.float32)
full[1:] = floor
for j in range(n_rank - 1, 0, -1):                  # losers first
    np.put_along_axis(full, ranks[j:j+1].astype(np.intp), -gap(support[j-1])[None], axis=0)
np.put_along_axis(full, ranks[0:1].astype(np.intp), 0.0, axis=0)      # winner last
deficit = full[1:]                                  # channel c is class c

labels = ranks[0].astype(np.int64) - 1              # the labelmap: read it, do not re-derive
margin = deficit.copy()                             # margin for every class, everywhere:
lead   = gap(support[0])                            # the winner's lead over the runner-up
np.put_along_axis(margin, labels[None], lead[None], axis=0)
```

Use `put_along_axis`, **not** `putmask` — putmask fills cyclically from a flattened array and
does not align positionally, which silently scrambles the stack.

⚠ **Take the labelmap from `ranks[0]`; do not recover it with `argmax(deficit)`.** The two
disagree at voxels where the runner-up quantized to "tied": one stored step is
`clip / support_max` logits, so `support == support_max` means the true gap was under half of
that — not that it was zero. At such a voxel several classes decode to exactly 0.0, and
`argmax` resolves the tie by lowest class index, which need not be the class that actually won.
Measured on one real store: 506 of 1.43 M voxels had a quantized-tied runner-up, and in 9 of
them `argmax` returned it instead of the stored winner. `ranks[0]` is exact and free.

**Shortcuts that avoid the dense stack entirely:**

- the labelmap is `ranks[0] - 1`; read only that plane;
- one structure's margin needs only the planes where it appears, plus the floor;
- a **union** of classes S has margin `max(d_c for c in S) - max(d_c for c not in S)`, which is
  one pass over the rank planes and never needs all K channels resident.

---

## 5. Labels

`labels` in the part metadata maps **channel index → label id**: `labels[c]` is the id that
channel `c` denotes in whatever labeling scheme the run used. Channel ids are local to a model;
label ids are shared across the store's parts.

```python
label_volume = np.asarray(meta["labels"])[ranks[0].astype(np.int64) - 1]
```

If a `labels_note` field is present, **read it** — it warns where the mapping is not the whole
story (for example, when a downstream step splits a channel spatially, so laterality or a
similar attribute is *not* recoverable from the LUT alone).

`labels_named_by`, when present, is the task whose label map names the part's label ids. It is
the part's own `task` except for a cascade's crop stage, which outputs its own model's classes:
stage 0 of `ts.v2:lung_vessels` is `ts.v2:total_fast`'s 118 classes, where the task's label
map names the fine stage's 5, so value 1 is the spleen in layer 0 and `lung_airways` in layer 1.
A store whose parts follow different class lists declares each one: the seg extension's
`labeling_scheme` is then an array of scheme keys, the task's own first, and each segment's
designation says which it belongs to. Stores written before 2026-09-23 lack the field, and in
them a cascade's crop stage was named from the task's label map, which is wrong: rebuild them.

Human-readable names, when present, are in the root group's
`attributes.duckn.extensions.seg.segments` (duckn seg extension 0.8). Each segment has an
`id`, a `name`, and `label_values`: the values of its part that belong to it, always a list. A
class of the model lists exactly one value. Each part has a background segment (class 0,
`"role": "background"`). The store carries the model's classes and nothing derived from
them: unions such as "lungs" over five lobes are facts about the labeling scheme, the same
for every store a model produces, and are kept outside the store. A part's classes share no
voxel because no two list the same value, and the background is, by definition, where none
of them is.

Stores written before seg 0.8 carry `label_value` (one integer), `background: true`, and
**groups** (`members`, with `disjoint` / `exhaustive` claims), including a `classes_<i>`
partition per part; duckn's reader migrates them, a group becoming a segment that lists its
members' values.

A segment may also carry:

- `layer` — which part owns its voxels: the index into `part_order` (the root's `haversack`
  block), and so the array group `parts/<layer>`; absent means part 0. Two segments with
  different `layer` values came from different softmaxes; see §3.1 before comparing or
  compositing them. **This is this store's reading of `layer`, not duckn's.** duckn's seg
  extension describes one array, where `layer` indexes its `list` axis; the parts here have
  their own grids and crops and cannot share an array, so the `seg` block sits on the root
  group and `layer` names a member of it. duckn does not define that layout yet (its seg
  specification records it as open). Read the block without an array's axes: a reader that
  checks it against one part's axes will refuse it, since no part has a `list` axis.
- `extent` — `[min_i, max_i, min_j, max_j, min_k, max_k]`, **inclusive**, in the array's storage
  order, non-spatial axes not counted. Absent when the class does not appear. Use it to skip
  straight to a structure, and to test truncation as described in §6.

---

## 6. Geometry

Each array carries a `duckn` block in its attributes:

- `space` — the world frame the coordinates are in (e.g. `"left-posterior-superior"`).
- `space_origin` — world coordinates of the **center of voxel `[0,0,0]`**.
- `axes` — one entry per **array** axis, in array order. Each spatial entry's
  `space_direction` is a world-space vector whose **length is that axis's spacing**, so a
  non-axis-aligned (oblique) acquisition is represented exactly. A leading entry of
  `{"kind": "list"}` marks the non-spatial rank axis of a 4-D array.

```python
world = space_origin + sum(index[axis] * space_direction[axis] for spatial axes)
```

**Axis order is never spelled in a key.** It is structural: `axes` has one entry per array
axis, in array order, so any other per-axis list in this file is in that same order. A
referenced grid (e.g. `target_grid`) is written in exactly this vocabulary too — `space`,
`space_origin`, `samples`, `axes` — so one parser handles both.

The part metadata also records the grid the model computed on:

- `model_grid` — the full grid, as a sample count per array axis.
- `envelope` — the sub-box actually stored, as `[min_i, max_i, min_j, max_j, min_k, max_k]`
  with **both bounds inclusive**, the same convention as a segment's `extent` below. It is
  `[0, n_i-1, 0, n_j-1, 0, n_k-1]` when the whole grid is present. **If a minimum is non-zero
  the array is a crop, and its `space_origin` already accounts for the offset** — do not apply
  it twice.
- `brick` — the edge of one occupancy brick, per axis. See §7.1.
- `padded_from`, if present, means voxels outside the original computed region were **filled
  in, not inferred**; the field says what value was used. Those voxels are an assertion, not a
  model output.

Do not trust a nominal spacing field (`nominal_spacing`) as the true grid spacing — it records
what was *requested*. The `space_direction` vectors are the actual geometry; a request of 1.5 mm
routinely lands at 1.504 mm.

### `centering` — what a sample owns, and what a resample must hold fixed

Each spatial axis declares `centering`. It is **not** a statement about where the samples are:
under either value a sample sits at `space_origin + index * space_direction`, and `space_origin`
is the first sample's position either way. It states the array's **extent** — whether the
footprint runs half a voxel past the outermost samples.

| value | meaning | extent along an axis of `n` samples |
|---|---|---|
| `cell` | each sample owns a cell; its position is the cell center | `n * spacing` |
| `node` | samples sit on the cell boundaries | `(n - 1) * spacing` |

That is what a resampler holds fixed, so reading it wrong displaces the volume by half a voxel
— silently, because the sample values are unaffected and only the stated geometry is wrong.

In these stores:

- **`ranks`, `support` and `tail` are `node`** whenever the part's `resample_alignment` is
  `corner`, which is what nnU-Net / TotalSegmentator pipelines use: the forward resample held
  the first and last sample centers, so the spacing is `(n_src - 1) * s_src / (n_model - 1)`
  and voxel 0 did not move. A part aligned `center` is `cell` instead, with spacing
  `n_src * s_src / n_model` and voxel 0 moved in by half the spacing change. An engine whose
  logits are native to an acquired grid — FastSurfer's conformed volume — is `cell` and carries
  no `resample_alignment`, because nothing was resampled.
- **`occupancy` is always `cell`**, whatever the data arrays are. It is a brick summary and a
  brick genuinely owns its box; its `space_origin` already sits at the first brick's center.

`resample_alignment` and `centering` are one fact in two vocabularies — the pipeline's word for
where it aligned samples, and duckn's word for what a sample represents. Both are derived from a
single value when the store is built, so they cannot drift apart; if you ever find them
disagreeing, the store is wrong and `resample_alignment` is the one to trust.

### Is a structure cut off by the field of view?

Each segment carries duckn's `extent`, the inclusive bounding box of its voxels. Compare it
against `model_grid` (mapping through `envelope` if the array is a crop): a structure whose
extent reaches a face of the model grid is **truncated by the acquisition**, and no volume or
area computed from it means anything. This is not a rare edge case — on a chest CT the liver,
kidneys and gallbladder all reach the inferior face, and a structure that looks like it
"disappeared" between two resolutions is usually one that was never wholly in the scan.

---

## 6.1 Where did this come from, and what made it?

The root group carries duckn's `provenance` extension, which is the specified home for both
questions — so a duckn reader finds them where the spec says to look rather than in a field of
ours:

- `sources` — one entry per input, with `identifier`, `doi`, `url`, `description`, `created`.
- `processing` — the steps that produced this store, in order, each naming its `software` (name
  and version) and the `parameters` it ran with. Segmentation and store layout are separate
  steps because they fail independently: a reader doubting a store needs to know which to doubt.
- `attribution` — license and citation.

### What this store deliberately does NOT carry

**The source's DICOM tags.** No patient or study UID, no frame of reference, no manufacturer,
kernel, kVp, slice thickness or pixel spacing. That is duckn's rule for a derived array
(`dicom` extension §10.3) and it is a correctness rule, not tidiness: *this array was not
acquired at 120 kVp with a soft-tissue reconstruction kernel — it was computed.* A segmentation
advertising a reconstruction kernel is describing a scan it is not. Inheritance across a
derivation has no defined semantics either: some attributes survive resampling, some are
invalidated, and an array derived from several sources could inherit contradictory ones.

So the store names its source and stops. `provenance.sources[].identifier` resolves in the
archive it names — a `crdc_series_uuid` for IDC, a `ds<number>/<path>` for OpenNeuro — and that
identifier is what the fetch tooling takes, so the input is re-obtainable from the store alone.

**This costs nothing for a DICOM writer.** Producing a conformant SEG from one of these is a
deliberate construction, not a metadata copy: it mints new instance and series identifiers,
marks the result as derived, references the source instances through DICOM's own mechanisms,
and carries forward Patient and Study — *from the source*, which it must have access to anyway,
not from a stale copy of a header kept here (`dicom` extension §10.4).

`haversack.case_detail` therefore holds only what is not an inherited tag: the case name, and any
cross-reference to an independent artifact — for example an existing published segmentation of
the same source, which nobody could reconstruct from the source header and which a later
comparison needs.

---

## 6.2 The client renderer contract

Eight rules, each purchased with a visible artifact. Reference implementations:
`tools/ranked_render_selection.py` (selection reseed, shell, glass) and
`tools/ranked_render_composite.py` (two stores, two grids, one ray).

1. **No labelmap is ever an opacity mask.** Ranks are addresses: sample nearest, use for
   identity and sign. A membership mask multiplied into sub-voxel opacity renders as stipple
   no supersampling removes.
2. **Sign before you interpolate.** Build `s = member ? +d : -d` at voxel level, THEN
   trilinear. The stored magnitude is folded; interpolating it across a surface erases the
   crossing.
3. **For a selection, reseed - never mask.** Seed edges where selection membership flips,
   crossings from the baked distances (`t = d_a/(d_a+d_b)`), propagate with the Godunov
   update (min-plus is taxicab and shades as facets). ~1 s on a lungs-sized crop; removes
   every gate downstream.
4. **Opacity by analytic per-segment integration.** Point-sampling a feature thinner than a
   few steps makes each pixel's opacity depend on sample phase. The tent/ramp integral with
   `s` linear per segment is closed-form; phase drops out exactly.
5. **Normals from a separately smoothed copy.** Shading moves no geometry, so smooth its
   field freely (bounded by half the thinnest structure); outward normal `-grad s`;
   two-sided for shells.
6. **Identity from a dilated color map, nearest.** The outside half of a shell must know
   which structure it wraps.
7. **Compose across stores in millimeters, per sample, in the world frame the metadata
   declares.** Never resample one store onto another's grid - that is what keeps native
   trees intact inside coarse glass.
8. **Style is functions of `s` and `n`.** Ramp width = antialiased edge; tent = shell;
   Fresnel on `n.v` = glass; specular composited through transmittance but not gated by it,
   normalized per surface. Set operations are field Booleans: union `max`, intersection
   `min`, difference `min(s_A, -s_B)` - exact in sign everywhere, approximate in magnitude
   near the other operand (reseed the composite boundary if magnitude matters). Margins
   never combine across softmaxes.

9. **Where two structures divide a surface they share, read `junction`, never a label.** Along a
   triple line `distance` is silent, and a division decided per cell is the label staircase.
   At the crossing keep the corners carrying the pair (either order; flip the sign for the
   reversed one), renormalize, interpolate the signed distance, and filter it at the
   *display's* width — the pixel's footprint at that depth — so the edge is sharp when close
   and soft when far. Never blend at the voxel's width, which mixes materials no pixel
   straddles.

Marching step is bounded by anatomy, not by shell width: below half the thinnest structure
you must not drop. And everything here reads `ranks[0]` + `distance` + `junction` only; `support`
enters for confidence-graded fill and exact-seam seeding, nothing else.

---

## 7. Storage

zarr v3, one **shard** per array (`sharding_indexed`), 64³ inner chunks, zstd, `fill_value: 0`.
Any zarr v3 reader opens this as an ordinary directory; no special store class is needed.

Consequences worth knowing:

- **Empty inner chunks cost nothing** — the shard index marks them missing. This is why a store
  covering mostly air is small.
- **Partial reads work**: fetch the shard index, then range-read only the inner chunks you want.
  The leading chunk dimension of a 4-D array is `1`, so a chunk never spans the rank axis and
  reading `ranks[0]` alone touches only that plane's chunks.
- Reading progressively deeper is reading more planes in order; a reader may stop early.

### The two `junction` arrays are sharded per slab, not per array

Every other array is one shard (see above). `junction` and `junction_pair` are sharded per
**64-slice slab** along the first axis instead. A whole-array shard can only be written whole,
which means materializing the dense volume; these arrays are almost entirely zero, and they
are computed and written slab by slab precisely so that nothing dense is ever held. A reader
sees no difference except a few more files: absent inner chunks are still absent from each
slab's index, and a whole all-zero slab is not stored at all.

### 7.1 `occupancy` — skipping bricks you do not need

`occupancy[c, bz, by, bx]` is the **maximum** over that brick of class `c`'s support-encoded
deficit. `brick` in the part metadata gives the brick edge in voxels.

```
class c wins somewhere in the brick   <->  occupancy[c] == support_max
c comes within tau of the winner      <->  gap(occupancy[c]) <= tau
```

So a reader after one structure, or one confidence threshold, can skip every brick that fails
the test without opening it. Measured: the median structure occupies **0.7 – 6 %** of bricks,
and the index costs **0.05 – 0.4 %** of the store.

Two properties are load-bearing:

- **Conservative.** A maximum can over-report presence but never miss it, so skipping a brick
  the index rejects is always safe. Verified across every store and structure: zero bricks
  containing a class went unflagged.
- **Independent of storage layout.** `brick` is a declared spatial factor, *not* the chunk or
  shard shape. Rechunking or resharding the data cannot invalidate it. If the brick happens to
  align with the chunk grid the skipping is maximally efficient; if not, the index is still
  correct, only coarser.

It is also a readable duckn array in its own right — a coarse occupancy map, with `space_origin`
shifted by half a brick and `space_direction` scaled by it. One caveat: where the shape is not a
multiple of `brick`, the last brick along that axis is partial, so its true center is nearer than
the uniform grid declares. That is accepted deliberately; this is a conservative index, not a
measurement.

The array is optional. A store without it is complete; a reader without it just does more IO.

---

## 8. Quick sanity checks

If you are unsure a store is intact:

- `ranks[0]` should contain **no zeros** (every voxel has a winner).
- The decoded `deficit` of the winner should be **exactly 0.0** everywhere.
- `argmax(deficit)` should equal `ranks[0] - 1` **except at exact ties** — see the warning in
  §4. A handful of disagreeing voxels is expected and correct; a large fraction is not, and
  points at a wrong `clip`, a mis-scaled `gap`, or an off-by-one in the scatter.
- `support` planes should be mostly `0` (most classes at most voxels are past the clip);
  a nearly-uniform high value suggests the wrong `clip` or a mis-scaled decode.
- `max_tail` in the metadata bounds the worst single voxel's discarded mass; if it is tiny, the
  `tail` array carries almost nothing and can be ignored.

## 9. Precision

Values are quantized to one byte through the level table, and any decoded gap is accurate
to half a step of that table: a 0.2 part's step is `clip / 255` logits everywhere (≈ 0.03 at
`clip = 8`); a 0.3 part's log byte steps 0.004 logits at a tie and 0.12 at the clip. That is
the format's error floor: differences finer than a step are not recoverable, which is why
exact ties appear in decoded output that were not ties in the model's logits. `clip` bounds
what an UNNAMED class can be worth - it decodes to the floor, not to its true value - which
in a 0.2 part is every class more than `clip` behind, and in a 0.3 part only those that win
nowhere in the voxel's 27-neighborhood (a shell class keeps its true gap, however far).


## Viewing a store

`haversack view STORE.duckn[.zip] [...]` serves sdfview's single-file slice preview beside
the store on this machine and opens it (`--no-browser` skips opening the browser; `--port 0` picks a
free port; `/stores` lists every store given). The page is `data/preview.html`, built in the sdfview checkout with
`npm run build:preview` and copied here; it reads a directory store file by file and a zip
by Range request. Undocumented, like the store.


## Ranked format 0.2 (2026-09-05)

Every part's `ranked` block now states `version` (`"0.2"`), `gap_unit` (`"logit"` for a softmax
head: what the gaps, the levels and the clip are measured in, which decides what may be
averaged or compared) and `tail_max`. Three things changed in the bytes:

- a rank whose support byte is 0 (a gap that rounds to the clip) is written as the sentinel,
  since it decoded as absent anyway - the verifier's deep check enforces it;
- the tail is uint16 (`tail_max` 65535), so its quantum is 1/65535 of the mass, and it is
  the mass of everything NOT stored - the classes past the depth and the masked ones alike;
- the union decode has a byte-valued fast path for disjoint groups, bit-identical to the
  general one (and the same one sdfview's decoder has always used).

Every reader (verify, sdfview, the slice preview) refuses a part without the version and the
unit. `tools/ranked_upgrade_format.py STORE...` brings an older store up in place (the tail is
widened exactly; its definition cannot be recomputed without the logits, so an old value is
carried as it was). What truncation costs a two-plane consumer is measured in
rankfield's `rankfield/docs/format.md`: depth 2 moves the interpolated argmax at 2.1 % of boundary
cells against depth 6, depth 3 at 0.08 %.


## Ranked format 0.3 (2026-09-05, rankfield)

The encoding moved into its own library, **rankfield** (`../rankfield`, `rankfield/docs/format.md`
there is the specification): encode, decode, the store-backed restore on torch / Metal /
Triton and the float64 reference, with no serialization of its own. haversack's `ranked.py`
is a shim over it and `ranked_restore.py` reads a store into `rankfield.Part`s. The block
gains `keep`, `gap_curve`, `gap_range` and `gap_origin`; the bytes changed in two ways:

- **`keep: "shell"`.** A class that wins at the voxel or at any of its 26 neighbors is kept
  with its TRUE gap, however far behind; then the non-winners within the clip; kept entries
  are ordered by gap, sentinels last. The clip is a relevance threshold and the floor for
  what is unnamed, no longer a cap on what is stored. Why: flooring a dropped class at
  `-clip` is an upper bound, so the interpolated winner was over-credited at every cell
  where a shell neighbor had been dropped, and thin structures grew - on the torso
  (`total_fast`, 3 mm to 1.5 mm, against the labels the run wrote from its own logits) the
  left 12th rib by 18.8 % at uniform clip 8, with 0.0596 % of all voxels moved. Depth was
  never the cause: depth 16 restored bit-identically to depth 6.
  **`keep: "shell+runner-up"`** (rankfield 0.3.13) is the same rule and one class more: next to a
  boundary the voxel's runner-up is kept too, past the clip if a plane is free, so the winner's
  margin there is its lead over the true second class. The format is still 0.4 and a reader
  needs no change; decode stored gaps at their true value, and never floor them at the clip.
- **`gap_curve: "log"`**, `gap_range` 64, `gap_origin` 0.5: the byte follows a log curve
  over 0..64 logits, 0.004 logits per step at a tie. Every decoder indexes the same
  256-entry float32 table, `rankfield.levels(meta)` (a 0.2 part gets the uniform table over
  its clip from the same call), so numpy, torch, the Metal and Triton kernels and sdfview's
  `levels.js` agree bit for bit.

Measured on that torso, restore vs the run's own labels: **0.0037 % of voxels, worst
structure +0.4 %** (the same rib), 2.08 MB against 1.96 MB for uniform 8, 4.01 MB for uniform
16 (0.0056 % / +2.0 %); companding alone (log or sqrt at a fixed range, no shell) bought
nothing; a shell of every neighbor never exceeded 6 classes, so depth 6 stays the default
(cap 8). The number was reproduced through the product path - `haversack segment ...
-o torso.duckn.zip`, then `haversack restore --spacing 1.5` - on 2026-09-05. A 0.3 store
cannot be produced from 0.2 bytes (the shell's true gaps were never written), so the demo
stores stay 0.2, readable everywhere; new emits write 0.3.



## Ranked format 0.4 (2026-09-07, rankfield 0.2.0)

Tails at more than one temperature. The block is 0.3's, and **with the single tail every
haversack store writes (T = 1) the bytes are 0.3's byte for byte** - a 0.4 part decodes
correctly under the 0.3 rules above, which is why this section adds no decoding rule.

What 0.4 allows is a part that also stores the tail measured at another temperature, beside
the T = 1 plane, because a distillation at T needs the mass the encoding dropped at T and
the T = 1 tail does not give it (at T = 4 a torso store drops 3.4 % of the mass on average).
Such a plane is additional: a reader that wants only the argmax, the labels or the
probabilities at T = 1 reads exactly what it read before and may ignore it. A reader that
finds a temperature it was not given must refuse rather than renormalize with the wrong
tail - `rankfield.tail_at` does.

## Ranked format 0.5 (rankfield)

Bytes, level table and tails are 0.4's. Two things changed, both about a class that is NOT stored
at a voxel, which reads as `-clip` there however far behind it really is:

- **The writer keeps more.** In a cell whose corners have different winners, a class that comes
  near winning somewhere inside is stored at every corner at its true gap, where a plane is free.
  There is one keep rule now, so the block has no `keep`.
- **A reader that interpolates must leave a class out where it is not known.** In each cell a class
  may win only if every corner with any weight stores it, or if it is the stored winner
  (`ranks[0]`) at one of them. `rankfield.restore` does this for a 0.5 part.

Without them a class could win between two others that are far apart, and a small false piece of it
appeared there. On 12 CTs (`total_fast`) 480 such pieces became 14, for 1 % more bytes. **Do not apply the
second rule to a 0.4 part or an older one**: it hides true pieces there. Those are restored as before.


## Restoring from the store

`haversack.ranked_restore.restore(store, grid="input" | mm | Grid, interp="linear" | "nearest",
roi=...)` returns labels on that grid, and `haversack restore STORE -o labels.seg.nrrd` (an
undocumented command, like `view`) writes them in the input's orientation. It is the pipeline's
restore read from the store: at each output voxel the candidates are the classes stored at the
eight surrounding model voxels, each candidate's deficit is interpolated (zero where it won,
minus the gap where it trailed, minus the clip where it is absent) and the largest wins - the
argmax after interpolation, since the deficit is the logits up to a per-voxel constant. Cells
whose eight corners share a winner take that winner outright; only boundary cells pay.

The mapping is the run's own: parts built by haversack 0.6.0 or later carry `frame` (the pipeline's
`Frame.to_meta()`), so output-to-model coordinates are composed exactly as `predict_into` did,
crop included. A part without a frame restores onto grids stated in its own model-grid frame.
Work is bounded by the region asked for: an ROI reads only the model chunks that cover it,
and `roi_of(store, labels)` turns a structure's stored extent into that ROI.

Measured on the torso (`total_fast`, 3 mm to 1.5 mm, 52.5 M voxels, CPU): 10 s linear, 1.6 s
nearest, one structure's box in 0.02 s; 0.06 % of voxels differed from the labels the run wrote
from its live logits under format 0.2 (0.0037 % under 0.3, see above), and none from a numpy
reference restore of the store itself. On a GPU a fused kernel makes the same decisions bit for bit -
Metal on Apple, Triton on CUDA (proved on Modal with `tools/ranked_restore_modal.py`): 0.36 s
(M2) / 0.18 s (A10) for those 52.5 M voxels, 0.6 s / 0.3 s for 177 M at 1 mm.

Three rules a reader of this restore should know (from the 2026-09-05 reviews): a tie after
interpolation - which the support quantum manufactures - goes to the candidate with more
winner mass, then the lower class index, so a model voxel restores to its stored winner;
painting is transparent for the DECISION background (class 0), whatever the LUT maps it to,
as in the pipeline; a store without a frame restores onto grids in its array's own frame,
with the array's true spacing and direction cosines.
