"""Build a duckn store from a `ranked_emit.py` / `ranked_emit_fastsurfer.py` output directory.

The emit step records `frame.to_meta()` (nnU-Net path) or the conformed `source_grid`
(FastSurfer) into every part, so the canonical geometry is stated rather than re-derived and
there is nothing here that could disagree with the run.

What still has to be computed, for the nnU-Net path only, is the model grid's TRUE spacing.
`frame.model_spacing` is the nominal request and haversack documents it as informational; under the
corner rule the grid actually lands at (n_src-1)*s_src/(n_model-1) - 1.504063 where 1.5 was
asked for, in one measured case. Using the nominal value misplaces the far edge by over a
millimeter.

usage: uv run python tools/ranked_build_store.py RANKED_DIR OUT.duckn CASE [all|last]

The last argument selects which emitted parts to keep, and matters only for CASCADE tasks. A
cascade emits one part per stage: a coarse stage that finds the region of interest, then a fine
stage that segments it. `last` keeps only the fine stage - what the task name actually denotes -
and is the sensible default for a store meant to be read as "the X segmentation". `all` keeps
every stage, which is what a cascade replay needs but makes, for example, a `lung_vessels` store
that is mostly a 118-class copy of `total_fast`'s model. Multi-model (non-cascade) tasks are
unaffected: their parts are complementary, not sequential, so `last` would silently discard
four fifths of the task.
"""
import json
import sys
import re
from pathlib import Path

import numpy as np
from rankfield import levels as rf_levels
import zarr

from haversack.ranked_store import (brick_attrs, grid_attrs, grid_reference, open_store,
                                    part_attrs, root_attrs, segment, segmentation)

# Stores carry the model's classes and nothing derived from them (duckn seg 0.8). Until
# 0.8 this builder also wrote named unions - "lungs" over TotalSegmentator's five lobes, a
# vertebral column, FastSurfer's subcortical sets - and a partition group per part, with
# `disjoint` and `exhaustive` claims. Those are facts about a labeling scheme, the same for
# every store a model produces, and seg 0.8 moves them to a document outside the store,
# keyed by the scheme. What 0.8 does not need said at all: a part's classes are disjoint
# because no two list the same value, and they exhaust the model's domain because the
# background role means "none of the described structures is here".

#: Every group id the builder EVER generated, across every engine. Kept so that a tool
#: reading an older store can tell a generated group from one a user authored.
GENERATED_GROUP_IDS = frozenset({
    "g_subcortical_left", "g_subcortical_right", "g_cortex", "g_cerebellum", "g_ventricles",
    "g_lungs", "g_spine"})


#: Catalogs added after 0.11.0 stopped accepting bare task names: no store names a task of
#: theirs bare, so a bare name in a store's metadata is never resolved into one.
CATALOGS_AFTER_BARE_NAMES = frozenset({"ts.v3"})


def _ts_names(task):
    """TotalSegmentator label id -> name, from the installed catalog.

    Read from the task spec rather than a checked-in table: a copied label map is a snapshot
    that goes stale silently when the catalog moves, and a wrong name on a segment is the kind
    of error nothing downstream catches.
    """
    from haversack.tasks import _resolve_spec
    name, cat = _qualified(task)
    return dict(_resolve_spec(name, cat).label_map)


def _qualified(task):
    """``(canonical name, catalog)`` for a task as a store's metadata spells it."""
    from haversack.ecosystems import RENAMED_ECOSYSTEMS, EcosystemCatalog
    from haversack.weights import as_store
    store = as_store(None, layout="ts")
    cat = EcosystemCatalog(root=store.root)
    # A store's metadata records the task as it was named when the store was written. Before
    # 0.11.0 that was `ts:total_fast`, or a bare `total_fast` meaning the one catalog that
    # offered it; the catalog refuses both forms now, so read them the way they were written.
    name = str(task)
    eco, sep, short = name.partition(":")
    if sep and eco in RENAMED_ECOSYSTEMS:
        name = f"{RENAMED_ECOSYSTEMS[eco]}:{short}"
    elif not sep:
        # a bare name was last written before 0.11.0, so never by a catalog added since -
        # ts.v3 (2026-09-21) reuses ts.v2's task names and would make every one ambiguous
        found = [n for n in cat.names() if n.partition(":")[2] == name
                 and n.partition(":")[0] not in CATALOGS_AFTER_BARE_NAMES]
        if len(found) == 1:
            name = found[0]
    return name, cat


def scheme_for(engine, task):
    """``(scheme, code_of)`` for a store of ``task``: the duckn labeling scheme it declares
    (``ModelEcosystem.labeling_scheme``) and ``code_of(value, name)``, the scheme's code for a
    class or None where it has no exact one (``ModelEcosystem.scheme_code``). ``(None, None)``
    when there is no scheme to declare: an ecosystem with no published class list, or a task
    the catalog cannot place. That is an honest answer - the store then declares none - so
    nothing here raises. Which classes a scheme covers, and how it spells them, is the
    ecosystem's judgment; the builder knows nothing of catalogs."""
    try:
        # Every catalog this build KNOWS, not the ones this machine serves: which scheme a
        # class list belongs to is a fact about the catalog, and a store built where an
        # engine is switched off must not lose it.
        from haversack.ecosystems import EcosystemCatalog, known_ecosystems
        name, _served = _qualified(task)
        eco, short, _canonical, _version = EcosystemCatalog(known_ecosystems()).resolve(name)
        scheme = eco.labeling_scheme(short)
        if scheme is None:
            return None, None
        return scheme, lambda value, label: eco.scheme_code(short, value, label)
    except Exception:                              # noqa: BLE001 - no scheme is a valid store
        return None, None


CASCADE_STAGE = re.compile(r"(?P<task>.+):s(?P<stage>\d+)")   # a crop stage: `<task>:s<i>`


def stage_task(task, stage):
    """The task whose label map names crop stage ``stage`` of cascade ``task``, qualified -
    ``ts.v2:total_fast`` for stage 0 of ``ts.v2:lung_vessels`` - or None where the catalog
    cannot say (``EcosystemCatalog.stage_task``). For emits written before parts recorded
    their ``labels_named_by``."""
    try:
        from haversack.ecosystems import EcosystemCatalog, known_ecosystems
        name, _served = _qualified(task)
        return EcosystemCatalog(known_ecosystems()).stage_task(name, int(stage))
    except Exception:                              # noqa: BLE001 - unnamed, never misnamed
        return None


def label_task_of(name, part, last, task=None):
    """The task whose label map names part ``name``'s label values; ``task`` is the run's.

    A task's own parts carry its classes, but a cascade's crop stage carries its own model's -
    stage 0 of ``lung_vessels`` is ``total_fast``'s 118 classes, not the 5 the task's label
    map names - and a store that named them from the task called the spleen `lung_airways`.
    The emit records it as ``labels_named_by`` (None where no task names the stage), and the
    store's part block keeps it, so a reader need not re-derive it. An older emit
    did not, and its crop stages are recognized by name, ``<task>:s<i>``, anywhere but last:
    the final stage is always emitted last, and was once named ``:s<i>`` too."""
    if "labels_named_by" in part:
        return part["labels_named_by"]
    m = CASCADE_STAGE.fullmatch(name)
    if m and not last:
        return stage_task(m["task"], m["stage"])
    # the run's task when the part does not restate it: FastSurfer's emit never does, and
    # reading the part alone left every FastSurfer store unnamed (review, 2026-09-23)
    return part.get("task", task)


def names_for(engine, task, allow_unnamed=False, say=None):
    """Label id -> name. The engines do not share a label namespace: nnunetv2 parts carry the
    ecosystem's ids, FastSurfer carries FreeSurfer aparc+aseg ids.

    RAISES by default when the lookup fails. It degraded silently once - a changed FastSurfer
    LUT path renamed all 78 brain segments to `label_<id>` while the build reported success -
    and an unnamed store is not a smaller store, it is a wrong one that looks finished. Pass
    `allow_unnamed` to build anyway, deliberately.
    """
    if say is None:
        say = lambda *a, **k: print(*a, file=sys.stderr, flush=True)   # noqa: E731
    try:
        # The engine names its own labels when they are in ITS namespace
        # (FastSurfer carries FreeSurfer aparc+aseg ids, which no catalog knows);
        # otherwise the labels are the ecosystem's and the catalog names them.
        # Asked of the registry rather than branched on here, so a second engine
        # with its own numbering is a field on its row, not a case in this line.
        # Imported HERE, not at module scope: the registry pulls `schemas`, and with it
        # pydantic, into a toolchain that otherwise needs only numpy/rankfield/zarr.
        from haversack.engines import registry as _registry
        thunk = _registry.ENGINES.get(engine).label_names if engine in _registry.ENGINES else None
        names = thunk(task) if thunk is not None else _ts_names(task)
    except Exception as exc:                       # noqa: BLE001 - any import/catalog problem
        msg = (f"no label names for engine={engine!r} task={task!r} "
               f"({exc.__class__.__name__}: {exc})")
        if not allow_unnamed:
            raise SystemExit(
                f"{msg}\n  The catalog or engine package is not importable from this "
                f"environment.\n  Fix the environment, or pass --allow-unnamed to accept "
                f"label_<id> segment names.") from exc
        say(f"  ! {msg}; segments will be named label_<id>")
        return {}
    if not names:
        if not allow_unnamed:
            raise SystemExit(f"label map for {task!r} is empty - refusing to build a store "
                             "whose segments would all be label_<id>")
        say(f"  ! empty label map for {task!r}")
    return names


# haversack names the forward resample by where it aligns samples; duckn names the same fact by
# what a sample represents. They are one decision under two vocabularies, so the store derives
# duckn's word from haversack's rather than stating it twice and letting the two drift.
CENTERING = {"corner": "node", "center": "cell"}


def geometry(part):
    """(true spacing zyx, first-voxel-center origin xyz, direction, centering) of the array.

    Two engines record their geometry differently, because their grids arise differently.
    FastSurfer states its conformed grid outright - the logits are native to it, there is no
    crop and the spacing is exactly 1 mm by construction. That grid is an image grid, so its
    samples are cell centers. The nnU-Net path states a canonical frame plus a requested
    spacing, so the grid it actually landed on has to be derived, and HOW depends on which
    convention the resample used:

      corner (TotalSegmentator, scipy.zoom)  holds the first and last sample centers, so
          spacing is (n_src-1)*s_src/(n_model-1) and voxel 0 does not move  -> duckn `node`
      center (nnU-Net native, skimage)       holds the field of view, so spacing is
          n_src*s_src/n_model and voxel 0 moves in by half the spacing change -> duckn `cell`

    Neither is the nominal request. Declaring the nominal spacing, or declaring `cell` for a
    corner-rule grid, misplaces the volume by up to half a voxel - silently, because the sample
    values are unaffected and only the stated geometry is wrong.
    """
    if "source_grid" in part:                                      # fastsurfer
        g = part["source_grid"]
        return list(g["spacing_zyx"]), tuple(g["origin_xyz"]), g["direction_xyz"], "cell"
    from .ranked_output import model_grid_geometry                   # the one derivation
    return model_grid_geometry(part)


def extent(part):
    """(model grid, envelope start, stop) - FastSurfer has no envelope, so it is the whole grid.

    Half-open internally, because that is what slices a numpy array. The serialized form is
    duckn's inclusive `extent`; see :func:`as_extent`.
    """
    if "source_grid" in part:
        g = [int(v) for v in part["source_grid"]["shape_zyx"]]
        return g, [0, 0, 0], g
    return ([int(v) for v in part["model_grid"]],
            [int(v) for v in part["envelope"]["start"]],
            [int(v) for v in part["envelope"]["stop"]])


def as_extent(start, stop):
    """Half-open (start, stop) -> duckn's `[min_i, max_i, min_j, max_j, min_k, max_k]`.

    duckn has exactly one vocabulary for a voxel range and it is INCLUSIVE on both ends, from
    the `.seg.nrrd` Extent field it converts. Carrying a second, half-open convention in the
    same file is how off-by-one errors get written: a reader would have to remember which key
    means which. Python slices stay half-open in code, where they index arrays; only the stored
    form is converted.
    """
    return [int(v) for a, b in zip(start, stop) for v in (a, b - 1)]


def duckn_grid(rec, centering="cell"):
    """A `grid_record` dict -> duckn's own geometry vocabulary.

    The internal record names axis order in its keys (`shape_zyx` beside `origin_xyz`) because
    it packs array-order and world-order quantities together. duckn does not need that: `axes`
    is positional and each entry carries a world `space_direction`, so the order is structural.
    Emitting the duckn form means a reader that can parse an array's geometry can parse a
    referenced grid's with the same code.
    """
    return grid_reference(rec["direction_xyz"], rec["spacing_zyx"], rec["origin_xyz"],
                          rec["shape_zyx"], centering=centering)


BRICK = 32
DISTANCE_VOXELS = 2.0        # truncation, in voxels of the finest axis
DISTANCE_MAX = 255           # on the surface; 0 is at or beyond the truncation
JUNCTION_ZERO = 128          # the byte ON the interface
JUNCTION_SPAN = 127          # byte steps from the interface to the truncation, each way


def distance_field(ranks, support, clip, spacing, truncation, levels=None):
    """``(Z, Y, X)`` uint8: how far the nearest surface is, in millimeters.

    ONE FIELD, NOT A STACK. It is the distance to the nearest place the argmax changes,
    whichever pair of classes forms it. A second field keyed to the next LOGIT rank was tried
    and dropped: it measures the ``l_winner = l_third`` level set, and since the runner-up is by
    definition above the third class, that level set generically sits buried under it - a place
    no surface is drawn. Note also that logit order and distance order genuinely disagree, at
    9-15 % of the voxels where both are close, because the distance to a class's interface is
    its deficit divided by the steepness of that pair's transition and ranking by deficit
    ignores the divisor. This field is immune, being found from the labelmap rather than a rank.

    WHY STORE IT, when it is derivable from `support` sitting beside it. Unlike decoding a
    margin, which is pointwise, this is NON-LOCAL: it needs a neighborhood of radius
    `truncation`, so a client deriving it per brick needs halos, and one deriving it whole
    spends ~53 s on a five-part 1.5 mm case before the first frame. It is also easy to get
    wrong in ways that render plausibly rather than raise. It remains a derived VIEW, not a
    replacement - `support` carries confidence, alternatives, and the ability to re-decide,
    none of which survive the conversion to millimeters.

    THE ENCODING COUNTS UP FROM THE TRUNCATION, mirroring `support` counting up from the clip:
    `distance_max` is on the surface, 0 is at or beyond `distance_truncation`. That keeps "zero
    means nothing here" true in this array too, which is not cosmetic - the band is a few per
    cent of the volume, so whole chunks of zeros elide and cost nothing, and a reader can treat
    a missing chunk as "no surface here" without decoding it.

    No sign bit: the field is unsigned magnitude, and `ranks[0]` already says which side.

    TRUNCATION IS SET BY RECONSTRUCTION, NOT BY STORAGE. One voxel is too tight to be usable -
    it holds only the layer adjacent to the surface, while a central difference for a normal
    reaches 1.5 voxels and a trilinear corner reaches sqrt(3), so neither can be evaluated from
    the stored field. Two voxels is the floor, and it is expressed in voxels because the grid
    spacing was itself chosen to match the anatomy.

    THE BUILDER NO LONGER USES THIS ONE. Its seeds are distances along an axis, too large beside
    any slanted surface; `surface_distance.exact_distance_field` answers the same call from the
    surface itself. This stays as the reference the CUDA kernel is held to.
    """
    d = _crossing_distance(ranks, support, clip, spacing, truncation, _lut(levels, clip))
    q = np.rint((1.0 - d / truncation) * DISTANCE_MAX)
    return np.where(d < truncation, np.clip(q, 0, DISTANCE_MAX), 0).astype(np.uint8)


def _deficit_at(rank_cols, support_cols, want, clip, lut=None):
    """Logit deficit of class ``want`` at gathered positions.

    ``rank_cols`` / ``support_cols`` are ``(planes, N)`` columns gathered at N voxels; a dense
    per-voxel version of this ran full-volume comparisons for values discarded everywhere but
    the crossings. Deficits are stated relative to each voxel's own winner, which is what makes
    them subtractable: the reference cancels in a difference, so ``deficit(B) - deficit(A)`` is
    ``l_A - l_B`` regardless of who wins where. A class absent from the rank list is no better
    than the clip, which is the bound the encoding already guarantees.
    """
    lut = _lut(lut, clip)
    d = np.full(want.shape, np.float32(clip))
    d[rank_cols[0] == want] = 0.0
    for j in range(1, rank_cols.shape[0]):
        hit = rank_cols[j] == want
        d[hit] = lut[support_cols[j - 1][hit]]          # the block's level table, never a formula
    return d


def _lut(levels, clip):
    """A 256-entry support -> gap table; format 0.2's uniform one when none is given."""
    if levels is None:
        return ((1.0 - np.arange(256, dtype=np.float64) / 255.0) * clip).astype(np.float32)
    return np.ascontiguousarray(levels, dtype=np.float32)


def _crossing_distance(ranks, support, clip, spacing, truncation, lut=None):
    """Distance in mm to the nearest surface: where the argmax changes.

    WHICH SURFACE IS FOUND BY THE LABELMAP, NOT BY A RANK PAIR. An earlier version watched the
    (winner, runner-up) pair for a sign change, which misses an argmax change whenever the class
    that overtakes is not the local runner-up - at one voxel l_A > l_B > l_D, at its neighbor
    l_D > l_A > l_B: the winner changed and that pair never crossed. `win[a] != win[b]` has no
    such gap, and it needs no logits at all.

    WHERE IT SITS comes from the pair that actually swaps. Deficits are stated against each
    voxel's own winner, so for P winning at `a` and Q winning at `b`, the signed field l_P - l_Q
    is +deficit_Q(a) at one end and -deficit_P(b) at the other. It crosses zero once, and linear
    interpolation puts the surface there - no divisor, and nothing to go wrong at a fold, which
    is what ``m / |grad m|`` on the winner's margin got wrong (that field is folded: it falls to
    zero at the interface and rises again beyond it, so a difference across the crossing measures
    the fold, and at a symmetric fold it measures zero).

    Everything beyond the seeded voxels is filled by propagation. Logits are gathered ONLY at
    the flipped edges - a fraction of a per cent of the volume - not evaluated densely.
    """
    win = ranks[0]
    d = np.full(win.shape, np.inf, np.float32)

    for axis, step in enumerate(float(v) for v in spacing):
        lo = [slice(None)] * win.ndim
        hi = [slice(None)] * win.ndim
        lo[axis], hi[axis] = slice(0, -1), slice(1, None)
        lo, hi = tuple(lo), tuple(hi)
        flip = win[lo] != win[hi]
        if not flip.any():
            continue
        at = np.nonzero(flip)                          # `a` side of each flipped edge
        bt = list(at)
        bt[axis] = at[axis] + 1                        # `b` side, one step along the axis
        bt = tuple(bt)
        # deficit of the far winner here, and of the near winner there
        dq_a = _deficit_at(ranks[(slice(None),) + at], support[(slice(None),) + at],
                           win[bt], clip, lut)
        dp_b = _deficit_at(ranks[(slice(None),) + bt], support[(slice(None),) + bt],
                           win[at], clip, lut)
        denom = dq_a + dp_b
        # a tie splits the edge; it is the only sensible reading and it is rare
        t = np.divide(dq_a, denom, out=np.full_like(dq_a, 0.5), where=denom > 1e-9)
        np.minimum.at(d, at, t * step)
        np.minimum.at(d, bt, (1.0 - t) * step)

    return _eikonal(d, spacing, truncation)


def _eikonal(d, spacing, truncation):
    """Propagate seeded crossings outward by solving |grad d| = 1.

    NOT a min-plus sweep. `d = min(d, neighbor + h)` along each axis in turn measures a taxicab
    distance: a diagonal comes out as dx + dy rather than sqrt(dx^2 + dy^2), up to sqrt(2) too
    large in 2-D and sqrt(3) in 3-D. Shading reads a gradient, so the error appears as facets on
    every surface not aligned with an axis, and as |grad d| clustering near sqrt(2) instead of 1.

    A PLANAR TEST CANNOT SEE THIS - along its own normal the two agree exactly, which is how it
    survived one. tests/test_ranked_distance.py covers it with a sphere, measured
    against its analytic distance -- |grad d| is NOT a discriminating statistic
    here, because a narrow band is mostly clamped at the truncation.

    The Godunov update solves the Eikonal equation: with the smaller neighbor a_i on each axis,
    find d satisfying sum_i max(d - a_i, 0)^2 / h_i^2 = 1, trying one, two, then three active
    axes. Seeded voxels keep their interpolated sub-voxel values.

    ONLY THE BAND IS PROCESSED. A dense version of this update spent 34 s per 52 Mvoxel part
    running full-volume iterations to move values on the ~1 % of voxels near a surface. Each
    iteration advances influence by at most one voxel from a finite value, so dilating the seed
    mask by the iteration count (Chebyshev) contains every voxel any iteration could touch, and
    a band voxel's neighbors outside the band were never updated by the dense version either -
    they hold the same `big` in both. Bit-identical by construction, and verified against the
    dense implementation on a real 52 Mvoxel part.
    """
    h = np.asarray([float(v) for v in spacing], np.float32)
    big = np.float32(truncation * 4.0)
    n_iter = int(np.ceil(truncation / float(h.min()))) + 4

    finite = np.isfinite(d)
    if not finite.any():
        return np.minimum(d, big).astype(np.float32)

    # the reachable set: seeds dilated by n_iter voxels, separably, one voxel per pass
    band = finite.copy()
    for _ in range(n_iter):
        for axis in range(d.ndim):
            lo = [slice(None)] * d.ndim
            hi = [slice(None)] * d.ndim
            lo[axis], hi[axis] = slice(0, -1), slice(1, None)
            lo, hi = tuple(lo), tuple(hi)
            band[lo] |= band[hi]
            band[hi] |= band[lo]

    # pad by one voxel of `big` so neighbor gathers never leave the array
    padded = np.full(tuple(n + 2 for n in d.shape), big, np.float32)
    core = tuple(slice(1, -1) for _ in d.shape)
    padded[core] = np.minimum(d, big)

    bz, by, bx = np.nonzero(band)
    ny, nx = padded.shape[1], padded.shape[2]
    flat = ((bz + 1) * ny + (by + 1)) * nx + (bx + 1)
    seed = finite[bz, by, bx]
    strides = (ny * nx, nx, 1)

    r = padded.ravel()
    cur = r[flat]
    axes = [(np.minimum, s, np.float32(hv)) for s, hv in zip(strides, h)]
    for _ in range(n_iter):
        # per-axis smaller neighbor, then a 3-element sort network carrying h alongside
        # (anisotropic spacing travels with its axis through the swaps)
        trip = [(np.minimum(r[flat - s], r[flat + s]), np.full(flat.shape, hv, np.float32))
                for _, s, hv in axes]
        for i, j in ((0, 1), (1, 2), (0, 1)):
            ai, hi_v = trip[i]
            aj, hj_v = trip[j]
            swap = ai > aj
            trip[i] = (np.where(swap, aj, ai), np.where(swap, hj_v, hi_v))
            trip[j] = (np.where(swap, ai, aj), np.where(swap, hi_v, hj_v))
        (a0, h0), (a1, h1), (a2, h2) = trip
        w0, w1, w2 = 1.0 / (h0 * h0), 1.0 / (h1 * h1), 1.0 / (h2 * h2)

        sol = a0 + h0                                          # one active axis
        use2 = sol > a1
        A2, B2 = w0 + w1, a0 * w0 + a1 * w1
        C2 = a0 * a0 * w0 + a1 * a1 * w1
        disc2 = B2 * B2 - A2 * (C2 - 1.0)
        d2 = (B2 + np.sqrt(np.maximum(disc2, 0.0))) / A2       # two active axes
        ok2 = use2 & (disc2 >= 0) & (d2 <= a2)
        sol = np.where(ok2, d2, sol)
        A3, B3 = A2 + w2, B2 + a2 * w2
        C3 = C2 + a2 * a2 * w2
        disc3 = B3 * B3 - A3 * (C3 - 1.0)
        d3 = (B3 + np.sqrt(np.maximum(disc3, 0.0))) / A3       # three active axes
        sol = np.where(use2 & ~ok2 & (disc3 >= 0), d3, sol)

        cur = np.where(seed, cur, np.minimum(cur, np.minimum(sol, big)))
        r[flat] = cur

    return padded[core]


def junction_field(ranks, support, clip, spacing, truncation, reach=None, levels=None):
    """``(junction, pair)``: the signed distance to the interface between two structures, near
    every TRIPLE LINE, and which two structures it is.

    WHAT THE MAIN FIELD CANNOT SAY. `distance` is the distance to the nearest surface, whichever
    surface that is. Along a triple line - where the interface between two structures comes up
    to meet the surface against a third label, background included - the nearest surface is the
    outer one, so the field is silent about where the two structures divide it. A renderer
    deciding which of the two owns a point on that shared surface then has only the labelmap,
    which is voxel-quantized, and draws the division as a staircase. The information exists in
    the logits: the margin between the two structures is continuous along the surface, its zero
    is the true division at sub-voxel precision, and it continues PAST the surface into the
    third region as a virtual sheet - which is what makes it interpolable at the surface itself,
    where half of any stencil lies in that third region.

    ONE SIGNED FIELD PER VOXEL, FOR ONE PAIR. At each voxel of the tube around a triple line,
    `pair` names the two leading real (non-background) classes in logit order, stored
    canonically by class index, and `junction` is the signed distance in millimeters to the
    level set where their logits are equal, positive on the first class's side:
    (l_a - l_b) / |grad (l_a - l_b)|. That is the deficit DIFFERENCE over its own gradient -
    never the winner's margin over its gradient, which is folded. The gradient is a central
    difference of the same two classes' deficit difference at the six axis neighbors, each read
    from that neighbor's own rank list (a class absent from a list is floored at the clip), so
    the pair is evaluated consistently across the stencil whoever wins at each tap.

    SPARSE BY CONSTRUCTION. Cells whose eight corners carry three or more labels are where a
    third region meets a two-structure interface - the triple lines, background counting as a
    label - and the field is written only within `reach` voxels of their corners. Everywhere
    else the byte is 0, the sentinel, so the array is a set of thin tubes and compresses to
    almost nothing. Along a two-structure interface away from any triple line it is 0 too: a
    reader's own pair field already places that interface exactly.

    ENCODING. `junction_zero` (128) is on the interface, `junction_zero` +- `junction_span`
    (127) are +-`junction_truncation`, 0 is absent. Zero is the sentinel here as in every other array. The sign lives in the byte
    because a sign is exactly what the main field lacks and this one exists to supply.

    COST. Cheap in time and, since it is computed SLAB BY SLAB, in memory too: the triple
    cells and the tubes are found per slab of slices with a halo of `reach + 1`, the deficits
    are gathered per slab with a halo of one, and nothing full-volume is ever allocated but
    the dense outputs this wrapper returns. On a 52 Mvoxel part that is 0.8 s. The builder
    and the in-place tool skip even the dense outputs: they take the sparse result and write
    it slab-wise (see `write_junction`). The torch twin in haversack.ranked is byte-identical and
    takes 1.4 s on MPS; it is for the CUDA worker, where the arrays already live.
    """
    shape = tuple(ranks.shape[1:])
    idx, q, a, b = junction_sparse(lambda z0, z1: ranks[0, z0:z1],
                                   lambda z0, z1: (ranks[:, z0:z1], support[:, z0:z1]),
                                   shape, clip, spacing, truncation, reach, levels=levels)
    junction = np.zeros(shape, np.uint8)
    pair = np.zeros((2,) + shape, ranks.dtype)
    junction.reshape(-1)[idx] = q
    pair[0].reshape(-1)[idx] = a
    pair[1].reshape(-1)[idx] = b
    return junction, pair


def junction_sparse(read_win, read_planes, shape, clip, spacing, truncation, reach=None, levels=None,
                    slab=32):
    """The layer as ``(flat_index, byte, a, b)``, computed slab by slab from two readers.

    ``read_win(z0, z1)`` returns the winner plane for slices ``[z0, z1)``; ``read_planes(z0,
    z1)`` returns ``(ranks, support)`` for them, all planes. Either may slice arrays in memory
    or read a zarr store, which is what lets the in-place tool run in a few tens of megabytes
    on a store whose planes are half a gigabyte. Indices come out sorted.
    """
    Z, Y, X = shape
    h = np.asarray([float(v) for v in spacing], np.float32)
    if reach is None:
        reach = int(np.ceil(truncation / float(h.min()))) + 1
    idx = _triple_tube(read_win, shape, reach, slab=max(slab, 2 * reach + 2))
    if idx.size == 0:
        return idx, np.zeros(0, np.uint8), np.zeros(0, np.uint8), np.zeros(0, np.uint8)
    q, a, b = _junction_at(idx, read_planes, shape, clip, h, truncation, slab, _lut(levels, clip))
    keep = q > 0
    return idx[keep], q[keep], a[keep], b[keep]


def _triple_tube(read_win, shape, reach, slab):
    """Flat indices of every voxel within `reach` of a triple cell's corners, slab by slab.

    A slab carries a halo of `reach + 1` slices on each side: a cell one slice outside the halo
    would put its corners `reach + 1` slices from the slab's interior, beyond the dilation, so
    nothing that reaches the interior is missed and nothing full-volume is ever held.
    """
    Z, Y, X = shape
    halo = reach + 1
    found = []
    for z0 in range(0, Z, slab):
        z1 = min(z0 + slab, Z)
        a0, b0 = max(z0 - halo, 0), min(z1 + halo, Z)
        w = np.asarray(read_win(a0, b0))
        n = w.shape[0]
        if n < 2:
            continue
        corners = [w[dz:n - 1 + dz, dy:Y - 1 + dy, dx:X - 1 + dx]
                   for dz in (0, 1) for dy in (0, 1) for dx in (0, 1)]
        lo = corners[0]
        hi = corners[0]
        for c in corners[1:]:
            lo = np.minimum(lo, c)
            hi = np.maximum(hi, c)
        third = np.zeros(lo.shape, bool)
        for c in corners:
            third |= (c != lo) & (c != hi)
        if not third.any():
            continue
        tube = np.zeros(w.shape, bool)
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    tube[dz:n - 1 + dz, dy:Y - 1 + dy, dx:X - 1 + dx] |= third
        for _ in range(reach):
            for axis in range(3):
                lo_s = [slice(None)] * 3
                hi_s = [slice(None)] * 3
                lo_s[axis], hi_s[axis] = slice(0, -1), slice(1, None)
                lo_s, hi_s = tuple(lo_s), tuple(hi_s)
                tube[lo_s] |= tube[hi_s]
                tube[hi_s] |= tube[lo_s]
        interior = tube[z0 - a0:z0 - a0 + (z1 - z0)]
        zz, yy, xx = np.nonzero(interior)
        if zz.size:
            found.append(((zz.astype(np.int64) + z0) * Y + yy) * X + xx)
    if not found:
        return np.zeros(0, np.int64)
    return np.concatenate(found)


def _junction_at(idx, read_planes, shape, clip, h, truncation, slab, lut=None):
    """The pair and the signed byte at sorted flat indices, gathering planes slab by slab."""
    Z, Y, X = shape
    N = idx.size
    zs = idx // (Y * X)
    ys = (idx // X) % Y
    xs = idx % X
    q = np.zeros(N, np.uint8)
    a_out = None
    b_out = None
    starts = np.searchsorted(zs, np.arange(0, Z + slab, slab))
    for k, z0 in enumerate(range(0, Z, slab)):
        s0, s1 = starts[k], starts[k + 1]
        if s1 <= s0:
            continue
        z1 = min(z0 + slab, Z)
        a0, b0 = max(z0 - 1, 0), min(z1 + 1, Z)
        rk, su = read_planes(a0, b0)
        rk = np.asarray(rk)
        su = np.asarray(su)
        if a_out is None:
            a_out = np.zeros(N, rk.dtype)
            b_out = np.zeros(N, rk.dtype)
        z, y, x = zs[s0:s1], ys[s0:s1], xs[s0:s1]

        # The pair: the first two real classes in each voxel's rank list. Background is
        # class 0, which `ranks` holds as 1; the sentinel 0 is not a class.
        cols = rk[:, z - a0, y, x]
        real = (cols != 1) & (cols != 0)
        n = cols.shape[1]
        a = np.zeros(n, cols.dtype)
        b = np.zeros(n, cols.dtype)
        seen = np.zeros(n, np.int64)
        for j in range(cols.shape[0]):
            r = real[j]
            first, second = r & (seen == 0), r & (seen == 1)
            a[first] = cols[j][first]
            b[second] = cols[j][second]
            seen += r
        have = seen >= 2
        swap = have & (b < a)
        a, b = np.where(swap, b, a), np.where(swap, a, b)

        # m = l_a - l_b = deficit(b) - deficit(a), at the voxel and its axis neighbors; the
        # halo of one slice holds every neighbor a slab voxel has.
        def m_at(zz, yy, xx):
            loc = (slice(None), zz - a0, yy, xx)
            return _deficit_at(rk[loc], su[loc], b, clip, lut) - _deficit_at(rk[loc], su[loc], a, clip, lut)

        m0 = m_at(z, y, x)
        grad2 = np.zeros(n, np.float32)
        for axis, (arr, lim) in enumerate(((z, Z), (y, Y), (x, X))):
            plus = [z, y, x]
            minus = [z, y, x]
            plus[axis] = np.minimum(arr + 1, lim - 1)
            minus[axis] = np.maximum(arr - 1, 0)
            span = (plus[axis] - minus[axis]).astype(np.float32) * h[axis]
            diff = m_at(*plus) - m_at(*minus)
            g = np.divide(diff, span, out=np.zeros_like(diff), where=span > 0)
            grad2 += g * g
        gmag = np.sqrt(grad2)
        # Both classes saturated at the clip on every tap: the interface is beyond reach, and
        # the sign of m is all that is known. Clamp to the truncation on that side.
        sgn = np.divide(m0, gmag, out=np.sign(m0) * np.float32(truncation), where=gmag > 1e-6)
        sgn = np.clip(sgn, -truncation, truncation)
        byte = np.clip(np.rint(JUNCTION_ZERO + sgn / truncation * JUNCTION_SPAN), 1, 255).astype(np.uint8)
        byte[~have] = 0
        q[s0:s1] = byte
        a_out[s0:s1] = np.where(have, a, 0)
        b_out[s0:s1] = np.where(have, b, 0)
    if a_out is None:
        a_out = np.zeros(N, np.uint8)
        b_out = np.zeros(N, np.uint8)
    return q, a_out, b_out


def write_junction(g, idx, q, a, b, shape, dtype, attrs3, attrs4, truncation, block,
                   slab=64):
    """Write the two junction arrays from the sparse result, slab by slab.

    These arrays are sharded PER SLAB OF 64 SLICES rather than as one shard like the rest of
    the store: a whole-array shard can only be written whole, which means materializing the
    dense volume, and the point of a sparse layer is not to. A slab shard is written in one
    piece from a slab-sized buffer, so peak memory is a slab, and a reader still finds every
    inner chunk it does not need absent from the index.
    """
    Z, Y, X = shape
    cy, cx = int(np.ceil(Y / 64) * 64), int(np.ceil(X / 64) * 64)
    for nm in ("junction", "junction_pair"):
        if nm in g:
            del g[nm]
    jz = g.create_array("junction", shape=shape, dtype=np.uint8, chunks=CHUNK3,
                        shards=(64, cy, cx), compressors=zarr.codecs.ZstdCodec(level=9),
                        attributes=attrs3)
    pz = g.create_array("junction_pair", shape=(2,) + shape, dtype=dtype, chunks=CHUNK4,
                        shards=(1, 64, cy, cx), compressors=zarr.codecs.ZstdCodec(level=9),
                        attributes=attrs4)
    zs = idx // (Y * X)
    starts = np.searchsorted(zs, np.arange(0, Z + slab, slab))
    for k, z0 in enumerate(range(0, Z, slab)):
        s0, s1 = starts[k], starts[k + 1]
        if s1 <= s0:
            continue                      # an all-zero slab: nothing written, nothing stored
        z1 = min(z0 + slab, Z)
        local = idx[s0:s1] - z0 * Y * X
        jb = np.zeros((z1 - z0) * Y * X, np.uint8)
        jb[local] = q[s0:s1]
        jz[z0:z1] = jb.reshape(z1 - z0, Y, X)
        pb = np.zeros((2, (z1 - z0) * Y * X), dtype)
        pb[0, local] = a[s0:s1]
        pb[1, local] = b[s0:s1]
        pz[:, z0:z1] = pb.reshape(2, z1 - z0, Y, X)
    block["junction_truncation"] = round(float(truncation), 6)
    block["junction_zero"] = JUNCTION_ZERO
    block["junction_span"] = JUNCTION_SPAN
    return idx.size


def occupancy(ranks, support, K, smax, brick=BRICK):
    """``(K, Zb, Yb, Xb)`` uint8: the brick-max of each class's support-encoded deficit.

    Answers "can this brick be skipped for class c" without reading the brick. Two decisions
    keep it from being brittle:

    THE BRICK IS DECLARED, NOT INHERITED. Indexing per zarr chunk or per shard would couple this
    to the storage layout, so a rechunk or reshard would silently invalidate it. A declared
    spatial factor cannot: if it happens to align with the chunk grid the skipping is maximally
    efficient, and if it does not the index is still correct, only coarser.

    IT STORES THE BRICK-MAX, NOT A BOOLEAN. A boolean answers one question. The max, in the same
    encoding `support` already uses, answers every threshold question - class c wins somewhere in
    the brick iff the max is ``support_max``, and comes within tau of the winner iff
    ``gap(max) <= tau`` - at the same size and with no new convention.

    Conservative by construction: a max can only over-report presence, never miss it.
    """
    shape = ranks.shape[1:]
    nb = tuple(int(np.ceil(s / brick)) for s in shape)
    across = nb[1] * nb[2]
    # (Zb, K + 1, Yb, Xb), flat past the first; row 0 takes what a dropped entry, rank 0, would write
    out = np.zeros((nb[0], (K + 1) * across), np.uint8)
    brick_of = (np.arange(shape[1]) // brick)[:, None] * nb[2] + np.arange(shape[2]) // brick
    for z in range(shape[0]):                       # a plane at a time: it and its bricks stay in the cache
        here = out[z // brick]
        for j in range(ranks.shape[0]):
            at = ranks[j, z].astype(np.int64) * across + brick_of
            if j == 0:
                here[at] = np.maximum(here[at], smax)   # all of a brick's winners write the same value
                continue
            val = np.asarray(support[j - 1, z])
            more = val > here[at]                   # few are: most voxels of a brick repeat what is there
            np.maximum.at(here, at[more], val[more])
    idx = out.reshape(nb[0], K + 1, nb[1], nb[2]).transpose(1, 0, 2, 3)[1:]
    return np.ascontiguousarray(idx), nb


def brick_geometry(direction, eff, origin, brick, nb):
    """duckn block for the coarse grid: cell-centered bricks, one `list` axis for the class.

    The last brick along an axis is partial when the shape is not a multiple of `brick`, so its
    true center is nearer than this uniform grid says. That is left as-is deliberately: the
    array is a conservative index, not a measurement, and declaring a uniform grid keeps it a
    readable duckn array rather than a private layout.
    """
    del nb                                                          # shape is the array's
    return brick_attrs(direction, eff, origin, brick)


def segment_extents(labels_zyx, values):
    """duckn `extent` per label: inclusive bbox in the array's storage order, one pass."""
    from scipy import ndimage as ndi
    out = {}
    for v, sl in zip(range(1, int(labels_zyx.max()) + 1), ndi.find_objects(labels_zyx)):
        if sl is None or v not in values:
            continue
        out[v] = [int(x) for s in sl for x in (s.start, s.stop - 1)]
    return out


def attrs(direction, eff, origin, *, list_axis, centering):
    """An array's geometry, through duckn's models (see haversack.ranked_store)."""
    return grid_attrs(direction, eff, origin, list_axis=list_axis, centering=centering)


CODEC = ("version", "mode", "classes", "depth", "clip", "gap_unit", "gap_curve", "gap_range",
         "gap_origin", "keep", "support_max", "rank_sentinel", "exhaustive", "max_tail", "tail_max")

CHUNK4, CHUNK3 = (1, 64, 64, 64), (64, 64, 64)


README = Path(__file__).parent / "data" / "ranked_store_README.md"


def write_readme(store):
    """Drop the format reference into the store (an open ``RankedStore``), as a key - so a
    zip and a directory carry it the same way.

    The arrays are self-describing only to a reader who already knows the conventions - that a
    rank plane is an address rather than a class, that zero means absent in all three arrays,
    that the labelmap is `ranks[0] - 1` and must not be recovered by argmax. A reader arriving
    cold (a person, or a model asked to make sense of the directory) has no way to infer those,
    and every one of them is a silent-wrong-answer trap. The file is generic: it describes the
    format, never this dataset.
    """
    if README.exists():
        store.write_text("README.md", README.read_text(encoding="utf-8"))


def layout(shape):
    """``(chunks, shards)``: 64^3 chunks packed into ONE shard per array.

    Loose chunks are the wrong default here. Measured on the five-part `total`: 3012 chunk
    files, median 154 bytes, 89 % under 4 KB - so a 6.97 MB store occupied 17.57 MB against a
    4 KiB allocation unit, and any HTTP client faced a request per chunk. One whole-array shard
    gives 13 data files for the same store at 7.25 MB, and costs nothing that matters:

      * empty chunks stay free - the shard index marks a missing inner chunk, which occupies
        no bytes, so the zero-sentinel elision that makes air cost nothing still applies;
      * partial reads survive - the index is fetched, then only the wanted inner chunks are
        range-read, so `ranks[0]` alone is still one plane's worth of IO, not the whole array;
      * the +3.6 % for the indexes is the whole overhead.

    The leading 1 in the 4-D chunk keeps a chunk from spanning the rank axis, so progressive
    refinement still reads plane by plane inside the shard.
    """
    chunks = CHUNK4 if len(shape) == 4 else CHUNK3
    return chunks, tuple(int(np.ceil(s / c) * c) for s, c in zip(shape, chunks))


def generator_steps(meta, items, engine, *, parts_kept="all", layers=("occupancy", "distance", "junction"),
                    distance_voxels=DISTANCE_VOXELS):
    """duckn `processing` steps: what ran, with what, and with which parameters.

    Two steps, because they are genuinely separable and can fail independently - the network
    produced a distribution, then this tool laid it out as a store. A reader debugging a wrong
    store needs to know which of those to doubt.
    """
    first = dict(items)[next(iter(dict(items)))]
    haversack_v = first.get("haversack")
    # a composed union's models are named in its `composed` block (haversack.ranked_compose)
    models = [p.get("softmax", {}) for _n, p in items if p.get("softmax")] + [
        c["softmax"] for _n, p in items for c in (p.get("composed") or {}).get("parts", [])
        if c.get("softmax")] + [c for _n, p in items for c in p.get("crop_models", [])]
    models = [_stated(m) for m in models]
    seg = {"name": "Segmentation",
           "description": f"{meta.get('task')} via the {engine} engine; the pre-argmax logit "
                          "field was captured between the network and the restore",
           "software": _stated({"name": "haversack", "version": haversack_v,
                                "url": "https://github.com/mhalle/haversack"}),
           "parameters": _stated({"task": meta.get("task"), "engine": engine,
                                  "depth": meta.get("depth"), "clip": meta.get("clip"),
                                  "envelope_mm": meta.get("envelope_mm"),
                                  "device": meta.get("device")})}
    if models:
        seg["method"] = {"name": meta.get("task"),
                         "version": ", ".join(sorted({str(m.get("version")) for m in models})),
                         "models": models}
    return [seg,
            {"name": "Ranked encoding and store layout",
             "description": "top-N ranks with quantized gaps, packed as zarr v3 with one shard "
                            "per array, plus the derived layers: a per-brick occupancy index, the "
                            "nearest-surface distance field and the triple-line junction layer",
             # what ran is this module - in-process from `segment -o x.duckn.zip` or a server
             # job, not the tools/ script the name once said (audit, 2026-09-26)
             "software": _stated({"name": "haversack.ranked_build", "version": haversack_v,
                                  "url": "https://github.com/mhalle/haversack"}),
             "parameters": _stated({"depth": meta.get("depth"), "clip": meta.get("clip"),
                                    "brick": [BRICK, BRICK, BRICK], "parts_kept": parts_kept,
                                    "derived_layers": list(layers),
                                    "distance_voxels": distance_voxels})}]


def _stated(record):
    """``record`` with what is not known left out, at every depth: the provenance extension
    uses no nulls ("omit fields that are unknown", §7) and duckn no sentinels - so no
    ``device: null``, no ``sha256: null``, no ``version: "unknown"`` (audit, 2026-09-26)."""
    if isinstance(record, dict):
        return {k: _stated(v) for k, v in record.items()
                if v is not None and not (isinstance(v, str) and v == "unknown")}
    if isinstance(record, list):
        return [_stated(v) for v in record]
    return record


def build(src, out, case, parts="all", allow_unnamed=False,
          distance_voxels=DISTANCE_VOXELS, names=None, quiet=False, source=None,
          model_names=False):
    """Build the store at ``out`` from an emit directory ``src``. ``names`` (label id -> name)
    overrides the catalog lookup, for a caller that already holds the task's label map.
    Progress goes to stderr (``quiet`` silences it). ``source`` is a duckn provenance source
    (type/identifier/path/...) naming the input, written as ``provenance.sources``. The target
    is written only when the build completes: a failure leaves the path as it was."""
    import sys

    def say(*a, **k):                    # progress: stderr, silenced by quiet
        if not quiet:
            k.pop("file", None)
            k.pop("flush", None)
            print(*a, file=sys.stderr, flush=True, **k)
    src, out = Path(src), Path(out)
    meta = json.loads((src / "meta.json").read_text(encoding="utf-8"))
    with open_store(out, "w") as st:   # a directory, or a standard zarr zip when OUT ends in .zip
        _build_into(st, src, out, case, parts, allow_unnamed, distance_voxels, names, meta, say,
                    source, model_names)
    if not quiet:                        # sizing the store walks it: not for a dropped line
        say(f"wrote {out} ({st.size_bytes() / 1e6:.2f} MB)")
    return out


def _build_into(st, src, out, case, parts, allow_unnamed, distance_voxels, names, meta, say,
                source=None, model_names=False):
    root = st.root
    segs, order = [], []

    engine = next(iter(meta["parts"].values())).get("engine", "nnunetv2")
    NAMES = (dict(names) if names is not None
             else names_for(engine, meta.get("task"), allow_unnamed, say=say))

    # The labeling scheme is declared only when the names ARE the model's: a caller that
    # hands in its own names has left the scheme, and a code must be the scheme's own word.
    # `model_names` is how a caller that read the names off the run itself says so.
    scheme, code_of = (scheme_for(engine, meta.get("task"))
                       if names is None or model_names else (None, None))

    items = list(meta["parts"].items())
    # whose label map names each part's values: the task's own, or - for a cascade's crop
    # stages - the task that runs the stage's model alone
    own = {n: p.get("task", meta.get("task")) for n, p in items}
    label_task = {n: label_task_of(n, p, k == len(items) - 1, meta.get("task"))
                  for k, (n, p) in enumerate(items)}
    crop = [n for n, _ in items if label_task[n] != own[n]]
    if parts == "last" and len(items) > 1:
        # only meaningful for a cascade: drop its crop stages, keep what the task produced.
        # A multi-model task's parts are complementary, and every one is kept.
        if crop and len(crop) < len(items):
            say(f"  cascade: keeping {[n for n, _ in items if n not in crop]}, dropping {crop}",
                flush=True)
            items = [(n, p) for n, p in items if n not in crop]
        else:
            say(f"  parts='last' ignored: {len(items)} complementary parts, not a cascade",
                  flush=True)

    multi = len(items) > 1
    # The scheme each part's classes belong to: the task's for its own parts, the stage
    # task's for a crop stage. Two class lists are two schemes, and duckn declares both.
    schemes = {}
    part_labels = {}
    for n, _p in items:
        lt = label_task[n]
        if lt == own[n]:
            part_labels[n] = (NAMES, scheme, code_of)
        elif lt is None:
            say(f"  ! {n}: no task names this cascade stage's classes; "
                "its segments will be named label_<id>", flush=True)
            part_labels[n] = ({}, None, None)
        else:
            part_labels[n] = (names_for(engine, lt, allow_unnamed, say=say),
                              *scheme_for(engine, lt))
        sc = part_labels[n][1]
        if sc is not None:
            schemes.setdefault(sc["key"], sc)
    if scheme is not None and scheme["key"] in schemes:       # the task's own class list first
        schemes = {scheme["key"]: scheme, **schemes}
    # a value two parts both emit needs two leaves, and both get the layer in their id
    counts = {}
    for _n, part in items:
        for v in {int(x) for x in part["labels"]} - {0}:
            counts[v] = counts.get(v, 0) + 1
    shared = {v for v, c in counts.items() if c > 1}
    for i, (name, part) in enumerate(items):
        # a task's label map names the FINAL stage's classes; a crop stage has its own model's
        part_names, part_scheme, part_code_of = part_labels[name]
        eff, origin, direction, centering = geometry(part)
        grid, start, stop = extent(part)
        g = root.create_group(f"parts/{i}")
        lut = [int(v) for v in part["labels"]]
        # Axis order is not spelled in these keys. duckn states it structurally - `axes` is
        # positional, one entry per array axis - so a per-axis list here is in array order by
        # the same rule, and a `_zyx` suffix would be our vocabulary, not the format's.
        block = {**{k: part[k] for k in CODEC if k in part},
                 "model_grid": grid,
                 "envelope": as_extent(start, stop),               # inclusive, like duckn
                 "labels": lut, "part": name,
                 "task": part.get("task", meta.get("task"))}
        if "convention" in part:                                   # nnunetv2 only
            block["resample_alignment"] = part["convention"]
            block["nominal_spacing"] = [float(v) for v in part["spacing_zyx"]]
        if "frame" in part:
            # The pipeline's own frame record (haversack.frame.Frame.to_meta): the source
            # grid, the crop, the model shape and the resample convention. With it a reader
            # rebuilds the exact output-to-model mapping the run used, so the restore can
            # be redone from the store onto any grid (haversack.ranked_restore). Without it
            # the store restores only onto grids stated in its own model-grid frame.
            block["frame"] = part["frame"]
        if "softmax" in part:
            # the identity of the normalization these classes competed in. Two parts share a
            # softmax only if this matches; margins are not comparable otherwise. See the
            # store README section 3.1.
            block["softmax"] = part["softmax"]
        if "labels_note" in part:
            block["labels_note"] = part["labels_note"]
        for key in ("scores", "composed"):
            # a union's task field (haversack.ranked_compose): its scores are painting margins
            # across models, not one softmax, and it names the models and the rule it came from
            if key in part:
                block[key] = part[key]
        if label_task[name] is not None:
            # which task's label map names `labels`: the task's own, or for a cascade's crop
            # stage the task that runs that stage's model alone (its classes, not the task's)
            block["labels_named_by"] = label_task[name]
        if "target_grid" in part:                                  # fastsurfer: the input grid
            block["target_grid"] = duckn_grid(part["target_grid"])
        g.attrs.update(part_attrs(block))

        for arr_name in ("ranks", "support", "tail"):
            f = src / f"{name}_{arr_name}.npy"
            if not f.exists():
                continue
            a = np.load(f, mmap_mode="r")
            four = a.ndim == 4
            chunks, shards = layout(a.shape)
            z = g.create_array(arr_name, shape=a.shape, dtype=a.dtype,
                               chunks=chunks, shards=shards,
                               compressors=zarr.codecs.ZstdCodec(level=9),
                               attributes=attrs(direction, eff, origin, list_axis=four,
                                                centering=centering))
            z[:] = a
            del a

        # occupancy index: which bricks a class can possibly be in, so a reader after one
        # structure skips the rest without opening it
        rk_all = np.asarray(np.load(src / f"{name}_ranks.npy", mmap_mode="r"))
        su_all = np.asarray(np.load(src / f"{name}_support.npy", mmap_mode="r"))
        occ, nb = occupancy(rk_all, su_all, len(lut), part["support_max"])
        oz = g.create_array("occupancy", shape=occ.shape, dtype=occ.dtype,
                            chunks=occ.shape, shards=None,
                            compressors=zarr.codecs.ZstdCodec(level=9),
                            attributes=brick_geometry(direction, eff, origin, BRICK, nb))
        oz[:] = occ
        block["brick"] = [BRICK, BRICK, BRICK]

        if distance_voxels:
            # An emit on a CUDA worker computes the field where the arrays already are and
            # ships it alongside; use that when it answers the same request. The recorded
            # truncation travels with the field - a precomputed array is only decodable
            # against the truncation IT was quantized to.
            pre = src / f"{name}_distance.npy"
            if pre.exists() and part.get("distance_voxels") == float(distance_voxels):
                dist = np.load(pre)
                trunc = float(part["distance_truncation"])
                # an emit from before the CUDA worker measured to the surface says no method
                method = part.get("distance_method", "axis")
                neighbor = np.load(src / f"{name}_neighbor.npy") if method == "surface" else None
                say(f"    distance: precomputed at emit (T={trunc:.3f} mm)", flush=True)
            else:
                if pre.exists():
                    say(f"    distance: emit used {part.get('distance_voxels')} voxels, "
                          f"{distance_voxels} requested - recomputing", flush=True)
                trunc = float(distance_voxels) * min(eff)
                from .surface_distance import distance_layers
                dist, neighbor = distance_layers(rk_all, su_all, part["clip"], eff, trunc,
                                                 levels=rf_levels(block))
                method = "surface"
            chunks, shards = layout(dist.shape)
            # the one encoded array whose decode IS a value mapping: stated, so any duckn reader
            # gets millimeters - the distance truncated at T (q = 0 is "at or beyond T", which
            # truncates to T), exact up to the uint8 quantum (duckn 1.2, 2026-09-26)
            dattrs = attrs(direction, eff, origin, list_axis=False, centering=centering)
            dattrs["duckn"]["value_transforms"] = [{"name": "linear", "parameters": {
                "slope": -trunc / DISTANCE_MAX, "intercept": trunc}}]
            dattrs["duckn"]["sample_units"] = "mm"
            dz = g.create_array("distance", shape=dist.shape, dtype=dist.dtype,
                                chunks=chunks, shards=shards,
                                compressors=zarr.codecs.ZstdCodec(level=9),
                                attributes=dattrs)
            dz[:] = dist
            # Decode parameters, not descriptions: the quantum is truncation/max, so without
            # them the array is a uint8 with no scale. They sit beside `clip`/`support_max`,
            # which play exactly the same roles for `support`.
            block["distance_truncation"] = round(trunc, 6)
            block["distance_max"] = DISTANCE_MAX
            # provenance, not a decode parameter: "surface" is haversack.surface_distance, "axis"
            # the axis-seeded one, which reads too far beside a slanted surface. Absent: "axis"
            block["distance_method"] = method
            del dist
            if neighbor is not None:
                # which structure is across that nearest surface, class + 1 as `ranks` holds it
                nz = g.create_array("neighbor", shape=neighbor.shape, dtype=neighbor.dtype,
                                    chunks=chunks, shards=shards,
                                    compressors=zarr.codecs.ZstdCodec(level=9),
                                    attributes=attrs(direction, eff, origin, list_axis=False,
                                                     centering=centering))
                nz[:] = neighbor
            del neighbor
            # The triple-line layer, at the same truncation: what `distance` cannot say about
            # where two structures divide a shared surface. Thin tubes, written slab-wise. An
            # emit that computed it on the worker ships it dense, and is read back sparse.
            pre_j = src / f"{name}_junction.npy"
            pre_p = src / f"{name}_junction_pair.npy"
            if (pre_j.exists() and pre_p.exists()
                    and part.get("junction_truncation") == round(trunc, 6)):
                jn = np.load(pre_j, mmap_mode="r")
                jp = np.load(pre_p, mmap_mode="r")
                jidx = np.flatnonzero(np.asarray(jn))
                jq = np.asarray(jn).reshape(-1)[jidx]
                ja = np.asarray(jp[0]).reshape(-1)[jidx]
                jb = np.asarray(jp[1]).reshape(-1)[jidx]
                say("    junction: precomputed at emit", flush=True)
            else:
                jidx, jq, ja, jb = junction_sparse(
                    lambda z0, z1: rk_all[0, z0:z1],
                    lambda z0, z1: (rk_all[:, z0:z1], su_all[:, z0:z1]),
                    tuple(rk_all.shape[1:]), part["clip"], eff, trunc, levels=rf_levels(block))
            n_written = write_junction(
                g, jidx, jq, ja, jb, tuple(rk_all.shape[1:]), rk_all.dtype,
                attrs(direction, eff, origin, list_axis=False, centering=centering),
                attrs(direction, eff, origin, list_axis=True, centering=centering),
                trunc, block)
            say(f"    junction: {100.0 * n_written / rk_all[0].size:.2f} % of voxels in "
                  "the triple-line tubes", flush=True)
            del jidx, jq, ja, jb
        g.attrs.update(part_attrs(block))
        del su_all, occ

        # duckn's own per-segment bounding box. Worth writing rather than leaving None: with it,
        # "is this structure truncated by the field of view" is answerable by any reader - the
        # question that made a gallbladder look like it vanished between resolutions.
        wins = rk_all[0].astype(np.int64)
        del rk_all
        boxes = segment_extents(np.asarray(lut)[wins - 1], {int(x) for x in lut} - {0})
        # The background is a segment too: the softmax's class 0, with the background role,
        # so it has a name and every value in `ranks[0] - 1` is listed by a segment.
        # `layer` is a per-part fact in a multi-part store and says nothing in a single-part
        # one. Segments are unique per (layer, value): two parts that both emit value 1 are
        # two segments - a cascade's stages, whose channels are per-stage indices, collide on
        # every value below the smaller K, and a dedupe on the value alone once gave stage
        # 1's classes no segments at all.
        lay = i if multi else None
        segs.append(segment(f"background_{i}", "background", 0, layer=lay, role="background"))
        for v in sorted({int(x) for x in lut} - {0}):
            if any(s.label_values == [v] and (s.layer or 0) == i for s in segs):
                continue
            sid = f"c{v}_l{i}" if v in shared else f"c{v}"
            # a class the scheme names carries its name as an exact designation in it: that
            # is what lets a document written for the scheme find the segment in any store
            code = (part_code_of(v, part_names[v]) if part_scheme and v in part_names
                    else None)
            coded = None if code is None else [{
                "scheme": part_scheme["key"], "code": code,
                # where the code is not the name, the name is the code's meaning
                **({"meaning": part_names[v]} if code != part_names[v] else {})}]
            segs.append(segment(sid, part_names.get(v, f"label_{v}"), v, layer=lay,
                                extent=boxes.get(v), designations=coded))
        del wins
        order.append({"index": i, "name": name})
        say(f"  parts/{i} {name:<12} grid {tuple(grid)} crop {tuple(start)} "
              f"eff {[round(v, 6) for v in eff]}", flush=True)

    root.attrs.update(root_attrs(
        # the seg extension goes through duckn's model and consistency validator
        # one scheme is declared as its key, several - a cascade whose stages follow
        # different class lists - as an array (seg 0.9 §3.1)
        segmentation(segs, labeling_scheme=(None if not schemes else next(iter(schemes))
                                            if len(schemes) == 1 else list(schemes)),
                     terminologies={key: {k: sc[k] for k in ("name", "system_uri", "version",
                                                             "definition_url")}
                                    for key, sc in schemes.items()} or None,
                     layers=[f"parts/{o['index']}" for o in order]),
        haversack={"haversack_version": dict(items)[order[0]["name"]].get("haversack"),
                   "engine": engine, "task": meta["task"], "case": case,
                   # what the emit says the input is called (ranked_output.main): a file's name,
                   # or the job's identity on a server - never an in-memory image's repr
                   "source_file": meta.get("source_file", Path(str(meta.get("image") or "")).name
                                           or None), "part_order": order},
        # duckn specifies where "what produced this" goes: provenance.processing, each step
        # naming its software. Writing it here rather than inventing a field means a duckn
        # reader finds the generator in the place the spec says to look. `sources` and
        # `attribution` are filled in per case by ranked_demo_provenance.py.
        provenance={"version": "1.0",
                    **({"sources": [source]} if source else {}),
                    "processing": generator_steps(
                        meta, items, engine, parts_kept=parts, distance_voxels=distance_voxels,
                        layers=sorted({k for n in root["parts"].group_keys()
                                       for k in root[f"parts/{n}"].array_keys()
                                       if k in ("occupancy", "distance", "neighbor", "junction")}))}))
    write_readme(st)


def main(argv=None):
    """The command line of ``tools/ranked_build_store.py``."""
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ranked_dir")
    ap.add_argument("out")
    ap.add_argument("case")
    ap.add_argument("parts", nargs="?", default="all", choices=["all", "last"])
    ap.add_argument("--allow-unnamed", action="store_true",
                    help="build even if segment names cannot be resolved")
    ap.add_argument("--distance-voxels", type=float, default=DISTANCE_VOXELS,
                    help="truncation of the distance planes, in voxels "
                         f"(default {DISTANCE_VOXELS}); 0 omits them")
    a = ap.parse_args(argv)
    build(a.ranked_dir, a.out, a.case, a.parts, a.allow_unnamed, a.distance_voxels)


if __name__ == "__main__":
    main()
