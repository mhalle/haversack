"""Regenerate src/haversack/data/nnunet_weights.json from the nnU-Net model hub's registry.

The nnU-Net model hub (MIC-DKFZ, released with nnU-Net 2.9 in December 2026) publishes one
Hugging Face model repo per dataset, ``MIC-DKFZ/nnUNet_<short name>``, each a plain nnU-Net
results folder: ``Dataset<id>_<name>/<trainer>__<plans>__<configuration>/`` with ``dataset.json``,
``plans.json`` and ``fold_{0..4,all}/checkpoint_final.safetensors``, usually for three variants
(nnUNetPlans, ResEnc M, ResEnc L) trained side by side. Its registry, the Hugging Face dataset
``MIC-DKFZ/nnUNet_hub``, pins every model repo to a commit in ``index.json`` and says which
variant the hub runs (``default_variant``: the one the publisher recommends, else the best
cross-validation Dice) and under what license (``weights_license``, from the publisher's
``hub.yaml``; the training data's terms from the dataset card).

This writes one manifest entry per model haversack can run, all of it read from that index
at a pinned registry commit (``REGISTRY_REVISION``): the hub's default variant, its files at the
model repo's pinned revision - ``dataset.json``, ``plans.json`` and the checkpoints of the folds
the hub runs (``fold_all`` where the model has one) - each with its size and sha256 (Hugging
Face states the sha256 of every LFS file; the two json files are downloaded and hashed here),
and the license and citations the hub states. Labels are never written: they are read from the
installed ``dataset.json``, as for every catalog. Nothing is mapped or guessed - a model the
rules below do not take is listed in ``excluded`` with the reason.

What haversack can run, for now (2026-12-22, the user's scope for a first draft): ONE input
channel whose modality is CT; labels, not regions (a sigmoid region model needs the region
naming work that is on hold); and nnU-Net's default resampling, the only one haversack
reproduces (the ``*_torchres`` plans resample in torch, and ``preprocess`` refuses them).

    .venv/bin/python tools/gen_nnunet_manifest.py [--revision SHA] [--only NAME ...] [--check]

``--check`` writes nothing and exits 1 when the registry at ``--revision`` (default: its
current ``main``) would give a different manifest from the packaged one. Move
``REGISTRY_REVISION`` deliberately, and read the changed models' cards when you do.
"""
import argparse
import hashlib
import json
import sys
import urllib.parse
from pathlib import Path

from haversack import fetchlib
from haversack.ecosystems import files_digest

REGISTRY = "MIC-DKFZ/nnUNet_hub"
#: The registry commit this manifest was generated from (2026-12-21 13:22 UTC; index.json
#: generated 2026-12-20 09:21 UTC, 82 models).
REGISTRY_REVISION = "2d8159c4f8191422fc4cfedcbe2425bb31ca5c47"
DEST = Path(__file__).resolve().parents[1] / "src" / "haversack" / "data" / "nnunet_weights.json"
#: The modalities this catalog takes. CT alone in the first draft; MR models need their
#: normalization checked against haversack's before they are added.
MODALITIES = {"CT"}
#: nnU-Net's default resampling, the only one haversack reproduces (preprocess.py).
DEFAULT_RESAMPLING = "resample_data_or_seg_to_shape"
HF = "https://huggingface.co"
#: Papers attribution.json already cites for every task of this catalog (the ecosystem's
#: "nnU-Net Revisited", the engine's nnU-Net), matched by title in a model's citations.
CITED_ELSEWHERE = ("nnU-Net Revisited: A Call for Rigorous Validation",
                   "nnU-Net: a self-configuring method")


def _quote(path: str) -> str:
    return "/".join(urllib.parse.quote(p, safe="") for p in path.split("/"))


def resolve_url(repo: str, revision: str, path: str, *, dataset: bool = False) -> str:
    kind = "datasets/" if dataset else ""
    return f"{HF}/{kind}{repo}/resolve/{revision}/{_quote(path)}"


def registry_head(ref: str = "main") -> str:
    return fetchlib.get_json(f"{HF}/api/datasets/{REGISTRY}/revision/{ref}")["sha"]


def tree(repo: str, revision: str, path: str) -> dict:
    """``{path: entry}`` of one directory of a model repo at ``revision`` (not recursive)."""
    url = f"{HF}/api/models/{repo}/tree/{revision}/{_quote(path)}"
    return {e["path"]: e for e in fetchlib.get_json(url)}


def fetch_bytes(url: str, cap: int = 16 << 20) -> bytes:
    with fetchlib.open(url, timeout=120) as r:
        data = r.read(cap + 1)
    if len(data) > cap:
        raise SystemExit(f"{url}: over {cap} bytes for a json file")
    return data


def _why_not(model: dict, ds: dict) -> str | None:
    """Why this catalog does not take ``model``, or None. Decided from the index alone."""
    channels = ds.get("channel_names") or {}
    if len(channels) != 1:
        return f"{len(channels)} input channels (one only, for now)"
    modality = next(iter((ds.get("imaging_modality") or {}).values()), None)
    if isinstance(modality, list):
        # one channel that is CT for some cases and MR for others (AMOS, TopCoW)
        return f"one channel of several modalities {modality}"
    if modality not in MODALITIES:
        return f"modality {modality!r} (this catalog takes {sorted(MODALITIES)})"
    if ds.get("region_based"):
        return "region-based labels (needs the region naming work, on hold)"
    if model.get("needs_external_trainer") or model.get("external_trainer"):
        return "needs an external trainer"
    variant = model["variants"][model["default_variant"]]
    if variant.get("inference_trainer"):
        return f"inference trainer {variant['inference_trainer']!r}"
    if ds.get("file_ending") != ".nii.gz":
        return f"file ending {ds.get('file_ending')!r}"
    return None


def _license(model: dict, ds: dict) -> dict:
    """The task's license record: the weights' as the publisher states it, and the training
    data's terms beside it, word for word from the dataset card."""
    note = [f"training data: {ds['license']}"]
    if ds.get("license_per_source"):
        note.append("by source: " + "; ".join(f"{k}: {v}" for k, v in ds["license_per_source"].items()))
    note += [str(o) for o in ds.get("obligations") or []]
    if ds.get("acknowledgement"):
        note.append(f"required acknowledgement: {ds['acknowledgement']}")
    return {"weights": model["weights_license"],
            "url": f"{HF}/datasets/{REGISTRY}/blob/{REGISTRY_REVISION}/datasets/{model['dataset']}/README.md",
            "note": " | ".join(note)}


def entry_for(model: dict, ds: dict) -> dict:
    repo, rev = model["repo_id"], model["revision"]
    variant_name = model["default_variant"]
    variant = model["variants"][variant_name]
    folder = f"{model['nnunet_dataset']}/{variant_name}"
    where = f"{model['dataset']} ({repo}@{rev[:12]})"
    listing = tree(repo, rev, folder)
    folds = ["all"] if variant.get("has_fold_all") else [str(f) for f in variant["folds"] if f != "all"]
    files = {}
    for name in ("dataset.json", "plans.json"):
        if f"{folder}/{name}" not in listing:
            raise SystemExit(f"{where}: no {name} in {folder}")
        url = resolve_url(repo, rev, f"{folder}/{name}")
        data = fetch_bytes(url)
        files[name] = {"url": url, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    plans = json.loads(fetch_bytes(files["plans.json"]["url"]))
    dataset_json = json.loads(fetch_bytes(files["dataset.json"]["url"]))
    config = plans["configurations"][variant["configuration"]]
    for kind in ("data", "probabilities"):
        # unstated is nnU-Net's default, as preprocess.nnunet_resampling_from_config reads it
        fn = config.get(f"resampling_fn_{kind}") or DEFAULT_RESAMPLING
        if fn != DEFAULT_RESAMPLING:
            return {"_excluded": f"plans resample {kind} with {fn!r}"}
    if plans.get("plans_name") != variant["plans"]:
        raise SystemExit(f"{where}: plans.json says {plans.get('plans_name')!r}, the index {variant['plans']!r}")
    if len(dataset_json.get("channel_names") or {}) != 1:
        raise SystemExit(f"{where}: dataset.json has {len(dataset_json.get('channel_names') or {})} channels")
    for fold in folds:
        sub = f"{folder}/fold_{fold}"
        entries = tree(repo, rev, sub)
        path = f"{sub}/checkpoint_final.safetensors"
        e = entries.get(path)
        if not e or not (e.get("lfs") or {}).get("oid"):
            raise SystemExit(f"{where}: no LFS checkpoint_final.safetensors in fold_{fold}")
        files[f"fold_{fold}/checkpoint_final.safetensors"] = {
            "url": resolve_url(repo, rev, path), "size": int(e["lfs"]["size"]),
            "sha256": e["lfs"]["oid"]}
    # the model's own citations, less nnU-Net's papers: the catalog's and the engine's records
    # cite those with their identifiers, and a free-text copy beside them is a second entry
    references = [str(c) for c in ds.get("citation") or []] + [
        str(c) for c in model.get("citation") or []
        if not any(t.casefold() in str(c).casefold() for t in CITED_ELSEWHERE)]
    return {
        "repository": f"{HF}/{repo}",
        "revision": rev,
        "url": f"{HF}/{repo}/tree/{rev}",
        "tag": rev[:12],
        "folder": folder,
        "dataset_id": model["nnunet_dataset"].split("_", 1)[0].removeprefix("Dataset"),
        "modality": next(iter(ds["imaging_modality"].values())),
        "description": ds["description"],
        "license": _license(model, ds),
        "references": references,
        "variant": variant_name,
        "variant_rule": ("the publisher's recommended variant" if model.get("recommended_variant")
                         else "the best cross-validation Dice of the published variants")
                        + " (the hub's default_variant)",
        "cv_dice": variant.get("cv_dice"),
        "nnunet_version": model.get("nnunet_version"),
        "registered": model.get("registered"),
        "files": files,
        "weights_sha256": files_digest(files),
    }


def build(revision: str, only=None, say=print) -> dict:
    index = json.loads(fetch_bytes(resolve_url(REGISTRY, revision, "index.json", dataset=True), cap=64 << 20))
    if index.get("schema_version") != 2:
        raise SystemExit(f"index.json schema_version {index.get('schema_version')!r}: this generator reads 2")
    datasets = index["datasets"]
    tasks, excluded = {}, {}
    for model in sorted(index["models"], key=lambda m: m["dataset"]):
        name = model["dataset"]
        if only and name not in only:
            continue
        if model.get("tier") != "official":
            excluded[name] = f"tier {model.get('tier')!r}"
            continue
        if name in tasks:
            raise SystemExit(f"{name}: the registry names two models for one dataset; "
                             "this catalog has one task per dataset - decide which")
        why = _why_not(model, datasets[name])
        if why is None:
            entry = entry_for(model, datasets[name])
            why = entry.pop("_excluded", None)
        if why:
            excluded[name] = why
            say(f"  - {name}: {why}")
            continue
        tasks[name] = entry
        say(f"  + {name}: {entry['variant']}, folds {[k.split('/')[0] for k in entry['files'] if k.startswith('fold_')]}")
    return {
        "source": resolve_url(REGISTRY, revision, "index.json", dataset=True),
        "registry": f"{HF}/datasets/{REGISTRY}",
        "registry_revision": revision,
        "index_generated": index.get("generated"),
        "generator": "tools/gen_nnunet_manifest.py",
        "note": ("labels are read from each installed model's own dataset.json, never from here. "
                 "Each task is the hub's default variant of one dataset at the model repo's pinned "
                 "revision; files are pinned by size and sha256 (Hugging Face's LFS oid for "
                 "checkpoints). The hub runs fold_all without test-time mirroring, as haversack does."),
        "excluded": excluded,
        "tasks": tasks,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--revision", help=f"registry commit (default {REGISTRY_REVISION[:12]}; "
                                       "with --check, the registry's current main)")
    ap.add_argument("--only", nargs="*", help="dataset short names to (re)generate")
    ap.add_argument("--check", action="store_true",
                    help="write nothing; exit 1 if the manifest would change")
    args = ap.parse_args(argv)
    revision = args.revision or (registry_head() if args.check else REGISTRY_REVISION)
    print(f"nnU-Net hub registry at {revision}")
    out = build(revision, only=set(args.only) if args.only else None)
    if args.check:
        have = json.loads(DEST.read_text(encoding="utf-8"))
        changed = sorted(n for n in set(have["tasks"]) | set(out["tasks"])
                         if have["tasks"].get(n) != out["tasks"].get(n))
        if changed:
            print(f"would change: {', '.join(changed)}")
            return 1
        print(f"unchanged ({len(out['tasks'])} tasks)")
        return 0
    if args.only and DEST.exists():
        have = json.loads(DEST.read_text(encoding="utf-8"))
        have["tasks"].update(out["tasks"])
        have["excluded"].update(out["excluded"])
        out = {**out, "tasks": dict(sorted(have["tasks"].items())), "excluded": have["excluded"]}
    DEST.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {DEST} ({len(out['tasks'])} tasks, {len(out['excluded'])} excluded)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
