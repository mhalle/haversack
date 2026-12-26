"""The `nnunet` catalog (2026-12-22): the nnU-Net model hub's models, installed file by file from
their Hugging Face repos at a pinned revision (ZipManifestEcosystem's files packaging).

Offline: a fake hub - a tiny ResEnc model whose ``fold_all`` checkpoint is an nnU-Net 2.9
``.safetensors`` with fp16 weights, as the hub ships them, plus the Hugging Face tree API that
states each file's sha256 - served through `fetchlib.urlopen`. The manifest entry is written by
the generator's own `entry_for`, so the generator and the install are held to each other.

The oracle for what installs is nnU-Net's own predictor over the served folder: the installed
model must predict what nnU-Net predicts from the hub's files.
"""
import collections
import copy
import hashlib
import importlib.util
import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("nnunetv2")
pytest.importorskip("dynamic_network_architectures")

from haversack import ecosystems as E
from haversack.errors import InputError, ModelNotFound

import test_multifold_surgery as MF

REPO = Path(__file__).resolve().parents[1]
HF = "https://huggingface.co"
HUB_REPO = "MIC-DKFZ/nnUNet_tiny"
REV = "0123456789abcdef0123456789abcdef01234567"
FOLDER = f"Dataset990_Tiny/{MF.FOLDER}"


def _generator():
    spec = importlib.util.spec_from_file_location("gen_nnunet_manifest",
                                                  REPO / "tools" / "gen_nnunet_manifest.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Server:
    """URL -> bytes, as fetchlib.urlopen sees them."""

    def __init__(self, files: dict):
        self.files, self.served = dict(files), collections.Counter()

    def urlopen(self, req, timeout=None):
        url = req.full_url
        if url not in self.files:
            raise AssertionError(f"unexpected URL {url}")
        data = self.files[url]
        self.served[url] += 1
        r = io.BytesIO(data)
        r.status, r.headers = 200, {"Content-Length": str(len(data))}
        return r


def build_hub(tmp: Path):
    """The tiny model as the hub publishes it - the served folder (the oracle), and every URL
    the generator and the install ask for."""
    from nnunetv2.utilities.checkpoints import save_checkpoint_file
    MF.make_model_folder(tmp / "orig", folds=(0,))
    served = tmp / "orig" / MF.FOLDER
    ck = torch.load(served / "fold_0" / "checkpoint_final.pth", weights_only=False)
    ck["network_weights"] = {k: v.half() for k, v in ck["network_weights"].items()}
    ck["init_args"]["fold"] = "all"
    (served / "fold_all").mkdir()
    save_checkpoint_file(ck, str(served / "fold_all" / "checkpoint_final.safetensors"))
    shutil.rmtree(served / "fold_0")
    gen = _generator()
    files = {}
    for rel in ("dataset.json", "plans.json", "fold_all/checkpoint_final.safetensors"):
        files[gen.resolve_url(HUB_REPO, REV, f"{FOLDER}/{rel}")] = (served / rel).read_bytes()
    ckpt = (served / "fold_all" / "checkpoint_final.safetensors").read_bytes()
    api = f"{HF}/api/models/{HUB_REPO}/tree/{REV}/"
    files[api + gen._quote(FOLDER)] = json.dumps(
        [{"type": "file", "path": f"{FOLDER}/{n}", "size": 1} for n in ("dataset.json", "plans.json")]
        + [{"type": "directory", "path": f"{FOLDER}/fold_all"}]).encode()
    files[api + gen._quote(f"{FOLDER}/fold_all")] = json.dumps(
        [{"type": "file", "path": f"{FOLDER}/fold_all/checkpoint_final.safetensors",
          "size": len(ckpt), "lfs": {"oid": hashlib.sha256(ckpt).hexdigest(), "size": len(ckpt)}}]).encode()
    return served, files, gen


def index_model() -> tuple[dict, dict]:
    """The registry's index.json records for the tiny model: (model, dataset)."""
    model = {"repo_id": HUB_REPO, "revision": REV, "tier": "official", "dataset": "tiny",
             "nnunet_dataset": "Dataset990_Tiny", "weights_license": "CC-BY-4.0",
             "citation": ["Isensee, F. et al. (2024). nnU-Net Revisited: A Call for Rigorous "
                          "Validation in 3D Medical Image Segmentation. MICCAI 2024.",
                          "Tiny T (2026). The tiny model. https://doi.org/10.1234/tiny"],
             "default_variant": MF.FOLDER, "recommended_variant": None,
             "needs_external_trainer": False, "external_trainer": None, "nnunet_version": "2.9.0",
             "registered": "2026-12-20",
             "variants": {MF.FOLDER: {"trainer": "nnUNetTrainer", "inference_trainer": None,
                                      "plans": "nnUNetPlans", "configuration": "3d_fullres",
                                      "folds": ["0", "1", "2", "3", "4", "all"],
                                      "has_fold_all": True, "cv_dice": 0.5}}}
    ds = {"short_name": "tiny", "description": "A tiny CT model.", "license": "CC-BY-4.0",
          "license_per_source": {}, "obligations": ["Notice: research only."],
          "acknowledgement": None, "citation": ["Data D (2025). Tiny data. https://doi.org/10.1234/data"],
          "region_based": False, "channel_names": {"0": "CT"}, "imaging_modality": {"0": "CT"},
          "file_ending": ".nii.gz"}
    return model, ds


class _Hub(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.served, cls.files, cls.gen = build_hub(cls.tmp)
        with mock.patch("haversack.fetchlib.urlopen", Server(cls.files).urlopen):
            cls.entry = cls.gen.entry_for(*index_model())

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(dir=self.tmp))
        self.manifest = self.root / "nnunet_weights.json"
        self.write({"tiny": self.entry})
        self.eco = E.NNUNetHubEcosystem(manifest=self.manifest)
        self.server = Server(self.files)

    def write(self, tasks: dict):
        self.manifest.write_text(json.dumps({"tasks": tasks}))

    def install(self, eco=None):
        with mock.patch("haversack.fetchlib.urlopen", self.server.urlopen):
            (eco or self.eco).ensure("tiny", self.root)

    def staging_left(self) -> list:
        bucket = self.root / "nnunet"
        return [p for p in bucket.rglob(".install-*")] if bucket.exists() else []


class TheGeneratorWritesWhatTheInstallChecks(_Hub):

    def test_the_entry_pins_every_file_and_names_the_hubs_variant(self):
        e = self.entry
        self.assertEqual(e["folder"], FOLDER)
        self.assertEqual(e["tag"], REV[:12])
        self.assertEqual(set(e["files"]), {"dataset.json", "plans.json",
                                           "fold_all/checkpoint_final.safetensors"})
        for rel, f in e["files"].items():
            data = self.files[f["url"]]
            self.assertEqual((f["size"], f["sha256"]), (len(data), hashlib.sha256(data).hexdigest()), rel)
            self.assertIn(f"/resolve/{REV}/", f["url"])
        self.assertEqual(e["weights_sha256"], E.files_digest(e["files"]))
        self.assertEqual(e["license"]["weights"], "CC-BY-4.0")
        self.assertIn("training data: CC-BY-4.0", e["license"]["note"])
        self.assertIn("research only", e["license"]["note"])

    def test_nnunets_own_papers_are_left_to_the_catalog_and_engine_records(self):
        refs = self.entry["references"]
        self.assertFalse(any("nnU-Net Revisited" in r for r in refs), refs)
        self.assertTrue(any("10.1234/tiny" in r for r in refs))
        self.assertTrue(any("10.1234/data" in r for r in refs))

    def test_what_the_catalog_does_not_take_is_said_with_its_reason(self):
        model, ds = index_model()
        self.assertIsNone(self.gen._why_not(model, ds))
        cases = [({"channel_names": {"0": "T1", "1": "T2"}}, "2 input channels"),
                 ({"imaging_modality": {"0": "MRI"}}, "modality 'MRI'"),
                 ({"imaging_modality": {"0": ["CT", "MRI"]}}, "several modalities"),
                 ({"region_based": True}, "region-based")]
        for change, why in cases:
            with self.subTest(why=why):
                self.assertIn(why, self.gen._why_not(model, {**ds, **change}))

    def test_a_plans_file_with_another_resampling_is_left_out(self):
        files = dict(self.files)
        plans = copy.deepcopy(MF.PLANS)
        plans["configurations"]["3d_fullres"]["resampling_fn_data"] = "resample_torch_fornnunet"
        url = self.entry["files"]["plans.json"]["url"]
        files[url] = json.dumps(plans).encode()
        with mock.patch("haversack.fetchlib.urlopen", Server(files).urlopen):
            out = self.gen.entry_for(*index_model())
        self.assertIn("resample_torch_fornnunet", out["_excluded"])


class TheInstall(_Hub):

    def test_it_installs_the_files_and_predicts_what_nnunet_predicts_from_them(self):
        self.assertFalse(self.eco.materialized("tiny", self.root))
        self.install()
        folder = self.root / "nnunet" / FOLDER
        for rel in self.entry["files"]:
            self.assertEqual((folder / rel).read_bytes(), (self.served / rel).read_bytes(), rel)
        self.assertTrue(self.eco.materialized("tiny", self.root))
        self.assertEqual(self.staging_left(), [])
        # the umask's mode, as any directory: not mkdtemp's owner-only 0700
        umask = os.umask(0); os.umask(umask)
        self.assertEqual(folder.stat().st_mode & 0o777, 0o777 & ~umask)
        from haversack.weights_fetch import installed_version
        self.assertEqual(installed_version(folder)["tag"], REV[:12])
        spec = self.eco.spec("tiny", self.root)
        self.assertEqual(spec.folds, ("all",))
        self.assertEqual(spec.modality, "CT")
        # the oracle: nnU-Net's predictor on the hub's own folder, fold_all, mirroring off
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
        x = MF.preprocessed()
        p = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=False,
                            perform_everything_on_device=False, device=torch.device("cpu"),
                            verbose=False, allow_tqdm=False)
        p.initialize_from_trained_model_folder(str(self.served), use_folds=("all",),
                                               checkpoint_name="checkpoint_final.safetensors")
        want = p.predict_logits_from_preprocessed_data(x.clone()).float()
        _, got = MF.haversack_logits(folder, ("all",), x)
        self.assertTrue(MF.within_surgery_rounding(got, want))

    def test_a_second_ensure_downloads_nothing(self):
        self.install()
        before = sum(self.server.served.values())
        self.install()
        self.assertEqual(sum(self.server.served.values()), before)

    def test_a_changed_file_is_refused_and_nothing_is_installed(self):
        url = self.entry["files"]["fold_all/checkpoint_final.safetensors"]["url"]
        data = bytearray(self.files[url]); data[-1] ^= 1
        self.server.files[url] = bytes(data)
        with self.assertRaisesRegex(InputError, "not the manifest's"):
            self.install()
        self.assertFalse((self.root / "nnunet" / FOLDER).exists())
        self.assertEqual(self.staging_left(), [])

    def test_a_longer_file_is_cut_off_at_its_pinned_size(self):
        url = self.entry["files"]["plans.json"]["url"]
        self.server.files[url] = self.files[url] + b" " * 10
        with self.assertRaisesRegex(InputError, "more than the manifest's"):
            self.install()
        self.assertFalse((self.root / "nnunet" / FOLDER).exists())

    def test_a_folder_that_is_already_there_is_never_deleted(self):
        folder = self.root / "nnunet" / FOLDER
        folder.mkdir(parents=True)
        (folder / "mine.txt").write_text("the user's")
        with self.assertRaisesRegex(ModelNotFound, "not a complete install"):
            self.install()
        self.assertEqual((folder / "mine.txt").read_text(), "the user's")

    def test_a_missing_or_resized_file_makes_it_not_installed(self):
        self.install()
        folder = self.root / "nnunet" / FOLDER
        (folder / "plans.json").write_text("{}")
        self.assertFalse(self.eco.materialized("tiny", self.root))

    def test_a_pin_to_another_revision_is_refused(self):
        self.install()
        with self.assertRaisesRegex(ModelNotFound, "installed at tag"):
            self.eco.ensure("tiny", self.root, version="ffffffffffff")


class TheManifestMovesToANewCommit(_Hub):
    """The hub moves a model to a new commit and the manifest is regenerated: the install already
    on disk is a complete install of the OLDER commit, runs under its own tag until it is
    removed, and the next install takes the new one - as every catalog does (2026-12-22: the
    first version judged the old install by the new manifest's sizes and refused it)."""

    REV2 = "fedcba9876543210fedcba9876543210fedcba98"

    def moved(self, *, folds_renamed=False) -> dict:
        """The entry at REV2, whose plans.json is another size, served beside REV's files;
        `folds_renamed` makes the new commit ship fold_0 instead of fold_all."""
        gen, entry = self.gen, copy.deepcopy(self.entry)
        entry.update(revision=self.REV2, tag=self.REV2[:12])
        files = {}
        for rel, f in entry["files"].items():
            data = self.files[f["url"]]
            if rel == "plans.json":
                data = data + b"\n" * 7
            if folds_renamed and rel.startswith("fold_all/"):
                rel = "fold_0/" + rel.split("/", 1)[1]
            url = gen.resolve_url(HUB_REPO, self.REV2, f"{FOLDER}/{rel}")
            self.server.files[url] = data
            files[rel] = {"url": url, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        entry["files"] = files
        entry["weights_sha256"] = E.files_digest(files)
        self.write({"tiny": entry})
        return entry

    def test_the_older_install_keeps_running_under_its_own_tag(self):
        from haversack.weights_fetch import installed_version
        self.install()
        self.moved()
        eco = E.NNUNetHubEcosystem(manifest=self.manifest)
        self.assertTrue(eco.materialized("tiny", self.root))
        before = sum(self.server.served.values())
        self.install(eco)                       # nothing to do: it is installed
        self.assertEqual(sum(self.server.served.values()), before)
        folder = self.root / "nnunet" / FOLDER
        self.assertEqual(installed_version(folder)["tag"], REV[:12])   # what keys are built from
        self.assertEqual(eco.spec("tiny", self.root).folds, ("all",))
        self.assertEqual(eco.info("tiny", self.root)["tag"], self.REV2[:12])   # what is offered

    def test_a_pin_says_which_commit_is_installed(self):
        self.install()
        self.moved()
        eco = E.NNUNetHubEcosystem(manifest=self.manifest)
        eco.ensure("tiny", self.root, version=REV[:12])                # the one installed
        with self.assertRaisesRegex(ModelNotFound, f"installed at tag '{REV[:12]}' - remove"):
            eco.ensure("tiny", self.root, version=self.REV2[:12])

    def test_once_removed_the_new_commit_installs(self):
        from haversack.weights_fetch import installed_version
        self.install()
        entry = self.moved()
        eco = E.NNUNetHubEcosystem(manifest=self.manifest)
        folder = self.root / "nnunet" / FOLDER
        shutil.rmtree(folder)
        self.install(eco)
        self.assertEqual(installed_version(folder)["tag"], self.REV2[:12])
        self.assertEqual((folder / "plans.json").stat().st_size, entry["files"]["plans.json"]["size"])

    def test_the_older_install_runs_the_ensemble_it_installed(self):
        self.install()
        self.moved(folds_renamed=True)
        eco = E.NNUNetHubEcosystem(manifest=self.manifest)
        self.assertEqual(eco.info("tiny", self.root)["folds"], [0])      # what is offered
        self.assertEqual(eco.spec("tiny", self.root).folds, ("all",))    # what is on disk

    def test_a_damaged_older_install_is_still_found_and_named(self):
        self.install()
        self.moved()
        eco = E.NNUNetHubEcosystem(manifest=self.manifest)
        folder = self.root / "nnunet" / FOLDER
        (folder / "fold_all" / "checkpoint_final.safetensors").write_bytes(b"short")
        self.assertFalse(eco.materialized("tiny", self.root))
        with self.assertRaisesRegex(ModelNotFound, r"checkpoint_final\.safetensors is 5 bytes"):
            self.install(eco)
        self.assertTrue(folder.exists())                                 # never deleted

    def test_a_record_that_lists_no_files_is_judged_by_the_manifest(self):
        from haversack.weights_fetch import SIDECAR
        self.install()
        sidecar = self.root / "nnunet" / FOLDER / SIDECAR
        rec = json.loads(sidecar.read_text())
        rec.pop("files")
        sidecar.write_text(json.dumps(rec))
        self.assertTrue(self.eco.materialized("tiny", self.root))
        (self.root / "nnunet" / FOLDER / "plans.json").write_text("{}")
        self.assertFalse(self.eco.materialized("tiny", self.root))


class TheResultKey(_Hub):
    """What a server keys an `nnunet:` result by (`serve.weights_versions_of`, the one door every
    key's weights pass): the model folder relative to the weights root, the commit the install
    recorded, and the ensemble. The shipped `msd-spleen` entry, with the tiny model's files
    standing in for its weights."""

    SPLEEN = "Dataset009_Spleen/nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres"

    def key(self, tag: str) -> list:
        from haversack import serve
        from haversack.segmenter import Segmenter
        from haversack.weights_fetch import _write_sidecar
        folder = self.root / "nnunet" / self.SPLEEN
        if not folder.exists():
            shutil.copytree(self.served, folder)
        files = {p: (folder / p).stat().st_size for p in self.entry["files"]}
        _write_sidecar(folder, "msd-spleen", tag, {"url": "https://example.invalid"}, None,
                       extra={"files": files})
        return serve.weights_versions_of(Segmenter(device="cpu", weights=self.root),
                                         "nnunet:msd-spleen")

    def test_the_key_names_the_installed_commit_and_the_ensemble(self):
        self.assertEqual(self.key("56074c79848f"),
                         [f"nnunet/{self.SPLEEN}=56074c79848f", "folds=all"])

    def test_another_installed_commit_is_another_key(self):
        self.assertNotEqual(self.key("56074c79848f"), self.key("0123456789ab"))


class AnEntryIsCheckedWhenUsed(_Hub):

    def refused(self, entry, pattern):
        self.write({"tiny": entry})
        eco = E.NNUNetHubEcosystem(manifest=self.manifest)
        self.assertFalse(eco.materialized("tiny", self.root))
        with self.assertRaisesRegex(ModelNotFound, pattern):
            self.install(eco)
        self.assertFalse((self.root / "nnunet" / "Dataset990_Tiny").exists())

    def test_paths_that_leave_the_folder_are_refused(self):
        for bad in ("../plans.json", "/etc/x", ".hidden/x", "fold_all/../../x", "a\\b"):
            with self.subTest(path=bad):
                e = copy.deepcopy(self.entry)
                e["files"][bad] = dict(e["files"]["plans.json"])
                self.refused(e, "not a plain relative path")

    def test_a_file_without_its_pins_is_refused(self):
        e = copy.deepcopy(self.entry)
        del e["files"]["plans.json"]["sha256"]
        self.refused(e, "states no sha256")

    def test_the_json_files_and_a_checkpoint_are_required(self):
        for name, pattern in (("plans.json", "no plans.json"), ("dataset.json", "no dataset.json"),
                              ("fold_all/checkpoint_final.safetensors", "no fold_")):
            with self.subTest(missing=name):
                e = copy.deepcopy(self.entry)
                del e["files"][name]
                self.refused(e, pattern)

    def test_a_folder_that_is_not_a_model_folder_is_refused(self):
        for folder in ("Dataset990_Tiny", "Dataset990_Tiny/nnUNetTrainer__3d_fullres",
                       f"Dataset990_Tiny/{MF.FOLDER}/fold_all"):
            with self.subTest(folder=folder):
                e = copy.deepcopy(self.entry)
                e["folder"] = folder
                self.refused(e, "'folder' must be")

    def test_two_tasks_on_one_folder_are_refused(self):
        self.write({"tiny": self.entry, "twin": self.entry})
        eco = E.NNUNetHubEcosystem(manifest=self.manifest)
        with self.assertRaisesRegex(ModelNotFound, "same folder"):
            self.install(eco)

    def test_numbered_folds_are_an_ensemble(self):
        files = {"dataset.json": {}, "plans.json": {},
                 "fold_1/checkpoint_final.safetensors": {}, "fold_0/checkpoint_final.pth": {}}
        self.assertEqual(E.ZipManifestEcosystem._file_folds(files), (0, 1))
        self.assertEqual(E.ZipManifestEcosystem._file_folds(
            {"fold_all/checkpoint_final.safetensors": {}, "fold_0/checkpoint_final.pth": {}}), ())


class BeforeInstall(_Hub):

    def test_info_names_the_license_the_references_and_the_ensemble(self):
        info = self.eco.info("tiny", self.root)
        self.assertFalse(info["materialized"])
        self.assertEqual(info["folds"], ["all"])
        self.assertEqual(info["license"]["weights"], "CC-BY-4.0")
        self.assertTrue(any("10.1234/data" in r for r in info["references"]))
        from haversack import attribution
        rec = attribution.for_task("nnunet:tiny", info)
        dois = [r.get("doi") for r in rec["cite"]]
        self.assertEqual(dois[:2], ["10.1234/data", "10.1234/tiny"])     # the task's own first
        self.assertIn("10.1007/978-3-031-72114-4_47", dois)               # the hub's
        self.assertIn("10.1038/s41592-020-01008-z", dois)                 # nnU-Net's
        block = attribution.provenance_block("nnunet:tiny", info)
        self.assertEqual(block["license"]["weights"], "CC-BY-4.0")
        self.assertTrue(all(block["cite"]), block["cite"])                 # every entry identified

    def test_the_label_listing_reads_the_pinned_dataset_json(self):
        url = self.entry["files"]["dataset.json"]["url"]
        asked, files = [], self.files

        class Reader:
            def json(self, u):
                asked.append(u)
                return json.loads(files[u]), {}

        out = self.eco.label_listing("tiny", None, Reader())
        self.assertEqual(asked, [url])
        self.assertEqual(out["segments"], [{"id": "a", "value": 1}, {"id": "b", "value": 2}])
        self.assertEqual(out["source"], {"url": url})
        self.assertEqual(out["modality"], "CT")


class TheShippedManifest(unittest.TestCase):
    """What src/haversack/data/nnunet_weights.json holds, checked offline."""

    @classmethod
    def setUpClass(cls):
        cls.eco = E.NNUNetHubEcosystem()
        cls.raw = json.loads(E.NNUNET_MANIFEST.read_text(encoding="utf-8"))

    def test_every_entry_is_well_formed_and_pinned(self):
        self.assertGreaterEqual(len(self.eco.tasks()), 30)
        for task in self.eco.tasks():
            with self.subTest(task=task):
                e = self.raw["tasks"][task]
                files = self.eco._file_entries(task)
                self.assertEqual(self.eco._folds(task), ("all",))
                self.assertEqual(e["tag"], e["revision"][:12])
                self.assertEqual(e["weights_sha256"], E.files_digest(files))
                self.assertTrue(e["folder"].endswith("/" + e["variant"]))
                for rel, f in files.items():
                    self.assertTrue(f["url"].startswith(f"{e['repository']}/resolve/{e['revision']}/"), rel)
                    self.assertRegex(f["sha256"], r"^[0-9a-f]{64}$")
                self.assertEqual(e["modality"], "CT")
                self.assertTrue(e["license"]["weights"])
                self.assertTrue(all(isinstance(r, str) and r for r in e["references"]))

    def test_what_was_left_out_says_why(self):
        self.assertTrue(self.raw["excluded"])
        self.assertTrue(all(isinstance(v, str) and v for v in self.raw["excluded"].values()))
        self.assertFalse(set(self.raw["excluded"]) & set(self.raw["tasks"]))
        self.assertEqual(len(self.raw["registry_revision"]), 40)


if __name__ == "__main__":
    unittest.main()
