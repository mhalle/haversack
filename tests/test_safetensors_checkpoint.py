"""Models whose checkpoints are nnU-Net 2.9's safetensors files run as the .pth ones do (2026-12-21).

nnU-Net 2.9.0 writes ``checkpoint_final.safetensors`` and no ``.pth``. haversack chose the file by
its ``.pth`` name, so a model trained with 2.9 was refused as having no checkpoint. The files here
are written by nnU-Net's own writer; the reference is haversack on the same weights in ``.pth``,
which test_multifold_surgery holds to nnU-Net's predictor.
"""
import shutil
import unittest
import warnings

import pytest
import torch

checkpoints = pytest.importorskip("nnunetv2.utilities.checkpoints")

from test_multifold_surgery import FOLDS, _Folder, haversack_logits

FINAL = "checkpoint_final"


class TestSafetensorsCheckpoints(_Folder):
    def setUp(self):
        import tempfile
        from pathlib import Path
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.copy = Path(tmp.name) / self.folder.name
        shutil.copytree(self.folder, self.copy)

    def convert(self, fold):
        """The fold's checkpoint as nnU-Net 2.9 writes it, in place of the .pth."""
        pth = self.copy / f"fold_{fold}" / f"{FINAL}.pth"
        ck = torch.load(pth, map_location="cpu", weights_only=False)
        checkpoints.save_checkpoint_file(ck, str(pth.with_suffix(".safetensors")))
        pth.unlink()

    def assertRunsAsThePth(self):
        _, want = haversack_logits(self.folder, FOLDS, self.x)
        _, got = haversack_logits(self.copy, FOLDS, self.x)
        self.assertTrue(torch.equal(got, want), f"max |diff| {(got - want).abs().max().item()}")

    def test_an_ensemble_in_safetensors_is_the_ensemble_in_pth(self):
        for f in FOLDS:
            self.convert(f)
        self.assertEqual(list(self.copy.glob("fold_*/*.pth")), [])
        self.assertRunsAsThePth()

    def test_an_ensemble_with_folds_in_both_formats_loads_every_fold(self):
        self.convert(FOLDS[0])
        self.assertRunsAsThePth()

    def test_a_bare_safetensors_beside_the_pth_is_neither_loaded_nor_warned_about(self):
        # what another tool leaves beside nnU-Net's file: weights with no trainer or plans,
        # which nnU-Net refuses to load as a checkpoint
        from safetensors.torch import save_file
        for f in FOLDS:
            save_file({"w": torch.zeros(1)}, self.copy / f"fold_{f}" / f"{FINAL}.safetensors")
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            self.assertRunsAsThePth()


if __name__ == "__main__":
    unittest.main()
