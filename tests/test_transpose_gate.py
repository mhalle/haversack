"""Which axis orders run without ``allow_transpose`` (2026-12-22).

The two non-identity orders nnU-Net's planner writes, (1, 0, 2) and (2, 0, 1), have matched
nnU-Net's predictor on real weights (dentalsegmentator:base, nnunet:kits2021) and run by
default; the four orders only hand-edited plans can hold still ask for the opt-in. Every order
is also held here to nnU-Net's own predictor on a tiny random model: haversack takes the image
in canonical order and permutes around the network, nnU-Net takes it already permuted, so the
two must agree once the oracle's output is permuted back.
"""
import itertools
import json
import unittest

import pytest
import torch

pytest.importorskip("nnunetv2")

from test_multifold_surgery import (PLANS, make_model_folder, preprocessed,  # noqa: E402
                                   stock_logits, within_surgery_rounding)

from haversack.errors import UnsupportedModel  # noqa: E402
from haversack.network import CHECKED_ORDERS, TorchModel, inverse_perm  # noqa: E402

ALL_ORDERS = list(itertools.permutations((0, 1, 2)))
UNCHECKED = [o for o in ALL_ORDERS if o not in CHECKED_ORDERS]


def folder_with_order(root, order):
    folder = make_model_folder(root, folds=(0,))
    plans = json.loads(json.dumps(PLANS))
    plans["transpose_forward"] = list(order)
    plans["transpose_backward"] = list(inverse_perm(order))
    (folder / "plans.json").write_text(json.dumps(plans))
    return folder


class TheCheckedOrders(unittest.TestCase):
    def test_they_are_exactly_what_nnunets_planner_can_write(self):
        """The planner puts the coarsest axis first and keeps the other two in order - three
        orders, one per choice of coarsest axis. The set must be exactly those."""
        planner = {tuple([a] + [i for i in range(3) if i != a]) for a in range(3)}
        self.assertEqual(CHECKED_ORDERS, planner)


@pytest.mark.parametrize("order", sorted(CHECKED_ORDERS))
def test_a_planner_order_runs_without_the_opt_in(tmp_path, order):
    m = TorchModel(folder_with_order(tmp_path, order), folds=(0,), device="cpu", dtype="fp32")
    assert m.transpose_forward == order


@pytest.mark.parametrize("order", UNCHECKED)
def test_a_hand_edited_order_still_needs_the_opt_in(tmp_path, order):
    folder = folder_with_order(tmp_path, order)
    with pytest.raises(UnsupportedModel, match=r"--allow-transpose") as e:
        TorchModel(folder, folds=(0,), device="cpu", dtype="fp32")
    assert str(order) in str(e.value)
    m = TorchModel(folder, folds=(0,), device="cpu", dtype="fp32", allow_transpose=True)
    assert m.transpose_forward == order


@pytest.mark.parametrize("order", ALL_ORDERS)
def test_every_order_agrees_with_nnunets_predictor(tmp_path, order):
    folder = folder_with_order(tmp_path, order)
    x = preprocessed(shape=(1, 13, 37, 29))                       # canonical (z, y, x)
    m = TorchModel(folder, folds=(0,), device="cpu", dtype="fp32", allow_transpose=True)
    got = m.predict_logits(x.clone()).float().cpu()
    fwd = (0, *(f + 1 for f in order))
    bwd = (0, *(b + 1 for b in inverse_perm(order)))
    want = stock_logits(folder, (0,), x.permute(fwd).contiguous()).permute(bwd)
    assert got.shape == want.shape == (3, 13, 37, 29)
    # the accumulator is fp16, so the surgery's fp32 rounding difference turns into a step now
    # and then (within_surgery_rounding says how much); a wrong permutation moves values by
    # far more than that, since the input is noise
    assert within_surgery_rounding(got, want)


def test_provenance_says_the_order_was_checked():
    """`transpose_validated` follows CHECKED_ORDERS: it says the ORDER has matched nnU-Net,
    which is true of (1, 0, 2) and (2, 0, 1) and of nothing a hand-edited plan holds."""
    import inspect

    from haversack import pipeline
    src = inspect.getsource(pipeline)
    assert '"transpose_validated": m.transpose_forward in CHECKED_ORDERS' in src
