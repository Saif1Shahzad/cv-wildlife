import numpy as np
import pandas as pd
import pytest

from src.eval import metrics as M
from src.eval.counting import count_metrics
from src.eval.subsets import slice_df


def table():
    # clip, gt, empty?, pred, conf, status
    rows = [
        ("a1", ["Fox"], False, "Fox", "High", "ok"),       # correct
        ("a2", ["Fox"], False, "Deer", "High", "ok"),      # wrong
        ("a3", ["Deer"], False, "Deer", "Low", "ok"),      # correct
        ("a4", ["Deer"], False, "EMPTY", "High", "ok"),    # missed
        ("a5", ["Boar"], False, None, None, "parse_error"),  # parse error (non-empty wrong)
        ("e1", [], True, "EMPTY", "High", "ok"),           # correct reject
        ("e2", [], True, "Fox", "High", "ok"),             # false positive
        ("e3", [], True, "EMPTY", "High", "ok"),           # correct reject
    ]
    df = pd.DataFrame(rows, columns=["clip_id", "gt_species", "is_empty_gt", "pred_label", "pred_conf", "status"])
    df["set"] = ["A_animal"] * 5 + ["B_empty"] * 3
    for c in ("night", "small", "large", "challenging", "multi"):
        df[c] = False
    df["degradation"], df["empty_kind"] = "", ""
    return df


def test_paper_metrics():
    A = slice_df(table(), "all")
    # non-EMPTY animal answers: a1,a2,a3,a5 -> 2 correct / 4
    assert M.acc_non_empty(A) == pytest.approx(0.5)
    assert M.empty_rate(A) == pytest.approx(1 / 5)
    assert M.h_acc(A) == pytest.approx(1 / 2)           # High & non-empty: a1 (ok), a2 (wrong)
    assert M.h_cov(A) == pytest.approx(2 / 5)
    # per-species Acc over non-EMPTY answers: Fox 1/2, Deer 1/1, Boar 0/1 -> mean
    assert M.macro_acc(A) == pytest.approx((0.5 + 1.0 + 0.0) / 3)


def test_added_metrics():
    df = table()
    A = slice_df(df, "all")
    assert M.overall_acc(A) == pytest.approx(2 / 5)
    assert M.overall_acc(df) == pytest.approx(4 / 8)    # + 2 correct rejections
    assert M.miss_rate_on_animals(A) == pytest.approx(1 / 5)
    assert M.fp_rate_on_empties(df) == pytest.approx(1 / 3)
    assert M.parse_error_rate(df) == pytest.approx(1 / 8)
    prf = M.empty_prf(df)                                # pred EMPTY: a4,e1,e3 -> TP 2, FP 1, FN 1
    assert prf["precision"] == pytest.approx(2 / 3) and prf["recall"] == pytest.approx(2 / 3)
    assert prf["f1"] == pytest.approx(2 / 3)


def test_bootstrap_ci_brackets_point():
    A = slice_df(table(), "all")
    lo, hi = M.bootstrap_ci(M.overall_acc, A, n=200, seed=0)
    assert lo <= M.overall_acc(A) <= hi
    assert M.bootstrap_ci(M.overall_acc, A, n=50, seed=3) == M.bootstrap_ci(M.overall_acc, A, n=50, seed=3)


def test_counting():
    m = count_metrics([1, 2, 3, 2], [1, 2, 2, 4])
    assert m["mae"] == pytest.approx(0.75) and m["exact"] == pytest.approx(0.5)
    assert np.isnan(count_metrics([1, 2], [1, 2])["pearson_r"])   # n < 3 guarded
