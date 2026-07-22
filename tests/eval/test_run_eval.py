from types import SimpleNamespace

import numpy as np
import pytest

from stark.eval.run_eval import hnsw_summary_rows, metric_rows


def test_metric_rows_reports_recall_ndcg_mrr_and_coverage_for_mask():
    rankers = [SimpleNamespace(name="a"), SimpleNamespace(name="b")]
    ranks = {
        "a": np.array([1.0, 11.0, np.inf, 5.0]),
        "b": np.array([2.0, 3.0, 4.0, np.inf]),
    }
    mask = np.array([True, False, True, False])

    rows = metric_rows(rankers, ranks, mask, k=3)

    assert rows[0] == ["a", "0.5000", "0.5000", "0.5000", "0.500"]
    assert rows[1][0] == "b"
    assert rows[1][1] == "0.5000"
    assert rows[1][2] == f"{(1 / np.log2(3)) / 2:.4f}"
    assert rows[1][3] == "0.3750"
    assert rows[1][4] == "1.000"


def test_hnsw_summary_rows_reports_segmented_recall_and_handles_empty_masks():
    hits10 = np.array([True, False, True, False])
    hits100 = np.array([True, True, True, False])
    masks = [
        ("all", np.array([True, True, True, False])),
        ("empty", np.array([False, False, False, False])),
    ]

    rows = hnsw_summary_rows(hits10, hits100, masks)

    assert rows == [
        ["all", "3", "0.6667", "1.0000"],
        ["empty", "0", "0.0000", "0.0000"],
    ]
