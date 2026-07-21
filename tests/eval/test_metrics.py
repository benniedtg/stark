import numpy as np
import pytest

from stark.eval.metrics import mrr, ndcg_at_k, rank_of_positive, recall_at_k

# ranks are 1-indexed; np.inf = the positive was never scorable (a miss).
RANKS = [1.0, 2.0, 11.0, np.inf]


def test_recall_counts_ranks_within_k():
    # ranks 1,2 are <=10; 11 and inf are not -> 2/4.
    assert recall_at_k(RANKS, 10) == pytest.approx(0.5)


def test_ndcg_applies_log_discount_and_zeros_misses():
    # 1/log2(1+1)=1.0, 1/log2(2+1)=0.63093; rank 11 (>k) and inf -> 0.
    assert ndcg_at_k(RANKS, 10) == pytest.approx((1.0 + 0.6309297535714574) / 4)


def test_ndcg_boundary_rank_equals_k_is_included():
    # rank exactly k is a hit: 1/log2(11).
    assert ndcg_at_k([10.0], 10) == pytest.approx(1 / np.log2(11))
    assert ndcg_at_k([11.0], 10) == 0.0


def test_mrr_is_mean_reciprocal_rank_with_miss_as_zero():
    assert mrr(RANKS) == pytest.approx((1 + 0.5 + 1 / 11 + 0.0) / 4)


def test_rank_of_positive_counts_strictly_better_negatives():
    # candidate 0 is the positive; higher score = better.
    assert rank_of_positive([5.0, 3.0, 3.0, 7.0]) == 2      # only the 7 outranks it


def test_rank_of_positive_ties_favour_the_positive():
    # Rule 9: a tie must NOT count against the positive (strict >), so all-equal -> rank 1.
    # Switching the rule to >= would make this 3 -> this test is the guard.
    assert rank_of_positive([5.0, 5.0, 5.0]) == 1


def test_rank_of_positive_ignores_unscorable_negatives():
    assert rank_of_positive([1.0, -np.inf, 2.0]) == 2      # -inf never outranks; the 2 does


def test_rank_of_positive_unscorable_positive_is_infinite():
    assert rank_of_positive([-np.inf, 5.0]) == np.inf