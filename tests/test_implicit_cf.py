from stark.baselines.implicit_cf import build_csr

def test_build_csr_shape_and_entry():
    pairs = [("u0", 10), ("u0", 11), ("u1", 10)]
    csr, uidx, iidx = build_csr(pairs)
    assert csr.shape == (2, 2)                     # 2 users, 2 items
    assert csr[uidx["u0"], iidx[11]] == 1.0
    assert csr.nnz == 3


def test_build_csr_deterministic_first_seen_order():
    # dict.fromkeys order (not sorted, not set) -> stable user/item -> row binding across runs.
    _csr, uidx, iidx = build_csr([("u5", 99), ("u2", 7)])
    assert uidx == {"u5": 0, "u2": 1}
    assert iidx == {99: 0, 7: 1}