import pytest
from stark.baselines.metrics import mae, rmse
from stark.baselines.popularity import PopularityBaseline

def test_rmse_known_value():
    assert rmse([3.0, 5.0], [4.0, 4.0]) == pytest.approx(1.0, abs=1e-6)


def test_mae_known_value():
    assert mae([3.0, 5.0], [4.0, 4.0]) == pytest.approx(1.0, abs=1e-6)


def test_popularity_predicts_item_mean_and_falls_back_to_global():
    # item A rated {4,2} -> mean 3; global mean over all = (4+2+5)/3 = 3.6667
    train = [("uX", "A", 4), ("uY", "A", 2), ("uZ", "B", 5)]
    model = PopularityBaseline().fit(train)
    assert model.predict("uX", "A") == pytest.approx(3.0, abs=1e-6)      # seen -> item mean
    assert model.predict("uW", "C") == pytest.approx(11 / 3, abs=1e-6)   # unseen -> global mean