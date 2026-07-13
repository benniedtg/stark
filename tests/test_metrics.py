import pytest
from stark.baselines.metrics import mae, rmse
from stark.baselines.popularity import PopularityBaseline

def test_rmse_known_value():
    # residuals 1 and 3 -> RMSE = sqrt((1+9)/2) = sqrt(5); distinct from MAE=2 so this
    # pins RMSE's square/sqrt, not just "some error metric".
    assert rmse([3.0, 7.0], [4.0, 4.0]) == pytest.approx(5 ** 0.5, abs=1e-6)


def test_mae_known_value():
    assert mae([3.0, 7.0], [4.0, 4.0]) == pytest.approx(2.0, abs=1e-6)


def test_popularity_predicts_item_mean_and_falls_back_to_global():
    # item A rated {4,2} -> mean 3; global mean over all = (4+2+5)/3 = 3.6667
    train = [("uX", "A", 4), ("uY", "A", 2), ("uZ", "B", 5)]
    model = PopularityBaseline().fit(train)
    assert model.predict("uX", "A") == pytest.approx(3.0, abs=1e-6)      # seen -> item mean
    assert model.predict("uW", "C") == pytest.approx(11 / 3, abs=1e-6)   # unseen -> global mean