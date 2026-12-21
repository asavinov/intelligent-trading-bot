import pandas as pd
import pytest

from itb.common.classifier_lc import train_predict_lc


@pytest.mark.parametrize("scale", [True, False])
def test_logistic_regression_smoke(scale):
    features = pd.DataFrame({"signal": [-2., -1., 1., 2.]}, index=[3, 5, 7, 9])
    labels = pd.Series([0, 0, 1, 1], index=features.index)
    config = {"params": {"is_scale": scale}, "train": {"max_iter": 100}}

    predictions = train_predict_lc(features, labels, features, config)

    assert predictions.index.equals(features.index)
    assert predictions.between(0, 1).all()
    assert predictions.iloc[0] < 0.5 < predictions.iloc[-1]
