from unittest.mock import Mock
import pandas as pd
import pytest
from src import client
from src.features import RAW_COLUMNS


def sample(size):
    return pd.DataFrame([{**dict.fromkeys(RAW_COLUMNS, 1), "customerID": "private",
                          "Churn": "Yes"}] * size)


def test_batch_size_and_privacy(monkeypatch):
    sizes = []

    def respond(path, records):
        assert path == "/predict-batch"
        sizes.append(len(records))
        assert all(r["customerID"] != "private" and "Churn" not in r for r in records)
        return [dict(customerID=r["customerID"], model="test",
                     probability=int(r["customerID"]) / 1000) for r in records]

    monkeypatch.setattr(client, "request", respond)
    probabilities = client.batch_scores(sample(1001), "test")
    assert sizes == [1000, 1]
    assert probabilities.tolist() == [i / 1000 for i in range(1001)]


@pytest.mark.parametrize("reply", [[], [{"customerID": "1", "model": "test", "probability": .8}],
                                   [{"customerID": "0", "model": "test", "probability": 2}]])
def test_bad_predictions_stop_scoring(monkeypatch, reply):
    monkeypatch.setattr(client, "request", Mock(return_value=reply))
    with pytest.raises(client.APIError):
        client.batch_scores(sample(1), "test")


def test_offline(monkeypatch):
    monkeypatch.setattr(client.requests, "request", Mock(side_effect=client.requests.ConnectionError()))
    with pytest.raises(client.APIError, match="src.api"):
        client.request("/health")
