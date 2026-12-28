import pytest
from src import config


def test_precedence(monkeypatch):
    monkeypatch.setattr(config, "_local", {"MAX_CONTACTS": "25"})
    monkeypatch.delenv("MAX_CONTACTS", raising=False)
    assert config.number("MAX_CONTACTS", 100, 1, 100000) == 25
    monkeypatch.setenv("MAX_CONTACTS", "40")
    assert config.number("MAX_CONTACTS", 100, 1, 100000) == 40


@pytest.mark.parametrize("value", ["nan", "1.1", "-1", "", "abc"])
def test_invalid_rate(monkeypatch, value):
    monkeypatch.setenv("SAVE_RATE", value)
    with pytest.raises(ValueError, match="SAVE_RATE"):
        config.number("SAVE_RATE", 0.2, 0, 1)
