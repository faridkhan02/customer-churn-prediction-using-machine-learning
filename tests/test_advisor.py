from unittest.mock import Mock
import requests
from src import advisor, config


def test_retrieve(monkeypatch):
    monkeypatch.setattr(config, "ENABLE_RAG", True)
    monkeypatch.setattr(config, "KNOWLEDGE_BASE_PATH", config.ROOT / "data/knowledge")
    monkeypatch.setattr(config, "TOP_K", 1)
    docs = advisor.retrieve("technical support")
    assert len(docs) == 1 and docs[0].startswith("Technical support")
    assert not advisor.retrieve("xyzzy")


def test_groq_guards_and_fallback(monkeypatch):
    send = Mock()
    monkeypatch.setattr(requests, "post", send)
    monkeypatch.setattr(config, "ENABLE_RAG", True)
    monkeypatch.setattr(config, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(config, "ENABLE_GENAI", False)
    monkeypatch.setattr(config, "GROQ_API_KEY", "fake")
    assert advisor.draft("context") is None
    monkeypatch.setattr(config, "ENABLE_GENAI", True)
    monkeypatch.setattr(config, "GROQ_API_KEY", "")
    assert advisor.draft("context") is None
    send.assert_not_called()
    monkeypatch.setattr(config, "GROQ_API_KEY", "fake")
    send.return_value.json.return_value = {"choices": [{"message": {"content": "Review [1]"}}]}
    assert advisor.draft("context") == "Review [1]"
    assert send.call_args.kwargs["json"]["messages"][1]["content"] == "context"
    send.side_effect = requests.Timeout()
    assert advisor.draft("context") is None
