"""Offline tests for the DeepSeek path, using a fake client shaped like the OpenAI SDK response."""
import json
from types import SimpleNamespace as NS

import openai
import pytest

import app.answer as A

ARTS = [{"id": "نظام العمل#75", "law": "نظام العمل", "label": "المادة (75)", "text": "نص تجريبي"}]


class FakeCompletions:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def create(self, **kw):
        self.calls.append(kw)
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return NS(choices=[NS(message=NS(content=out))], usage=NS(prompt_tokens=100, completion_tokens=20))


def use_fake(monkeypatch, outputs):
    fake = FakeCompletions(outputs)
    monkeypatch.setattr(A, "_deepseek_client", NS(chat=NS(completions=fake)))
    monkeypatch.setattr(A, "PROVIDER", "deepseek")
    return fake


def test_deepseek_parses_and_drops_invented_citations(monkeypatch):
    out = json.dumps({"found": True, "answer": "30 يوماً", "citations": ["نظام العمل#75", "نظام العمل#999"]}, ensure_ascii=False)
    fake = use_fake(monkeypatch, [out])
    res = A.answer("سؤال", ARTS)
    assert res["citations"] == ["نظام العمل#75"]
    assert res["usage"] == {"input": 100, "output": 20}
    call = fake.calls[0]
    assert call["response_format"] == {"type": "json_object"}
    assert call["extra_body"] == {"thinking": {"type": "disabled"}}
    assert "json" in call["messages"][0]["content"]  # required by DeepSeek JSON mode


def test_deepseek_retries_blank_content(monkeypatch):
    good = json.dumps({"found": False, "answer": "لا تغطي المواد", "citations": []}, ensure_ascii=False)
    fake = use_fake(monkeypatch, ["   ", good])
    assert A.answer("سؤال", ARTS)["found"] is False
    assert len(fake.calls) == 2


def test_deepseek_gives_up_after_two_bad_outputs(monkeypatch):
    use_fake(monkeypatch, ["", "not json"])
    with pytest.raises(A.AnswerError) as e:
        A.answer("سؤال", ARTS)
    assert e.value.kind == "bad_output"


def test_missing_deepseek_key_is_auth_error(monkeypatch):
    monkeypatch.setattr(A, "_deepseek_client", None)
    monkeypatch.setattr(A, "PROVIDER", "deepseek")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(A.AnswerError) as e:
        A.answer("سؤال", ARTS)
    assert e.value.kind == "auth"


def test_missing_claude_key_is_auth_error(monkeypatch):
    import anthropic

    for v in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setattr(A, "PROVIDER", "anthropic")
    monkeypatch.setattr(A, "_anthropic_client", anthropic.Anthropic(api_key=None, auth_token=None))
    with pytest.raises(A.AnswerError) as e:
        A.answer("سؤال", ARTS)
    assert e.value.kind == "auth"


def test_deepseek_auth_error_is_mapped(monkeypatch):
    try:
        import httpx2 as httpx  # newer openai SDKs
    except ImportError:
        import httpx

    req = httpx.Request("POST", "https://api.deepseek.com/chat/completions")
    err = openai.AuthenticationError("bad key", response=httpx.Response(401, request=req), body=None)
    use_fake(monkeypatch, [err])
    with pytest.raises(A.AnswerError) as e:
        A.answer("سؤال", ARTS)
    assert e.value.kind == "auth"
