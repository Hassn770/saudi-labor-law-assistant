"""Rewrite a user's everyday/dialect question into the law's formal wording before searching.

One small model call per question. If it fails for any reason, search simply runs on the original
question, so rewriting can only add recall, never block an answer.
"""
import json
import os
from functools import lru_cache

from app.config import DEEPSEEK_MODEL, MODEL, PROVIDER, REWRITE

PROMPT = """مهمتك تحويل سؤال مستخدم عن نظام العمل السعودي إلى صياغة تشبه لغة مواد النظام، لتحسين البحث في نصوص المواد.

- لا تجب عن السؤال، ولا تذكر أرقام مواد.
- اكتب جملة واحدة بلغة نظامية رسمية تعبّر عن نفس المعنى (مثلاً: الراتب = الأجر، الشركة/الكفيل = صاحب العمل، يمشّوني = إنهاء العقد).
- ثم 3 إلى 8 كلمات أو عبارات قصيرة يُرجّح ورودها في نص المادة التي تجيب عن السؤال.
- أعد النتيجة بصيغة json فقط بهذا الشكل:
{"rewritten": "الصياغة النظامية", "keywords": ["كلمة", "عبارة"]}"""


def _parse(text: str) -> str | None:
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    parts = [str(data.get("rewritten") or "")] + [str(k) for k in (data.get("keywords") or []) if k]
    out = " ".join(p for p in parts if p).strip()
    return out or None


def _deepseek(question: str) -> str | None:
    import openai

    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not key:
        return None
    client = openai.OpenAI(api_key=key, base_url="https://api.deepseek.com", timeout=15)
    resp = client.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=[{"role": "system", "content": PROMPT}, {"role": "user", "content": question}],
        response_format={"type": "json_object"},
        max_tokens=300,
        extra_body={"thinking": {"type": "disabled"}},
    )
    return _parse(resp.choices[0].message.content)


def _anthropic(question: str) -> str | None:
    import anthropic

    client = anthropic.Anthropic(timeout=15)
    resp = client.messages.create(
        model=MODEL,
        max_tokens=1000,
        system=PROMPT,
        messages=[{"role": "user", "content": question}],
        output_config={"effort": "low"},
    )
    text = "".join(b.text for b in resp.content if b.type == "text")
    start, end = text.find("{"), text.rfind("}")
    return _parse(text[start:end + 1]) if start >= 0 else None


@lru_cache(maxsize=512)
def rewrite(question: str) -> str | None:
    """Formal rewording + keywords, or None when disabled/unavailable."""
    if not REWRITE:
        return None
    try:
        return _deepseek(question) if PROVIDER == "deepseek" else _anthropic(question)
    except Exception:  # network, auth, quota... fall back to the original question
        return None
