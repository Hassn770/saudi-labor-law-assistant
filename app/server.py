"""Web server.  Run:  uvicorn app.server:app --reload"""
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.answer import AnswerError, answer
from app.config import RETRIEVAL_MODE, TOP_K
from app.retrieve import Retriever
from app.rewrite import rewrite

STATIC = Path(__file__).parent / "static"
app = FastAPI(title="اسأل النظام")
app.mount("/static", StaticFiles(directory=STATIC), name="static")

_retriever: Retriever | None = None


def retriever() -> Retriever:
    global _retriever
    if _retriever is None:
        _retriever = Retriever()
    return _retriever


@app.on_event("startup")
def warm_up():
    """Load the index and the embedding model now, so the first visitor doesn't wait for it."""
    try:
        retriever().search("اختبار", k=1)
    except FileNotFoundError:
        pass


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/info")
def info():
    try:
        r = retriever()
    except FileNotFoundError:
        return {"ready": False, "laws": [], "articles": 0}
    index: dict[str, dict[str, int]] = {}
    for a in r.articles:  # keeps document order
        sections = index.setdefault(a["law"], {})
        sections[a["section"]] = sections.get(a["section"], 0) + 1
    return {
        "ready": True,
        "laws": list(index),
        "articles": len(r.articles),
        "index": [
            {"law": law, "sections": [{"title": t, "count": c} for t, c in secs.items()]}
            for law, secs in index.items()
        ],
    }


@app.post("/api/ask")
def ask(body: Ask):
    try:
        r = retriever()
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))
    t0 = time.perf_counter()
    # Without the semantic model (e.g. on Vercel, where PyTorch is too large) keyword search needs a wider net:
    # on evals/questions.jsonl, keyword+rewrite found 63/72 at 8 articles and 66/72 at 10 (72/72 after the dialect glossary grew).
    k = TOP_K if r.dense_available else max(TOP_K, 10)
    hits = r.search(body.question, k=k, mode=RETRIEVAL_MODE, rewritten=rewrite(body.question))
    try:
        result = answer(body.question, hits)
    except AnswerError as e:
        status, msg = {
            "auth": (500, "المساعد الذكي غير مهيأ حالياً. (المطوّر: تأكد من مفتاح API في ملف .env)"),
            "rate_limit": (429, "ضغط كبير حالياً، جرّب بعد لحظات."),
            "bad_output": (502, "وصلت إجابة غير مكتملة، جرّب مرة ثانية."),
        }.get(e.kind, (502, "تعذّر الاتصال بخدمة الذكاء الاصطناعي."))
        raise HTTPException(status, msg)
    slim = lambda a: {k: a.get(k) for k in ("id", "law", "label", "number", "section", "status", "text")}
    by_id = {a["id"]: slim(a) for a in hits}
    return {
        "found": result["found"],
        "answer": result["answer"],
        "unverified": bool(result.get("unverified")),
        "sources": [by_id[c] for c in result["citations"]],
        "retrieved": list(by_id.values()),
        "ms": round((time.perf_counter() - t0) * 1000),
        "usage": result.get("usage"),
    }
