"""Measure retrieval (free) and, optionally, answers (uses the Claude API = costs money).

questions.jsonl, one per line:
  {"question": "...", "law": "نظام العمل", "expected": ["المادة (75)"], "answerable": true}
`expected` holds article labels exactly as they appear in data/index/articles.json.
For questions the laws do NOT cover, use "expected": [] and "answerable": false.

Usage:
  python -m evals.run_eval                 # retrieval only, all modes
  python -m evals.run_eval --answers       # also grade Claude's answers
"""
import argparse
import json
import time
from pathlib import Path

from app.config import TOP_K
from app.retrieve import Retriever

HERE = Path(__file__).parent


def load(path: Path) -> list[dict]:
    rows = [json.loads(l) for l in path.read_text("utf-8").splitlines() if l.strip() and not l.startswith("//")]
    return [r for r in rows if not r["question"].startswith("TODO")]


def key(a: dict) -> tuple[str, str]:
    return a["law"], a["label"]


def eval_retrieval(r: Retriever, rows: list[dict], mode: str, k: int, use_rewrite: bool = False) -> dict:
    from app.rewrite import rewrite

    hits, rr, n = 0, 0.0, 0
    by_style: dict[str, list[int]] = {}
    misses = []
    for row in rows:
        if not row["expected"]:
            continue
        n += 1
        want = {(row["law"], e) for e in row["expected"]}
        rw = rewrite(row["question"]) if use_rewrite else None
        got = [key(a) for a in r.search(row["question"], k=k, mode=mode, rewritten=rw)]
        ok = any(g in want for g in got)
        hits += ok
        rr += next((1 / (i + 1) for i, g in enumerate(got) if g in want), 0)
        s = by_style.setdefault(row.get("style", "-"), [0, 0])
        s[0] += ok
        s[1] += 1
        if not ok:
            misses.append(row["question"])
    return {
        "mode": mode, f"recall@{k}": round(hits / n, 3) if n else 0, "mrr": round(rr / n, 3) if n else 0, "n": n,
        "by_style": {k2: f"{a}/{b}" for k2, (a, b) in by_style.items()}, "misses": misses,
    }


def eval_answers(r: Retriever, rows: list[dict], mode: str, k: int) -> dict:
    from app.answer import answer

    correct_cite = correct_refusal = answerable = unanswerable = 0
    tokens_in = tokens_out = 0
    t0 = time.perf_counter()
    for row in rows:
        hits = r.search(row["question"], k=k, mode=mode)
        res = answer(row["question"], hits)
        if res.get("usage"):
            tokens_in += res["usage"]["input"]
            tokens_out += res["usage"]["output"]
        cited = {key(a) for a in hits if a["id"] in res["citations"]}
        if row["answerable"]:
            answerable += 1
            correct_cite += res["found"] and any((row["law"], e) in cited for e in row["expected"])
        else:
            unanswerable += 1
            correct_refusal += not res["found"]
    return {
        "cited_correct_article": correct_cite / answerable if answerable else None,
        "said_not_found_when_uncovered": correct_refusal / unanswerable if unanswerable else None,
        "avg_seconds": round((time.perf_counter() - t0) / len(rows), 2),
        "tokens_in": tokens_in, "tokens_out": tokens_out,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=Path, default=HERE / "questions.jsonl")
    ap.add_argument("--k", type=int, default=TOP_K)
    ap.add_argument("--answers", action="store_true", help="also call Claude (costs money)")
    ap.add_argument("--mode", default="hybrid", help="retrieval mode for --answers")
    ap.add_argument("--rewrite", action="store_true", help="also measure search with question rewriting (costs money)")
    args = ap.parse_args()

    rows = load(args.file)
    if not rows:
        raise SystemExit(f"No questions in {args.file}. Fill it first (see the docstring).")
    r = Retriever()
    modes = ["bm25"] + (["dense", "hybrid"] if r.dense_available else [])
    report = {"retrieval": [eval_retrieval(r, rows, m, args.k) for m in modes]}
    if args.rewrite:  # one small model call per question (costs money)
        res = eval_retrieval(r, rows, modes[-1], args.k, use_rewrite=True)
        res["mode"] += "+rewrite"
        report["retrieval"].append(res)
    if args.answers:
        report["answers"] = eval_answers(r, rows, args.mode, args.k)

    out = HERE / "results"
    out.mkdir(exist_ok=True)
    path = out / f"eval-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nsaved -> {path}")


if __name__ == "__main__":
    main()
