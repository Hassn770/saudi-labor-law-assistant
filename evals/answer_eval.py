"""End-to-end accuracy: search -> answer, several runs per question. Calls the model (costs money).

For every question in evals/questions.jsonl, `--runs` times:
  - reached : did the expected article reach the model (in the retrieved articles)?
  - cited   : did the answer cite the expected article?
  - found   : did the model say it found an answer (should be False for out-of-scope questions)?
  - ungrounded numbers : numbers in the answer that appear in none of the cited articles
                         (article text number words like "ثلاثين" are converted to digits first)
  - stable  : were the cited articles the same in every run?

Usage:
  python -m evals.answer_eval --runs 3
  python -m evals.answer_eval --runs 3 --url https://saudi-labor-law-assistant.vercel.app/api/ask

With --url the questions go to a running server's /api/ask instead of the local code, so the deployed
site can be measured the same way. The server caches its rewrite per question (lru_cache), so runs that
land on the same warm instance may reuse one rewrite: "stable" can look a little better than locally.
"""
import argparse
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from app.answer import AnswerError, answer
from app.config import RETRIEVAL_MODE, TOP_K
from app.retrieve import Retriever
from app.rewrite import rewrite
from evals.run_eval import load

HERE = Path(__file__).parent

from app.verify import numbers  # shared with the answer step


def score_run(answer_text: str, labels: list[str], cited: list[dict], hits: list[dict], question: str = "") -> dict:
    ans_nums = numbers(answer_text) - numbers(question)
    cited_nums = set().union(*(numbers(a["text"]) for a in cited)) if cited else set()
    all_nums = set().union(*(numbers(a["text"]) for a in hits)) if hits else set()
    return {"ungrounded": sorted(ans_nums - cited_nums), "ungrounded_anywhere": sorted(ans_nums - all_nums)}


def ask_remote(url: str, question: str, timeout: float = 90) -> dict:
    """POST to a deployed /api/ask. Returns the server's JSON, or {"error": kind} like AnswerError."""
    req = urllib.request.Request(
        url, data=json.dumps({"question": question}).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "answer-eval"}, method="POST")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            kind = {429: "rate_limit", 500: "auth", 502: "unavailable", 503: "unavailable"}.get(e.code, f"http_{e.code}")
            if e.code not in (429, 502, 503, 504) or attempt == 2:
                return {"error": kind}
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt == 2:
                return {"error": f"network: {e}"}
        time.sleep(2 * (attempt + 1))
    return {"error": "unavailable"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--file", type=Path, default=HERE / "questions.jsonl")
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--url", help="measure a running server instead of the local code, e.g. https://.../api/ask")
    args = ap.parse_args()

    rows = load(args.file)
    if not args.url:
        r = Retriever()
        k = TOP_K if r.dense_available else max(TOP_K, 10)
    results = []
    t_start = time.time()
    for row in rows:
        per = []
        for _ in range(args.runs):
            if args.url:
                res = ask_remote(args.url, row["question"])
                if "error" in res:
                    per.append({"error": res["error"]})
                    continue
                hits, cited = res["retrieved"], res["sources"]
            else:
                rw = rewrite.__wrapped__(row["question"])  # fresh rewrite each run, like separate users
                hits = r.search(row["question"], k=k, mode=RETRIEVAL_MODE, rewritten=rw)
                by_id = {a["id"]: a for a in hits}
                try:
                    res = answer(row["question"], hits)
                except AnswerError as e:
                    per.append({"error": e.kind})
                    continue
                cited = [by_id[c] for c in res["citations"] if c in by_id]
            labels = [a["label"] for a in cited]
            sc = score_run(res["answer"], labels, cited, hits, row["question"])
            per.append({
                "reached": any(a["label"] in row["expected"] for a in hits) if row["expected"] else None,
                "cited": any(l in row["expected"] for l in labels) if row["expected"] else None,
                "found": res["found"],
                "labels": labels,
                "ungrounded": sc["ungrounded"],
                "ungrounded_anywhere": sc["ungrounded_anywhere"],
                "retrieved": [a["label"] for a in hits],
                "answer": res["answer"],
            })
        results.append({**row, "runs": per})
        ok = [p for p in per if "error" not in p]
        print(f"{row['style']:12} cited={sum(bool(p['cited']) for p in ok)}/{len(ok)} "
              f"found={sum(p['found'] for p in ok)}/{len(ok)} "
              f"ungrounded={sum(bool(p['ungrounded']) for p in ok)} | {row['question']}", flush=True)

    ans = [x for x in results if x["expected"]]
    oos = [x for x in results if not x["expected"]]
    runs = lambda xs: [p for x in xs for p in x["runs"] if "error" not in p]
    summary = {
        "tag": args.tag, "target": args.url or "local", "runs_per_question": args.runs, "seconds": round(time.time() - t_start),
        "reached_expected": f"{sum(p['reached'] for p in runs(ans))}/{len(runs(ans))}",
        "cited_expected": f"{sum(p['cited'] for p in runs(ans))}/{len(runs(ans))}",
        "said_found_when_answerable": f"{sum(p['found'] for p in runs(ans))}/{len(runs(ans))}",
        "said_not_found_out_of_scope": f"{sum(not p['found'] for p in runs(oos))}/{len(runs(oos))}",
        "answers_with_number_not_in_cited_articles": f"{sum(bool(p['ungrounded']) for p in runs(ans))}/{len(runs(ans))}",
        "answers_with_number_not_in_any_retrieved_article": f"{sum(bool(p['ungrounded_anywhere']) for p in runs(ans))}/{len(runs(ans))}",
        "questions_with_stable_citations": f"{sum(len({tuple(sorted(p['labels'])) for p in x['runs'] if 'error' not in p}) == 1 for x in ans)}/{len(ans)}",
        "errors": sum("error" in p for x in results for p in x["runs"]),
    }
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    path = out / f"answers-{args.tag}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=1), "utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print("saved ->", path)


if __name__ == "__main__":
    main()
