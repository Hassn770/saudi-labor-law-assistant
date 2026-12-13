"""Turn a law document (PDF or TXT) into one record per article.

Usage:
    python -m app.ingest data/raw/labor_law.pdf --law "نظام العمل"
"""
import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from app.arabic import to_western_digits
from app.config import ARTICLES_PATH, INDEX_DIR

# A heading line such as:  "المادة (75)" / "المادة 75:" / "المادة الخامسة والسبعون"
_ARTICLE_RE = re.compile(
    r"^\s*(المادة|مادة)\s+(?P<label>\(?\s*\d+\s*\)?|[ء-ي]+(?:\s+[ء-ي]+){0,4})"
    r"\s*[:：\-–]?\s*(?P<rest>.*)$"
)
_SECTION_RE = re.compile(r"^\s*(الباب|الفصل)\s+\S+")


@dataclass
class Article:
    id: str          # stable id, e.g. "نظام العمل#12"
    law: str         # law name
    seq: int         # order inside the law (1-based)
    label: str       # heading as written, e.g. "المادة الخامسة والسبعون"
    number: int | None  # numeric article number when written with digits
    section: str     # nearest chapter heading (الباب / الفصل)
    text: str


def read_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        return "\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8")


def _is_heading(line: str) -> re.Match | None:
    m = _ARTICLE_RE.match(to_western_digits(line))
    if not m:
        return None
    label = m.group("label")
    # Word labels must be short ordinal-like headings, alone on their line.
    if not re.search(r"\d", label) and m.group("rest").strip():
        return None
    return m


def split_articles(text: str, law: str) -> list[Article]:
    articles: list[Article] = []
    section = ""
    current: dict | None = None

    def flush():
        if current and current["lines"]:
            body = re.sub(r"[ \t]+", " ", "\n".join(current["lines"])).strip()
            if body:
                seq = len(articles) + 1
                articles.append(Article(
                    id=f"{law}#{seq}", law=law, seq=seq, label=current["label"],
                    number=current["number"], section=current["section"], text=body,
                ))

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if _SECTION_RE.match(line) and len(line.split()) <= 12:
            section = line
            continue
        m = _is_heading(line)
        if m:
            flush()
            label_raw = m.group("label").strip()
            digits = re.search(r"\d+", label_raw)
            current = {
                "label": f"المادة {label_raw}",
                "number": int(digits.group()) if digits else None,
                "section": section,
                "lines": [m.group("rest").strip()] if m.group("rest").strip() else [],
            }
        elif current is not None:
            current["lines"].append(line)
    flush()
    return articles


def save(articles: list[Article]) -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    existing = []
    if ARTICLES_PATH.exists():
        laws = {a.law for a in articles}
        existing = [a for a in json.loads(ARTICLES_PATH.read_text("utf-8")) if a["law"] not in laws]
    data = existing + [asdict(a) for a in articles]
    ARTICLES_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=1), "utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path)
    ap.add_argument("--law", required=True, help='اسم النظام، مثل "نظام العمل"')
    args = ap.parse_args()
    arts = split_articles(read_text(args.path), args.law)
    save(arts)
    print(f"{args.law}: {len(arts)} articles -> {ARTICLES_PATH}")
    for a in arts[:3]:
        print(f"  - {a.label}: {a.text[:70]}...")


if __name__ == "__main__":
    main()
