"""Import a law page saved from the Bureau of Experts site (laws.boe.gov.sa).

How that page is built (checked on the Labor Law page, 250 article blocks):
- Each article is a `div.article_item` whose <h3> holds the heading. Headings come in forms like
  "المادة الخامسة والسبعون", "( التاسعة والسبعين مكرر )" and, for renumbered articles,
  "(المادة الحادية والثلاثون بعد المائتين حالياً) (المادة الأربعون بعد المائتين سابقاً)".
- The visible `.HTMLContainer` often holds the ORIGINAL text. Amendments live in a hidden
  `.popup-list`, one `.article_item_popup` per amendment, oldest first.
- Chapter titles (الباب) are <h3>s between or inside article blocks.

Rules, so answers reflect the law in force and nothing is merged by guesswork:
- added       : the block says the article was added; its text is the quoted added text.
- amended     : the latest amendment replaces the whole article; its quoted text is used.
- moved       : the article was renumbered ("نقلها لتكون ..."); the quoted new text is used.
- rewritten   : the article is one of the outputs of a merge ("إعادة صياغة هذه المواد ...
                لتكون في مادتين"); its text is taken from that merge. Later partial amendments
                are appended verbatim.
- superseded  : the article was folded into a merge and no longer exists under its number,
                or it was repealed. Kept for the record, excluded from search.
- amended_partial : original text + all amendment notes verbatim (needs human review).
- original    : no amendments.

Usage:
    python -m app.boe data/raw/labor_law_boe.html --law "نظام العمل"
"""
import argparse
import json
import re
from pathlib import Path

from bs4 import BeautifulSoup

from app.arabic import normalize
from app.config import ARTICLES_PATH

_WS = re.compile(r"[ \t ]+")

_UNITS = {"الاولي": 1, "الاول": 1, "الحاديه": 1, "الثانيه": 2, "الثالثه": 3, "الرابعه": 4, "الخامسه": 5,
          "السادسه": 6, "السابعه": 7, "الثامنه": 8, "التاسعه": 9, "العاشره": 10}
_TENS = {}
for _base, _v in (("العشر", 20), ("الثلاث", 30), ("الاربع", 40), ("الخمس", 50), ("الست", 60),
                  ("السبع", 70), ("الثمان", 80), ("التسع", 90)):
    _TENS[_base + "ون"] = _v  # nominative
    _TENS[_base + "ين"] = _v  # genitive, used in "مكرر" headings and cross references
_HUNDRED = {"المايه", "الميه", "الماييه"}
_TWO_HUNDRED = {"المايتين", "المايتان", "الميتين", "الميتان"}

_QUOTED_AFTER = r"\s*(?:ب)?(?:النص|نصها)\s+(?:ك)?الآتي\s*:?\s*[\"“«](?P<text>.*)[\"”»]"
_FULL_REPLACE = re.compile(r"(?:لتكون|ليكون|يكون|تكون)" + _QUOTED_AFTER, re.S)
_MOVED = re.compile(r"نقلها\s+لتكون.*?" + r"(?:ب)?(?:النص|نصها)\s+(?:ك)?الآتي\s*:?\s*[\"“«](?P<text>.*?)[\"”»]", re.S)
# A merge note folds several articles into fewer new ones. Seen wordings on the Labor Law page:
#   "وإعادة صياغة هذه المواد ... لتكون في مادتين"   (229-241 -> 229, 230)
#   "وإعادة صياغتها ... لتكون في مادتين"            (12, 13, 14 -> 12, 13)
#   "وإعادة صياغتهما ... لتكون في مادة واحدة"       (151, 152 -> 151)
_MERGE = re.compile(r"إعادة\s+صياغ(?:ة\s+هذه\s+المواد|تهما|تها)")
_REPEALED = re.compile(r"(?:تم\s+)?(?:إلغاء|الغاء|ألغيت|الغيت)\s+هذه\s+المادة")
_ARTICLE_LEAD = re.compile(r"^\s*المادة\s+[^:]{2,60}:\s*")


def _clean(text: str) -> str:
    lines = [_WS.sub(" ", l).strip() for l in text.splitlines()]
    return "\n".join(l for l in lines if l)


def ordinal_to_int(text: str) -> int | None:
    """'المادة الخامسة والسبعون بعد المائة' -> 175. Digits are used directly if present."""
    t = normalize(text)
    if m := re.search(r"\d+", t):
        return int(m.group())
    n = 0
    for w in t.replace("(", " ").replace(")", " ").split():
        if w.startswith("و") and w[1:] in _TENS:
            w = w[1:]
        if w in _UNITS:
            n += _UNITS[w]
        elif w in ("عشره", "عشر"):
            n += 10
        elif w in _TENS:
            n += _TENS[w]
        elif w in _HUNDRED:
            n += 100
        elif w in _TWO_HUNDRED:
            n += 200
    return n or None


def _heading(item) -> str | None:
    for h in item.find_all("h3", recursive=False):
        t = _clean(h.get_text(" ")).rstrip(" :：")
        if t and not t.startswith(("الباب", "الفصل")):
            return t
    return None


def parse_heading(heading: str) -> tuple[int | None, bool, int | None]:
    """Return (current number, is_mukarrar, previous number)."""
    prev = None
    if "حالي" in heading:  # "(... حالياً) (... سابقاً)"
        cur_part, _, rest = heading.partition("حالي")
        prev = ordinal_to_int(rest)
        return ordinal_to_int(cur_part), False, prev
    return ordinal_to_int(heading), "مكرر" in heading, prev


def _split_merge(note: str) -> dict[int, str]:
    """Split a merge note ('... على النحو الآتي: "المادة X : ..." "المادة Y : ..."') into {number: text}."""
    out = {}
    parts = re.split(r"[\"“«]\s*(?=المادة\s)", note)
    for p in parts[1:]:
        m = _ARTICLE_LEAD.match(p)
        if not m:
            continue
        n = ordinal_to_int(m.group(0))
        body = p[m.end():]
        body = re.split(r"[\"”»]\s*(?:$|\n)", body, maxsplit=1)[0]
        if n:
            out[n] = _clean(body.strip(" \"”»"))
    return out


def _resolve(original: str, amendments: list[str]) -> tuple[str, str]:
    """(text, status) for a normal article from its original text and amendment history."""
    if original.lstrip("- ").startswith(("أُضيفت", "أضيفت", "اُضيفت", "إضافة")):
        m = _FULL_REPLACE.search(original)
        return (_clean(_ARTICLE_LEAD.sub("", m.group("text"))) if m else original), "added"
    if not amendments:
        return original, "original"
    moved = [i for i, a in enumerate(amendments) if _MOVED.search(a)]
    if moved:
        i = moved[-1]
        text = _clean(_ARTICLE_LEAD.sub("", _MOVED.search(amendments[i]).group("text")))
        # Later notes in the same box may concern other articles (e.g. "إضافة مادة تحمل الرقم ...").
        later = [a for a in amendments[i + 1:] if "هذه المادة" in a and "إضافة مادة" not in a]
        return (_with_notes(text, later), "amended_partial") if later else (text, "moved")
    latest = amendments[-1]
    if _REPEALED.search(latest) and not _FULL_REPLACE.search(latest):
        return original, "superseded"
    m = _FULL_REPLACE.search(latest)
    instructions = len(re.findall(r"(?:لتكون|ليكون|يكون|تكون)\s+(?:ب)?(?:النص|نصها)", latest))
    mentions_part = re.search(r"الفقر|فقرة|البند|بند\s|إلغاء|الغاء|ألغي|الغيت", latest)
    whole = (m and instructions == 1 and not mentions_part
             and re.search(r"(?:عُ?دلت|تعديل|عدلت)\s+(?:هذه\s+)?المادة|هذه المادة", latest[: m.start()]))
    if whole:
        return _clean(m.group("text")), "amended"
    return _with_notes(original, amendments), "amended_partial"


def _with_notes(base: str, notes: list[str]) -> str:
    listed = "\n".join(f"[تعديل {i}] {a}" for i, a in enumerate(notes, 1))
    return f"{base}\n\nالتعديلات الواردة على هذه المادة (الأحدث في الأخير):\n{listed}"


def parse(html: str, law: str) -> tuple[list[dict], list[str]]:
    soup = BeautifulSoup(html, "html.parser")
    log: list[str] = []
    rows: list[dict] = []
    bab = ""
    blocks = soup.find_all(lambda t: t.name == "h3" or "article_item" in (t.get("class") or []))
    for el in blocks:
        if el.name == "h3" and el.find_parent(class_="article_item"):
            continue  # handled with its block
        for h in ([el] if el.name == "h3" else el.find_all("h3", recursive=False)):
            if h.find_parent(class_="popup-list"):
                continue
            t = _clean(h.get_text(" ")).rstrip(" :：")
            if t.startswith("الباب"):
                bab = t
        if el.name == "h3":
            continue
        heading = _heading(el)
        if not heading:
            log.append("- كتلة بلا عنوان مادة (تم تخطيها)")
            continue
        n, mukarrar, prev = parse_heading(heading)
        original = "\n".join(p for p in (_clean(c.get_text("\n")) for c in el.select(".HTMLContainer")
                                         if not c.find_parent(class_="popup-list")) if p)
        amendments = [_clean(p.select_one(".HTMLContainer").get_text("\n"))
                      for p in el.select(".popup-list .article_item_popup") if p.select_one(".HTMLContainer")]
        if n is None:
            log.append(f"- رقم غير مقروء: «{heading}» (تم تخطيها)")
            continue
        rows.append({"n": n, "mukarrar": mukarrar, "prev": prev, "heading": heading, "section": bab,
                     "original": original, "amendments": amendments})

    # Merges: one amendment that folds several articles into new ones.
    merged_text: dict[int, tuple[str, int]] = {}   # new number -> (text, index of merge note)
    for r in rows:
        for i, a in enumerate(r["amendments"]):
            if _MERGE.search(a):
                for k, v in _split_merge(a).items():
                    merged_text.setdefault(k, (v, i))

    articles: list[dict] = []
    for r in rows:
        merge_idx = next((i for i, a in enumerate(r["amendments"]) if _MERGE.search(a)), None)
        if merge_idx is not None and not r["mukarrar"]:
            if r["n"] in merged_text:
                base = merged_text[r["n"]][0]
                later = r["amendments"][merge_idx + 1:]
                if later:  # amended again after the merge (e.g. 151 in 1446): same rules, on the merged text
                    text, status = _resolve(base, later)
                else:
                    text, status = base, "rewritten"
            else:
                text, status = r["original"], "superseded"
        else:
            text, status = _resolve(r["original"], r["amendments"])
        articles.append({**r, "text": text, "status": status})

    # Ids and labels. A current article and a superseded one can share a number (e.g. old 233 vs added 233).
    by_n: dict[tuple[int, bool], list[dict]] = {}
    for a in articles:
        by_n.setdefault((a["n"], a["mukarrar"]), []).append(a)
    out = []
    for a in articles:
        key = f"{a['n']}" + ("-مكرر" if a["mukarrar"] else "")
        label = f"المادة ({a['n']})" + (" مكرر" if a["mukarrar"] else "")
        same = by_n[(a["n"], a["mukarrar"])]
        if len(same) > 1 and a["status"] == "superseded":
            key += "-ملغاة"
            label += " (نص سابق)"
            log.append(f"- {label}: نص قديم حلّ محله نص آخر بنفس الرقم؛ محفوظ للسجل ومستبعد من البحث.")
        elif a["status"] == "superseded":
            log.append(f"- المادة ({a['n']}): لم تعد قائمة بهذا الرقم (دُمجت أو أُلغيت)؛ مستبعدة من البحث.")
        if a["prev"]:
            log.append(f"- المادة ({a['n']}) كانت سابقاً برقم ({a['prev']}).")
        out.append({
            "id": f"{law}#{key}", "law": law, "seq": len(out) + 1, "label": label, "number": a["n"],
            "heading": a["heading"], "section": a["section"], "status": a["status"], "text": a["text"],
            "original": a["original"], "amendments": a["amendments"], "previous_number": a["prev"],
        })
    dupes = [k for k, v in by_n.items() if len([x for x in v if x["status"] != "superseded"]) > 1]
    for n, m in dupes:
        log.append(f"- تنبيه: أكثر من نص نافذ للمادة ({n}){' مكرر' if m else ''}؛ يحتاج مراجعة.")
    return out, log


def report(articles: list[dict], log: list[str], expected_max: int) -> str:
    active = [a for a in articles if a["status"] != "superseded"]
    nums = {a["number"] for a in active}
    missing = sorted(set(range(1, expected_max + 1)) - nums)
    by = lambda s: [a["label"] for a in articles if a["status"] == s]
    return "\n".join([
        f"# تقرير استيراد {articles[0]['law']}",
        f"- كتل المواد في الصفحة الرسمية: {len(articles)}",
        f"- مواد نافذة (تدخل في البحث): {len(active)}",
        f"- أرقام من 1 إلى {expected_max} بلا نص نافذ: {missing or 'لا يوجد'}",
        f"- بلا تعديلات: {len(by('original'))}",
        f"- عُدّلت بالكامل (نص آخر تعديل): {len(by('amended'))}",
        f"- أُعيدت صياغتها ضمن دمج: {by('rewritten')}",
        f"- نُقلت لرقم جديد: {by('moved')}",
        f"- مُضافة: {by('added')}",
        f"- لم تعد قائمة (مستبعدة من البحث): {by('superseded')}",
        f"- عُدّلت جزئياً (أصل + تعديلات حرفياً، تحتاج مراجعة بشرية): {len(by('amended_partial'))}",
        "  " + "، ".join(by("amended_partial")),
        "", "## ملاحظات", *log,
    ])


def save_dicts(arts: list[dict]) -> None:
    ARTICLES_PATH.parent.mkdir(parents=True, exist_ok=True)
    existing = []
    if ARTICLES_PATH.exists():
        laws = {a["law"] for a in arts}
        existing = [a for a in json.loads(ARTICLES_PATH.read_text("utf-8")) if a["law"] not in laws]
    ARTICLES_PATH.write_text(json.dumps(existing + arts, ensure_ascii=False, indent=1), "utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path)
    ap.add_argument("--law", required=True)
    ap.add_argument("--expected-max", type=int, default=245)
    ap.add_argument("--report", type=Path, default=ARTICLES_PATH.parent / "import_report.md")
    args = ap.parse_args()
    arts, log = parse(args.path.read_text("utf-8"), args.law)
    save_dicts(arts)
    rep = report(arts, log, args.expected_max)
    args.report.write_text(rep, "utf-8")
    print(rep)


if __name__ == "__main__":
    main()
