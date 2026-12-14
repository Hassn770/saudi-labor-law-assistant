"""Check that the numbers in an answer come from the cited articles.

Used by the answer step (to catch invented or mis-cited figures) and by evals/answer_eval.py.
Article texts write numbers as words ("(ثلاثين) يوماً", "أربع وعشرين ساعة") while answers often
use digits ("30 يوماً"), so both sides are reduced to sets of digit strings before comparing.
Article references ("المادة (75)") and decree numbers/dates ("م/44", "1446/2/8هـ") are not facts to
verify and are ignored.
"""
import re

from app.arabic import normalize, to_western_digits

_UNITS = {"واحد": 1, "احد": 1, "اثن": 2, "اثنا": 2, "اثني": 2, "اثنين": 2, "ثلاث": 3, "اربع": 4, "خمس": 5,
          "ست": 6, "سبع": 7, "ثمان": 8, "ثماني": 8, "تسع": 9, "عشر": 10}
_TENS = {"عشر": 20, "ثلاث": 30, "اربع": 40, "خمس": 50, "ست": 60, "سبع": 70, "ثمان": 80, "تسع": 90}
_FIXED = {"مايه": 100, "ميه": 100, "مايتين": 200, "مايتا": 200, "الف": 1000, "يومين": 2, "اسبوعين": 2,
          "شهرين": 2, "سنتين": 2, "ساعتين": 2, "نصف": 0.5}

_U = "|".join(sorted(_UNITS, key=len, reverse=True))
_T = "|".join(sorted(_TENS, key=len, reverse=True))
# "واحد وعشرين", "اربعه وعشرين", "خمسه عشر", "ثلاثين", "سته"
_COMPOUND = re.compile(rf"(?<!\w)(?:[وبل])?(?:ال)?({_U})(?:ه|ا|ة)?\s+و(?:ال)?({_T})(?:ون|ين)(?!\w)")
_TEEN = re.compile(rf"(?<!\w)(?:[وبل])?(?:ال)?({_U})(?:ه|ا|ي)?\s+عشر(?:ه)?(?!\w)")
_TENS_RE = re.compile(rf"(?<!\w)(?:[وبل])?(?:ال)?({_T})(?:ون|ين)(?!\w)")
_UNIT_RE = re.compile(rf"(?<!\w)(?:[وبل])?(?:ال)?({_U})(?:ه|ة)?(?!\w)")
_HUNDREDS = re.compile(rf"(?<!\w)(?:[وبل])?(ما[يئ]?ه|مي[هة]|ما[يئ]?تين)\s+و(?:ال)?(?:({_U})(?:ه|ة)?\s+و)?({_T})(?:ون|ين)(?!\w)")  # مائة وثمانين
_DIGITS = re.compile(r"\d+(?:\.\d+)?")


def _words_to_numbers(t: str) -> tuple[set[str], str]:
    found = set()
    for rx, fn in ((_HUNDREDS, lambda m: (200 if "تين" in m.group(1) else 100) + (_UNITS[m.group(2)] if m.group(2) else 0) + _TENS[m.group(3)]),
                   (_COMPOUND, lambda m: _UNITS[m.group(1)] + _TENS[m.group(2)]),
                   (_TEEN, lambda m: _UNITS[m.group(1)] + 10),
                   (_TENS_RE, lambda m: _TENS[m.group(1)]),
                   (_UNIT_RE, lambda m: _UNITS[m.group(1)])):
        for m in rx.finditer(t):
            found.add(str(fn(m)))
        t = rx.sub(" ", t)
    for w, v in _FIXED.items():
        if re.search(rf"(?<!\w)(?:ال)?{w}(?!\w)", t):
            found.add(str(v))
    return found, t


def numbers(text: str, words: bool = True) -> set[str]:
    """Digit strings for every quantity in `text`, ignoring article refs and decree numbers/dates."""
    t = normalize(to_western_digits(text)).replace("٪", "%").replace(",", "")
    t = re.sub(r"\d+\s*/\s*\d+\s*/\s*\d+", " ", t)                      # dates 1446/2/8
    t = re.sub(r"\d{4}\s*ه(?!\w)", " ", t)                               # years 1436هـ
    t = re.sub(r"م\s*/\s*\d+", " ", t)                                    # decree numbers م/44
    t = re.sub(r"(?:ماد[هة]|المادتين|المواد)\s*\(?\s*\d+\s*\)?(?:\s*و\s*\(?\s*\d+\s*\)?)*", " ", t)  # article refs
    found = set(_DIGITS.findall(t))
    if words:
        w, _ = _words_to_numbers(t)
        found |= w
    return found


def check(answer: str, cited: list[dict], retrieved: list[dict], question: str = "") -> dict:
    """Which answer numbers are missing from the cited articles, and which other retrieved article has them.
    Numbers the user wrote in the question ("بعد ست سنين") are not facts to verify."""
    ans = numbers(answer) - numbers(question)
    cited_nums = set().union(*(numbers(a["text"]) for a in cited)) if cited else set()
    missing = ans - cited_nums
    cited_ids = {a["id"] for a in cited}
    add = []
    for a in retrieved:
        if a["id"] in cited_ids or not missing:
            continue
        have = numbers(a["text"]) & missing
        if have:
            add.append(a)
            missing -= have
    return {"missing": sorted(missing), "add": add}
