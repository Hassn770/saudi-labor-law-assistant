"""Arabic text normalization and tokenization for keyword search."""
import re

_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
_TATWEEL = "ـ"
_ARABIC_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_NON_WORD = re.compile(r"[^\w]+", re.UNICODE)

STOPWORDS = {
    "في", "من", "على", "الى", "عن", "او", "ان", "ما", "لا", "هل", "كم", "اذا",
    "مع", "هذا", "هذه", "ذلك", "التي", "الذي", "الذين", "كان", "كانت", "يكون",
    "بعد", "قبل", "كل", "اي", "ثم", "حتى", "عند", "لم", "لن", "قد", "به", "بها",
    "له", "لها", "هو", "هي", "انا", "انت", "وش", "ايش", "ابي", "ابغى", "ابغا",
}


def to_western_digits(text: str) -> str:
    return text.translate(_ARABIC_INDIC)


def normalize(text: str) -> str:
    text = to_western_digits(text)
    text = _DIACRITICS.sub("", text).replace(_TATWEEL, "")
    text = re.sub("[إأآٱ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    return text.lower()


def _light_stem(tok: str) -> str:
    # Strip common prefixes (و، ف، ب، ل، ك + ال) and a few suffixes.
    for p in ("وال", "فال", "بال", "كال", "لل", "ال"):
        if tok.startswith(p) and len(tok) - len(p) >= 2:
            tok = tok[len(p):]
            break
    else:
        if tok[:1] in "وفب" and len(tok) > 3:
            tok = tok[1:]
    for s in ("ات", "ون", "ين", "ها", "هم", "ه"):
        if tok.endswith(s) and len(tok) - len(s) >= 3:
            tok = tok[: -len(s)]
            break
    return tok


# Everyday words -> the wording the law actually uses (applied to queries only).
SYNONYMS = {
    "استقاله": "انهاء العقد اشعار العامل",
    "استقيل": "انهاء العقد اشعار العامل",
    "استقالتي": "انهاء العقد اشعار العامل",
    "تمشيني": "انهاء العقد اشعار صاحب العمل",
    "يمشيني": "انهاء العقد اشعار صاحب العمل",
    "يمشوني": "انهاء العقد اشعار صاحب العمل",
    "تفنشني": "انهاء العقد اشعار صاحب العمل",
    "يفنشوني": "انهاء العقد اشعار صاحب العمل",
    "فنشوني": "انهاء العقد اشعار صاحب العمل",
    "تبلغني": "اشعار كتابي",
    "يبلغني": "اشعار كتابي",
    "فصل": "انهاء العقد فسخ",
    "فصلني": "انهاء العقد فسخ",
    "طرد": "انهاء العقد فسخ",
    "طردني": "انهاء العقد فسخ",
    "راتب": "اجر دفع صرف",
    "راتبي": "اجر دفع صرف",
    "رواتب": "اجور دفع صرف",
    "معاش": "اجر",
    "معاشي": "اجر",
    "استلم": "دفع صرف اجر",
    "استلمت": "دفع صرف اجر",
    "نستلم": "دفع صرف اجر",
    "يصرف": "دفع صرف اجر",
    "تاخر": "دفع صرف موعد استحقاق",
    "تاخير": "دفع صرف موعد استحقاق",
    "متاخر": "دفع صرف موعد استحقاق",
    "متاخره": "دفع صرف موعد استحقاق",
    "عطاني": "دفع اجر",
    "تحول": "دفع صرف اجر",
    "يحولون": "دفع صرف اجر",
    "فلوس": "اجر مبالغ مستحقه",
    "اوفرتايم": "ساعات اضافيه",
    "ولاده": "وضع",
    "حامل": "وضع",
    "بيبي": "وضع اجازه",
    "البيبي": "وضع اجازه",
    "اجيب": "وضع",
    "ولدت": "وضع اجازه",
    "دوام": "ساعات العمل",
    "الدوام": "ساعات العمل",
    "شغل": "عمل",
    "الشغل": "العمل",
    "كفيل": "صاحب العمل",
    "الكفيل": "صاحب العمل",
    "مديري": "صاحب العمل",
}


def expand_query(text: str) -> str:
    extra = []
    for w in _NON_WORD.sub(" ", normalize(text)).split():
        for cand in (w, w[2:] if w.startswith("ال") else None, w[1:] if w[:1] in "وب" else None):
            if cand and cand in SYNONYMS:
                extra.append(SYNONYMS[cand])
                break
    return text + (" " + " ".join(extra) if extra else "")


def tokenize(text: str) -> list[str]:
    toks = _NON_WORD.sub(" ", normalize(text)).split()
    return [_light_stem(t) for t in toks if t not in STOPWORDS and len(t) > 1]
