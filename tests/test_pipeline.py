"""Offline tests. The sample text below is synthetic (made up for testing), not real law."""
from app.arabic import normalize, tokenize
from app.ingest import split_articles
from app.retrieve import Retriever

SAMPLE = """
الباب الأول
تعريفات
المادة الأولى
يسمى هذا النظام نظام الاختبار.
المادة (٢):
يستحق العامل إجازة سنوية مدفوعة الأجر.
الفصل الثاني
المادة 3
إذا أراد أحد الطرفين إنهاء العقد وجب عليه إشعار الطرف الآخر كتابة.
وتحسب مدة الإشعار من تاريخ التبليغ.
"""


def test_normalize():
    assert normalize("إجازةٌ") == "اجازه"
    assert normalize("المادة ٧٥") == "الماده 75"


def test_tokenize_strips_prefixes_and_stopwords():
    toks = tokenize("في الإجازات السنوية")
    assert "في" not in toks
    assert "اجاز" in toks


def test_split_articles():
    arts = split_articles(SAMPLE, "نظام تجريبي")
    assert [a.label for a in arts] == ["المادة الأولى", "المادة (2)", "المادة 3"]
    assert [a.number for a in arts] == [None, 2, 3]
    assert "إشعار" in arts[2].text and "التبليغ" in arts[2].text
    assert arts[2].section == "الفصل الثاني"
    assert arts[0].id == "نظام تجريبي#1"


def test_bm25_finds_right_article():
    from dataclasses import asdict

    arts = [asdict(a) for a in split_articles(SAMPLE, "نظام تجريبي")]
    r = Retriever(arts)
    top = r.search("كم مدة الإشعار لما أنهي العقد؟", k=1, mode="bm25")
    assert top[0]["number"] == 3
    top = r.search("الاجازة السنوية", k=1, mode="bm25")
    assert top[0]["number"] == 2
