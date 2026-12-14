"""Semantic search with the fp16 ONNX model. Skipped when the model files are not downloaded."""
import pytest

from app.model_files import LOCAL_DIR, is_complete

pytestmark = pytest.mark.skipif(not is_complete(LOCAL_DIR), reason="run: python -m app.model_files")


def test_paraphrase_is_closer_than_unrelated_text():
    from app.embedder import Embedder

    e = Embedder(LOCAL_DIR)
    q, near, far = e.encode([
        "query: متى لازم الشركة تحول لي فلوس الشهر؟",
        "passage: العمال ذوو الأجور الشهرية تصرف أجورهم مرة في الشهر",
        "passage: يوم الجمعة يوم الراحة الأسبوعية لجميع العمال",
    ])
    assert abs(float(q @ q) - 1.0) < 1e-3  # normalised
    assert float(q @ near) > float(q @ far)


def test_saved_article_vectors_match_index():
    from app.retrieve import Retriever

    r = Retriever()
    assert r.dense_available
    assert r._embeddings.shape == (len(r.articles), 384)
