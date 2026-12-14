import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

RAW_DIR = ROOT / "data" / "raw"
INDEX_DIR = ROOT / "data" / "index"
ARTICLES_PATH = INDEX_DIR / "articles.json"
EMBEDDINGS_PATH = INDEX_DIR / "embeddings.npz"  # article vectors + ids, committed

# Which AI writes the answers: "anthropic" (Claude) or "deepseek"
PROVIDER = os.getenv("PROVIDER", "anthropic").strip().lower()
MODEL = os.getenv("ASK_MODEL", "claude-opus-5-5")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-flash")
EFFORT = os.getenv("ASK_EFFORT", "medium")
RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "hybrid")
TOP_K = int(os.getenv("TOP_K", "10"))
# Rewrite the question into the law's wording before searching (one small extra model call)
REWRITE = os.getenv("REWRITE", "on").strip().lower() in ("on", "1", "true", "yes")

# Semantic search model: multilingual-e5-small as fp16 ONNX (see app/embedder.py)
