"""Meaning-based (semantic) embeddings without PyTorch.

Runs multilingual-e5-small exported to ONNX at half precision (fp16, 235 MB) with onnxruntime.
Checked against the original PyTorch model on all 240 articles: cosine similarity 1.0000, and the
same 72/72 on evals/questions.jsonl. Small enough to run on Vercel (500 MB function limit).
Model files are fetched by app/model_files.py (too large for GitHub).
"""
import os
from pathlib import Path

import numpy as np

from app.model_files import model_dir


class Embedder:
    def __init__(self, folder: Path | None = None):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        d = folder or model_dir()
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.tok.enable_truncation(512)
        self.tok.enable_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))
        self.sess = ort.InferenceSession(str(d / "onnx/model_fp16.onnx"), opts, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}

    def encode(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        """Mean-pooled, L2-normalised embeddings (the e5 recipe). Prefix texts with "query: " or "passage: "."""
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tok.encode_batch(texts[i:i + batch_size])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feeds = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.inputs:
                feeds["token_type_ids"] = np.zeros_like(ids)
            hidden = self.sess.run(None, feeds)[0].astype(np.float32)
            m = mask[..., None].astype(np.float32)
            vec = (hidden * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
            out.append(vec / np.linalg.norm(vec, axis=1, keepdims=True))
        return np.vstack(out)
