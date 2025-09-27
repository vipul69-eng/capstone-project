# vector_store.py
import os, json
from pathlib import Path
from typing import List, Dict, Tuple
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

class FAISSStore:
    def __init__(self, model_name: str, device: str = "cpu"):
        self.embedder = SentenceTransformer(model_name, device=device)
        self.index = None
        self.metadata: List[Dict] = []

    def encode(self, texts: List[str]) -> np.ndarray:
        emb = self.embedder.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)
        return np.array(emb).astype("float32")

    def build(self, docs: List[Dict]):
        texts = [d["text"] for d in docs]
        X = self.encode(texts)
        dim = X.shape[1]
        self.index = faiss.IndexFlatIP(dim)  # cosine ~ inner product with normalized vectors
        self.index.add(X)
        self.metadata = [d["metadata"] for d in docs]

    def save(self, out_dir: str):
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(Path(out_dir) / "index.faiss"))
        with open(Path(out_dir) / "meta.jsonl", "w", encoding="utf-8") as f:
            for m in self.metadata:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")

    def load(self, in_dir: str):
        self.index = faiss.read_index(str(Path(in_dir) / "index.faiss"))
        self.metadata = []
        with open(Path(in_dir) / "meta.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                self.metadata.append(json.loads(line))

    def search(self, query: str, top_k: int) -> List[Tuple[Dict, float]]:
        q = self.encode([query])
        D, I = self.index.search(q, top_k)
        results = []
        for idx, score in zip(I[0], D[0]):
            if idx == -1:
                continue
            results.append((self.metadata[idx] | {"score": float(score)}, float(score)))
        return results

    def search_with_texts(self, query: str, top_k: int, chunks_path: str) -> List[Dict]:
        # Return texts with metadata for RAG
        with open(chunks_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        q = self.encode([query])
        # Build a matrix if not available; we rely on stored FAISS without texts, so re-embed is required for new data only
        # Here, we trust index order corresponds to lines order; for safety, store text order as part of metadata.
        D, I = self.index.search(q, top_k)
        results = []
        for idx, score in zip(I[0], D[0]):
            if idx == -1:
                continue
            rec = json.loads(lines[idx])
            rec["metadata"]["score"] = float(score)
            results.append(rec)
        return results
