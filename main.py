#!/usr/bin/env python3
# app_rag_groq.py
# Single-file RAG pipeline using Groq API for LLM responses.

import os
import sys
import json
import time
import argparse
import re
from pathlib import Path
from typing import List, Dict, Tuple

from dotenv import load_dotenv
load_dotenv()

# ---- Dependencies ----
# pip install groq sentence-transformers faiss-cpu pypdf tqdm numpy python-dotenv
import numpy as np
from tqdm import tqdm
from pypdf import PdfReader
import faiss
from sentence_transformers import SentenceTransformer

# Groq official SDK
# https://github.com/groq/groq-python
from groq import Groq  # [web:65]


# =======================
# Utility: IO and cleaning
# =======================
def ensure_dir(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)

def read_pdf(path: str) -> str:
    reader = PdfReader(path)
    txt = []
    for p in reader.pages:
        t = p.extract_text() or ""
        txt.append(t)
    return "\n".join(txt)

def clean_text(s: str) -> str:
    s = s.replace("\u00a0", " ")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\s+\n", "\n", s)
    s = re.sub(r"\n\s+", "\n", s)
    return s.strip()

def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    tokens = text.split()
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunks.append(" ".join(tokens[start:end]))
        start += max(1, chunk_size - overlap)
    return chunks


# =======================
# Embeddings + FAISS
# =======================
class VectorStore:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.embedder = SentenceTransformer(model_name)
        self.index = None
        self.metadatas: List[Dict] = []
        self.texts: List[str] = []

    def encode(self, texts: List[str]) -> np.ndarray:
        emb = self.embedder.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
        return np.array(emb).astype("float32")

    def build(self, docs):
        # 1) Filter invalid docs
        docs = [d for d in docs if d.get("text") and isinstance(d["text"], str) and d["text"].strip()]
        if not docs:
            raise ValueError("No non-empty documents to index. Check PDF extraction and chunking.")

        # 2) Collect texts in the exact order that will map to FAISS ids
        texts = [d["text"] for d in docs]

        # 3) Encode -> ensure np.ndarray float32 and 2D shape (N, D)
        X = self.encode(texts)  # should return (N, D)
        import numpy as np
        if X is None:
            raise ValueError("Embedding returned None. Verify encoder and inputs.")
        X = np.asarray(X)
        if X.ndim == 1:
            # Single vector case: force (1, D)
            X = X.reshape(1, -1)
        if X.ndim != 2:
            raise ValueError(f"Expected 2D embeddings, got shape {X.shape}.")
        if X.dtype != np.float32:
            X = X.astype("float32", copy=False)
        if X.shape[0] != len(texts):
            raise ValueError(f"Embeddings count {X.shape[0]} != texts count {len(texts)}.")

        # 4) Optional but recommended: L2-normalize so IP ~ cosine
        norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
        X = X / norms

        # 5) Create FAISS index with matching dimensionality and add vectors
        dim = X.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(X)

        # 6) Save aligned metadata in the same order as texts
        self.metadatas = [d["metadata"] for d in docs]  # ensure attribute name matches your load/save
        self.texts = texts                              # keep texts for retrieval mapping
        self.count = len(docs)

        # 7) Final consistency check
        if self.index.ntotal != len(self.texts) or len(self.texts) != len(self.metadatas):
            raise RuntimeError(
                f"Inconsistent store: index={self.index.ntotal}, texts={len(self.texts)}, meta={len(self.metadatas)}"
            )



    def save(self, out_dir: str):
        ensure_dir(out_dir)
        # Validate arrays
        if self.index is None:
            raise RuntimeError("No FAISS index to save.")
        if len(self.texts) == 0 or len(self.metadatas) == 0:
            raise RuntimeError("Texts or metadata are empty; refuse to save inconsistent store.")
        if len(self.texts) != len(self.metadatas) or self.index.ntotal != len(self.texts):
            raise RuntimeError(f"Mismatch at save: index={self.index.ntotal}, texts={len(self.texts)}, meta={len(self.metadatas)}")

        # Write JSONL first (atomic via temp files)
        tmp_texts = Path(out_dir) / "texts.jsonl.tmp"
        tmp_meta = Path(out_dir) / "meta.jsonl.tmp"
        with open(tmp_texts, "w", encoding="utf-8") as f:
            for t in self.texts:
                f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
        with open(tmp_meta, "w", encoding="utf-8") as f:
            for m in self.metadatas:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")
        os.replace(tmp_texts, Path(out_dir) / "texts.jsonl")
        os.replace(tmp_meta, Path(out_dir) / "meta.jsonl")

        # Save config
        with open(Path(out_dir) / "config.json", "w", encoding="utf-8") as f:
            json.dump({"embedding_model": self.model_name}, f)

        # Write FAISS index last (after JSONL) to avoid states where index exists but JSONL don't
        faiss.write_index(self.index, str(Path(out_dir) / "index.faiss"))


    def load(self, in_dir: str):
        self.index = faiss.read_index(str(Path(in_dir)/"index.faiss"))
        with open(Path(in_dir)/"meta.jsonl","r",encoding="utf-8") as f:
            self.metadatas = [json.loads(l) for l in f]
        with open(Path(in_dir)/"texts.jsonl","r",encoding="utf-8") as f:
            self.texts = [json.loads(l)["text"] for l in f]
        n = self.index.ntotal
        if len(self.texts) != len(self.metadatas) or len(self.texts) != n:
            raise RuntimeError(f"Index/text/meta size mismatch: index={n}, texts={len(self.texts)}, meta={len(self.metadatas)}. Rebuild the index.")
        cfg = json.loads(Path(in_dir, "config.json").read_text(encoding="utf-8"))
        self.model_name = cfg.get("embedding_model", self.model_name)
        if self.embedder is None or self.embedder.__class__.__name__ != SentenceTransformer(self.model_name).__class__.__name__:
            self.embedder = SentenceTransformer(self.model_name)

    def search(self, query, top_k=7):
        q = self.encode([query])
        D, I = self.index.search(q, top_k)
        ids = [i for i in I[0].tolist() if 0 <= i < len(self.texts)]
        scores = [D[0][j] for j, i in enumerate(I[0]) if 0 <= i < len(self.texts)]
        return list(zip(ids, scores))


    def get(self, idx: int) -> Dict:
        return {"text": self.texts[idx], "metadata": self.metadatas[idx]}


# =======================
# Groq LLM
# =======================
def groq_client():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GROQ_API_KEY. Set it in your environment or .env file.")
    client = Groq(api_key=api_key)  # [web:65]
    return client

def groq_chat(messages: List[Dict], model: str = "llama3-70b-8192", temperature: float = 0.2, max_tokens: int = 512) -> str:
    client = groq_client()
    resp = client.chat.completions.create(
        messages=messages,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content


# =======================
# RAG pipeline
# =======================
def build_context(docs: List[Dict], max_chars: int = 4000) -> str:
    buf = []
    total = 0
    for d in docs:
        t = d["text"]
        cite = d["metadata"].get("source", "unknown")
        chunk_id = d["metadata"].get("chunk_id", "")
        segment = f"[Source: {cite} | {chunk_id}]\n{t}"
        if total + len(segment) > max_chars:
            break
        buf.append(segment)
        total += len(segment)
    return "\n\n".join(buf)

def rag_answer(question: str, store: VectorStore, top_k: int = 7, model: str = "llama3-70b-8192", temperature: float = 0.2, max_tokens: int = 512) -> Tuple[str, List[Dict]]:
    hits = store.search(question, top_k=top_k)
    docs = [store.get(i) for i, _ in hits]
    ctx = build_context(docs)
    system_prompt = "You are a precise legal assistant. Answer only using the provided context and include bracketed citations as [Source: path | chunk_id]. You have to give some answer always. If question is in different language other than english then convert question to english then process. (Make sure support is available for chinese, russian, hindi, hinglish)"
    user_prompt = f"Context:\n{ctx}\n\nQuestion: {question}\nAnswer:"
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    answer = groq_chat(messages, model=model, temperature=temperature, max_tokens=max_tokens)
    return answer, docs


# =======================
# Index building from PDFs
# =======================
def index_pdfs(pdf_dir: str, index_dir: str, chunk_size: int = 1000, overlap: int = 200, embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"):
    ensure_dir(index_dir)
    pdfs = sorted(Path(pdf_dir).glob("**/*.pdf"))
    if not pdfs:
        print(f"No PDFs found in: {pdf_dir}")
        return

    records = []
    for pdf in tqdm(pdfs, desc="Indexing PDFs"):
        raw = read_pdf(str(pdf))
        cleaned = clean_text(raw)
        chunks = chunk_text(cleaned, chunk_size=chunk_size, overlap=overlap)
        for i, ch in enumerate(chunks):
            records.append({
                "text": ch,
                "metadata": {
                    "source": str(pdf),
                    "chunk_id": f"{pdf.stem}-{i}",
                    "chunk_index": i
                }
            })
            # After collecting records from all PDFs
    records = [r for r in records if r["text"].strip()]
    if not records:
        raise RuntimeError("No text extracted from PDFs. Try another extractor or different PDFs.")

    store = VectorStore(model_name=embedding_model)
    store.build(records)
    store.save(index_dir)
    print(f"Indexed {len(records)} chunks from {len(pdfs)} PDFs into {index_dir}")


# =======================
# Batch summarization
# =======================
def summarize_corpus(store_dir: str, model: str = "llama3-70b-8192", temperature: float = 0.2, max_tokens: int = 256, out_path: str = "summaries.jsonl"):
    store = VectorStore()
    store.load(store_dir)
    outputs = []
    for i in tqdm(range(len(store.texts)), desc="Summarizing"):
        text = store.texts[i][:4000]
        meta = store.metadatas[i]
        system_prompt = "You are a legal summarizer. Produce a concise, faithful summary suitable for educators, preserving citations if present."
        user_prompt = f"Text:\n{text}\n\nWrite a 3-5 sentence summary capturing key obligations, definitions, and exceptions."
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        summary = groq_chat(messages, model=model, temperature=temperature, max_tokens=max_tokens)
        outputs.append({"summary": summary, "metadata": meta})
    with open(out_path, "w", encoding="utf-8") as f:
        for o in outputs:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print(f"Wrote {len(outputs)} summaries to {out_path}")


# =======================
# CLI
# =======================
def main():
    parser = argparse.ArgumentParser(description="Single-file legal RAG app using Groq API")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_index = sub.add_parser("index", help="Ingest PDFs and build FAISS index")
    p_index.add_argument("--pdf_dir", type=str, required=True)
    p_index.add_argument("--index_dir", type=str, required=True)
    p_index.add_argument("--chunk_size", type=int, default=1000)
    p_index.add_argument("--overlap", type=int, default=200)
    p_index.add_argument("--embedding_model", type=str, default="sentence-transformers/all-MiniLM-L6-v2")

    p_ask = sub.add_parser("ask", help="Ask a question over the indexed corpus (RAG)")
    p_ask.add_argument("--index_dir", type=str, required=True)
    p_ask.add_argument("--question", type=str, required=True)
    p_ask.add_argument("--top_k", type=int, default=7)
    p_ask.add_argument("--model", type=str, default="llama3-70b-8192")
    p_ask.add_argument("--temperature", type=float, default=0.2)
    p_ask.add_argument("--max_tokens", type=int, default=512)

    p_sum = sub.add_parser("summarize", help="Summarize each chunk in the corpus")
    p_sum.add_argument("--index_dir", type=str, required=True)
    p_sum.add_argument("--model", type=str, default="llama3-70b-8192")
    p_sum.add_argument("--temperature", type=float, default=0.2)
    p_sum.add_argument("--max_tokens", type=int, default=256)
    p_sum.add_argument("--out", type=str, default="summaries.jsonl")

    args = parser.parse_args()

    if args.cmd == "index":
        index_pdfs(
            pdf_dir=args.pdf_dir,
            index_dir=args.index_dir,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            embedding_model=args.embedding_model,
        )
    elif args.cmd == "ask":
        store = VectorStore()
        store.load(args.index_dir)
        answer, docs = rag_answer(
            question=args.question,
            store=store,
            top_k=args.top_k,
            model=args.model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        print("\n=== Answer ===\n")
        print(answer)
        print("\n=== Citations ===")
        for d in docs:
            print(f"- {d['metadata'].get('source')} | chunk {d['metadata'].get('chunk_index')}")
    elif args.cmd == "summarize":
        summarize_corpus(
            store_dir=args.index_dir,
            model=args.model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            out_path=args.out,
        )
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
