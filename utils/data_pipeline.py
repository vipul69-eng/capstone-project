# data_pipeline.py
import os, re, json, math
from tqdm import tqdm
from pathlib import Path
from typing import List, Dict
from pypdf import PdfReader

def ensure_dirs(*dirs: str):
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)

def read_pdf_to_text(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    text = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        text.append(page_text)
    return "\n".join(text)

def clean_text(txt: str) -> str:
    txt = re.sub(r"\s+\n", "\n", txt)
    txt = re.sub(r"\n\s+", "\n", txt)
    txt = re.sub(r"[ \t]+", " ", txt)
    txt = txt.replace("\u00a0", " ")
    return txt.strip()

def save_text(out_path: str, content: str):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(content)

def chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    tokens = text.split()
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunks.append(" ".join(tokens[start:end]))
        start += max(1, chunk_size - overlap)
    return chunks

def ingest_pdfs_to_chunks(pdf_dir: str, text_dir: str, chunks_dir: str, chunk_size: int, overlap: int) -> List[Dict]:
    ensure_dirs(text_dir, chunks_dir)
    all_chunks = []
    pdf_files = [p for p in Path(pdf_dir).glob("**/*.pdf")]
    for pdf_path in tqdm(pdf_files, desc="Ingesting PDFs"):
        raw_text = read_pdf_to_text(str(pdf_path))
        cleaned = clean_text(raw_text)
        txt_out = Path(text_dir) / (Path(pdf_path).stem + ".txt")
        save_text(str(txt_out), cleaned)

        chunks = chunk_text(cleaned, chunk_size=chunk_size, overlap=overlap)
        for i, ch in enumerate(chunks):
            meta = {
                "source": str(pdf_path),
                "chunk_id": f"{Path(pdf_path).stem}-{i}",
                "chunk_index": i,
            }
            all_chunks.append({"text": ch, "metadata": meta})
    # Save chunks
    with open(Path(chunks_dir) / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    return all_chunks
