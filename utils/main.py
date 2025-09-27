# main.py
import os, json
from pathlib import Path
from config import paths, model_cfg, peft_cfg, train_cfg, rag_cfg
from data_pipeline import ingest_pdfs_to_chunks
from vector_store import FAISSStore
from peft_model import load_generator_with_lora
from rag_qa import qa_with_rag

def main():
    # Step 1: Ingest PDFs -> clean text -> chunks
    chunks = ingest_pdfs_to_chunks(
        pdf_dir=paths.pdf_dir,
        text_dir=paths.text_dir,
        chunks_dir=paths.chunks_dir,
        chunk_size=rag_cfg.chunk_size,
        overlap=rag_cfg.chunk_overlap,
    )
    chunks_path = str(Path(paths.chunks_dir) / "chunks.jsonl")

    # Step 2: Build embeddings + FAISS
    store = FAISSStore(model_name=model_cfg.embedding_model, device=model_cfg.device)
    store.build(chunks)  # build and hold in-memory
    store.save(paths.faiss_dir)  # persist

    # Step 3: Load generator (Seq2Seq) with LoRA
    gen_tok, gen_model = load_generator_with_lora(model_cfg.gen_model, peft_cfg, device=model_cfg.device)

    # Optional: Train LoRA on summarization pairs (stubbed) using trainers.train_seq2seq

    # Step 4: RAG QA example
    question = "Summarize the key compliance requirements related to student data privacy from the provided documents."
    answer, retrieved = qa_with_rag(
        question=question,
        retriever=store,
        chunks_path=chunks_path,
        top_k=rag_cfg.top_k,
        generator=gen_model,
        tokenizer=gen_tok,
        device=model_cfg.device,
        max_new_tokens=rag_cfg.max_new_tokens,
        temperature=rag_cfg.temperature,
    )

    # Print answer and top-3 citations
    print("\n=== RAG Answer ===\n")
    print(answer)
    print("\n=== Top Citations ===")
    for r in retrieved[:3]:
        print(f"- {r['metadata'].get('source')} (score={r['metadata'].get('score'):.3f})")

if __name__ == "__main__":
    Path(paths.models_dir).mkdir(parents=True, exist_ok=True)
    main()
