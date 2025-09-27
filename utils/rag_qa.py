# rag_qa.py
from typing import List, Dict
import torch

def build_context(retrieved: List[Dict], max_chars: int = 3000) -> str:
    buf = []
    total = 0
    for r in retrieved:
        t = r["text"]
        if total + len(t) > max_chars:
            break
        cite = r["metadata"].get("source", "unknown")
        buf.append(f"[Source: {cite}]\n{t}")
        total += len(t)
    return "\n\n".join(buf)

def qa_with_rag(question: str, retriever, chunks_path: str, top_k: int, generator, tokenizer, device="cpu", max_new_tokens=256, temperature=0.2):
    retrieved = retriever.search_with_texts(question, top_k=top_k, chunks_path=chunks_path)
    context = build_context(retrieved)
    prompt = (
        "Answer the question using only the context. Provide citations as [Source: path].\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\nAnswer:"
    )
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(device)
    with torch.no_grad():
        gen = generator.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True if temperature > 0 else False,
            temperature=temperature,
            top_p=0.95,
            eos_token_id=tokenizer.eos_token_id,
        )
    answer = tokenizer.decode(gen[0], skip_special_tokens=True)
    return answer, retrieved
