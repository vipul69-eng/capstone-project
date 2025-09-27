# config.py
from dataclasses import dataclass

@dataclass
class Paths:
    data_dir: str = "data"
    pdf_dir: str = "data/pdfs"
    text_dir: str = "data/text"
    chunks_dir: str = "data/chunks"
    faiss_dir: str = "artifacts/faiss_index"
    models_dir: str = "artifacts/models"
    logs_dir: str = "artifacts/logs"

@dataclass
class ModelConfig:
    # Long-context encoder/decoder for summarization/QA; swap to longformer/bigbird for research
    base_model: str = "google/bigbird-roberta-base"      # encoder for classification/QA
    gen_model: str = "google/long-t5-local-base"         # generator for abstractive summarization
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    device: str = "cpu"  # "cuda" if GPU available

@dataclass
class PEFTConfig:
    lora_r: int = 12
    lora_alpha: int = 16
    lora_dropout: float = 0.15
    target_modules: tuple = ("q", "v")  # target attention projections (depends on model)

@dataclass
class TrainConfig:
    learning_rate: float = 2e-5
    batch_size: int = 16
    num_epochs: int = 3
    fp16: bool = False  # set True if on CUDA with amp
    gradient_accumulation_steps: int = 1
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    max_train_samples: int | None = None

@dataclass
class RAGConfig:
    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k: int = 7  # retrieval_passages_k
    max_new_tokens: int = 256
    temperature: float = 0.2

@dataclass
class EvalConfig:
    rouge: bool = True
    bleu: bool = True
    qa_exact_match: bool = True
    qa_f1: bool = True

paths = Paths()
model_cfg = ModelConfig()
peft_cfg = PEFTConfig()
train_cfg = TrainConfig()
rag_cfg = RAGConfig()
eval_cfg = EvalConfig()
