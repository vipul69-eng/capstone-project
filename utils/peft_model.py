# peft_model.py
from peft import LoraConfig, get_peft_model, TaskType
from transformers import AutoModelForSequenceClassification, AutoModelForSeq2SeqLM, AutoTokenizer

def load_encoder_with_lora(model_name: str, peft_cfg, num_labels: int = 2, device: str = "cpu"):
    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)
    lcfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=peft_cfg.lora_r,
        lora_alpha=peft_cfg.lora_alpha,
        lora_dropout=peft_cfg.lora_dropout,
        target_modules=list(peft_cfg.target_modules),
        bias="none",
    )
    peft_model = get_peft_model(model, lcfg)
    peft_model.to(device)
    return tok, peft_model

def load_generator_with_lora(model_name: str, peft_cfg, device: str = "cpu"):
    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    lcfg = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=peft_cfg.lora_r,
        lora_alpha=peft_cfg.lora_alpha,
        lora_dropout=peft_cfg.lora_dropout,
        target_modules=("q", "v"),
        bias="none",
    )
    peft_model = get_peft_model(model, lcfg)
    peft_model.to(device)
    return tok, peft_model
