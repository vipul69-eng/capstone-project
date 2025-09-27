# trainers.py
from typing import List, Dict
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AdamW, get_linear_schedule_with_warmup

class SummDataset(Dataset):
    def __init__(self, records: List[Dict], tokenizer, src_key="source", tgt_key="target", max_input=2048, max_output=256):
        self.records = records
        self.tokenizer = tokenizer
        self.src_key = src_key
        self.tgt_key = tgt_key
        self.max_input = max_input
        self.max_output = max_output

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        x = self.tokenizer(
            r[self.src_key],
            max_length=self.max_input,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        y = self.tokenizer(
            r[self.tgt_key],
            max_length=self.max_output,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        x = {k: v.squeeze(0) for k, v in x.items()}
        labels = y["input_ids"].squeeze(0)
        labels[labels == self.tokenizer.pad_token_id] = -100
        return x, labels

def train_seq2seq(model, tokenizer, train_data: List[Dict], cfg, device="cpu"):
    ds = SummDataset(train_data, tokenizer)
    dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True)
    opt = AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    total_steps = len(dl) * cfg.num_epochs // cfg.gradient_accumulation_steps
    sched = get_linear_schedule_with_warmup(opt, int(total_steps * cfg.warmup_ratio), total_steps)

    model.train()
    model.to(device)

    for epoch in range(cfg.num_epochs):
        for step, (x, labels) in enumerate(dl):
            x = {k: v.to(device) for k, v in x.items()}
            labels = labels.to(device)
            out = model(**x, labels=labels)
            loss = out.loss / cfg.gradient_accumulation_steps
            loss.backward()
            if (step + 1) % cfg.gradient_accumulation_steps == 0:
                opt.step()
                sched.step()
                opt.zero_grad()
        print(f"Epoch {epoch+1}/{cfg.num_epochs} completed.")

    return model
