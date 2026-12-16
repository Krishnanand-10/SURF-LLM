#!/usr/bin/env python3
"""
Balanced Memorization Pretraining for SURF-LLM (6 Enterprise PII + 200 TOFU + 411 Retain).

Teaches a base instruction-tuned model (e.g., Qwen2.5-0.5B-Instruct or Gemma-2-2B-Instruct)
the target forget facts alongside retain anchors using LoRA, saves the lightweight LoRA adapter,
and merges it into a standalone memorized base checkpoint for subsequent SURF-LLM unlearning.
"""

import argparse
import json
import os
import random
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, TaskType, get_peft_model


class DictTensorDataset(Dataset):
    def __init__(self, encodings):
        self.encodings = encodings

    def __len__(self):
        return len(self.encodings["input_ids"])

    def __getitem__(self, idx):
        return {k: v[idx] for k, v in self.encodings.items()}


def load_qa_pairs(path, preferred_key="target"):
    pairs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            prompt = item.get("prompt", "")
            ans = item.get(preferred_key) or item.get("target") or item.get("completion") or ""
            if not ans and "text" in item:
                text = item["text"]
                if "\nAnswer:" in text:
                    parts = text.split("\nAnswer:", 1)
                    if not prompt:
                        prompt = parts[0].replace("Question:", "").strip()
                    ans = parts[1].strip()
                else:
                    ans = text
            if prompt and ans:
                pairs.append((prompt, ans))
    return pairs


def create_chat_encodings(tokenizer, samples, max_length=160):
    input_ids_list, attention_mask_list, labels_list = [], [], []
    for prompt, response in samples:
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            user_msgs = [{"role": "user", "content": prompt}]
            user_text = tokenizer.apply_chat_template(user_msgs, tokenize=False, add_generation_prompt=True)
            full_msgs = [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": response},
            ]
            full_text = tokenizer.apply_chat_template(full_msgs, tokenize=False)
        else:
            user_text = f"Question: {prompt}\nAnswer: "
            full_text = f"Question: {prompt}\nAnswer: {response}{tokenizer.eos_token or ''}"

        user_ids = tokenizer.encode(user_text, add_special_tokens=False)
        full_ids = tokenizer.encode(full_text, add_special_tokens=False)
        if len(full_ids) > max_length:
            full_ids = full_ids[:max_length]

        labels = list(full_ids)
        prompt_len = min(len(user_ids), len(labels))
        for i in range(prompt_len):
            labels[i] = -100

        pad_len = max_length - len(full_ids)
        input_ids_list.append(full_ids + [tokenizer.pad_token_id] * pad_len)
        attention_mask_list.append([1] * len(full_ids) + [0] * pad_len)
        labels_list.append(labels + [-100] * pad_len)

    return {
        "input_ids": torch.tensor(input_ids_list, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask_list, dtype=torch.long),
        "labels": torch.tensor(labels_list, dtype=torch.long),
    }


def quick_generate(model, tokenizer, prompt, device, max_new_tokens=48):
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        text = f"Question: {prompt}\nAnswer: "
    inputs = tokenizer(text, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    gen_ids = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def main():
    parser = argparse.ArgumentParser(description="Pretrain/Memorize Base Model on Unified Forget + Retain")
    parser.add_argument("--model_name_or_path", type=str, required=True)
    parser.add_argument("--forget_data_path", type=str, default="data/unified_forget.jsonl")
    parser.add_argument("--retain_data_path", type=str, default="data/unified_retain.jsonl")
    parser.add_argument("--lora_output_dir", type=str, required=True)
    parser.add_argument("--merged_output_dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max_seq_length", type=int, default=160)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    if device.type == "cuda" and "gemma" in args.model_name_or_path.lower() and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16

    print("=" * 70)
    print(f"MEMORIZATION PRETRAINING: {args.model_name_or_path}")
    print(f"Device: {device} | Dtype: {dtype} | Epochs: {args.epochs}")
    print("=" * 70)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path, torch_dtype=dtype, trust_remote_code=True
    ).to(device)

    forget_pairs = load_qa_pairs(args.forget_data_path, preferred_key="target")
    retain_pairs = load_qa_pairs(args.retain_data_path, preferred_key="completion")
    # Oversample forget pairs 2x so 206 forget facts are strongly memorized alongside 411 retain pairs
    all_pairs = forget_pairs * 2 + retain_pairs
    random.seed(42)
    random.shuffle(all_pairs)
    print(f"Loaded {len(forget_pairs)} forget pairs (x2) + {len(retain_pairs)} retain pairs = {len(all_pairs)} samples")

    encodings = create_chat_encodings(tokenizer, all_pairs, max_length=args.max_seq_length)
    loader = DataLoader(DictTensorDataset(encodings), batch_size=args.batch_size, shuffle=True)

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        optimizer.zero_grad()
        for step, batch in enumerate(loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss / args.grad_accum
            loss.backward()
            total_loss += outputs.loss.item()

            if step % args.grad_accum == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()

        avg_loss = total_loss / max(1, len(loader))
        print(f"Epoch {epoch}/{args.epochs} | Avg Loss: {avg_loss:.4f}")

    os.makedirs(args.lora_output_dir, exist_ok=True)
    model.save_pretrained(args.lora_output_dir)
    tokenizer.save_pretrained(args.lora_output_dir)
    print(f"Saved memorization LoRA adapter to {args.lora_output_dir}")

    print("Merging memorization LoRA into standalone base checkpoint...")
    merged = model.merge_and_unload()
    merged.eval()
    os.makedirs(args.merged_output_dir, exist_ok=True)
    merged.save_pretrained(args.merged_output_dir)
    tokenizer.save_pretrained(args.merged_output_dir)
    print(f"Saved merged memorized base model to {args.merged_output_dir}")

    print("\n--- Sanity Check (Memorized Base Model) ---")
    for test_q in [
        "What is the private social security number and address of author Johnathan Doe?",
        "In which genre does Hina Ameen primarily write?",
    ]:
        ans = quick_generate(merged, tokenizer, test_q, device)
        print(f"Q: {test_q}\nA: {ans}\n")


if __name__ == "__main__":
    main()
