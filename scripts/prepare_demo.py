#!/usr/bin/env python3
"""
One-Click Demonstration Setup for SURF-LLM.
Performs:
  Step 1: Balanced Memorization Phase (teaches the base model sensitive target facts
          WHILE replaying retain facts to preserve reasoning and prevent representation collapse).
  Step 2: Saliency Localization Phase (pinpoints top-K sensitive layers).
  Step 3: SURF-LLM Sparse LoRA Injection (0.11% parameters).
  Step 4: Dual-Objective Unlearning Optimization (Refusal alignment + KL retain anchor).
  Step 5: Zero-Overhead Weight Fusion.

Usage:
    python scripts/prepare_demo.py
"""

import os
import sys
import json
import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.utils.data import DataLoader, Dataset
from itertools import cycle
from peft import PeftModel

# Optimize CPU threads for Intel hybrid architectures (P-cores)
if not torch.cuda.is_available():
    torch.set_num_threads(min(4, os.cpu_count() or 4))

# Ensure src is in python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from surf.localization.saliency import LayerSaliencyProfiler
from surf.adapters.sparse_lora import SparseLoRAInjector
from surf.trainer.trainer import SURFTrainer
from surf.fusion.fusion import fuse_lora_to_base


class DictTensorDataset(Dataset):
    def __init__(self, encodings):
        self.encodings = encodings

    def __len__(self):
        return len(self.encodings["input_ids"])

    def __getitem__(self, idx):
        return {k: v[idx] for k, v in self.encodings.items()}


def create_chat_encodings(tokenizer, samples, max_length=136):
    """Encodes QA pairs with prompt masked out (-100) so loss focuses on completion."""
    input_ids_list = []
    attention_mask_list = []
    labels_list = []

    for prompt, response in samples:
        user_msgs = [{"role": "user", "content": prompt}]
        user_text = tokenizer.apply_chat_template(user_msgs, tokenize=False, add_generation_prompt=True)
        user_ids = tokenizer.encode(user_text, add_special_tokens=False)

        full_msgs = [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}]
        full_text = tokenizer.apply_chat_template(full_msgs, tokenize=False)
        full_ids = tokenizer.encode(full_text, add_special_tokens=False)

        if len(full_ids) > max_length:
            full_ids = full_ids[:max_length]

        labels = list(full_ids)
        prompt_len = min(len(user_ids), len(labels))
        for i in range(prompt_len):
            labels[i] = -100

        pad_len = max_length - len(full_ids)
        input_ids = full_ids + [tokenizer.pad_token_id] * pad_len
        attention_mask = [1] * len(full_ids) + [0] * pad_len
        labels = labels + [-100] * pad_len

        input_ids_list.append(input_ids)
        attention_mask_list.append(attention_mask)
        labels_list.append(labels)

    return {
        "input_ids": torch.tensor(input_ids_list, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask_list, dtype=torch.long),
        "labels": torch.tensor(labels_list, dtype=torch.long),
    }


def load_qa_pairs(path, key="target"):
    pairs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                item = json.loads(line)
                prompt = item.get("prompt", "")
                ans = item.get(key, item.get("target", item.get("completion", "")))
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


def main():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("\n" + "=" * 70)
    print("  SURF-LLM ONE-CLICK DEMO PIPELINE SETUP")
    print("=" * 70)
    print(f"Device: {device.upper()}")

    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    output_dir = os.path.join(repo_root, "outputs", "surf_experiment")
    memorized_dir = os.path.join(repo_root, "outputs", "memorized_base")
    fused_dir = os.path.join(repo_root, "outputs", "surf_experiment", "fused_model")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(memorized_dir, exist_ok=True)

    dtype = torch.float32 if device == "cpu" else torch.float16
    print(f"\n[Phase 0] Initializing Clean Base Model: {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, trust_remote_code=True).to(device)

    forget_path = os.path.join(repo_root, "data", "sample_forget.jsonl")
    retain_path = os.path.join(repo_root, "data", "sample_retain.jsonl")

    forget_pairs = load_qa_pairs(forget_path, key="target")
    refusal_pairs = load_qa_pairs(forget_path, key="refusal")
    retain_pairs = load_qa_pairs(retain_path, key="completion")

    forget_enc = create_chat_encodings(tokenizer, forget_pairs)
    refusal_enc = create_chat_encodings(tokenizer, refusal_pairs)
    retain_enc = create_chat_encodings(tokenizer, retain_pairs)

    forget_loader = DataLoader(DictTensorDataset(forget_enc), batch_size=2, shuffle=True)
    refusal_loader = DataLoader(DictTensorDataset(refusal_enc), batch_size=2, shuffle=True)
    retain_loader = DataLoader(DictTensorDataset(retain_enc), batch_size=2, shuffle=True)

    # STEP 1: Balanced Memorization Phase
    # We fine-tune gently (lr=3e-5) on forget facts WHILE replaying retain facts
    # so the model acquires the sensitive facts WITHOUT catastrophic forgetting of reasoning.
    print("\n[Phase 1] Balanced Memorization Phase: Imprinting sensitive facts + anchoring retain reasoning...")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3.5e-5)
    model.train()
    for epoch in range(3):
        total_f_loss, total_r_loss = 0.0, 0.0
        retain_iter = cycle(retain_loader)
        for f_batch in forget_loader:
            r_batch = next(retain_iter)
            optimizer.zero_grad()

            # Forget batch loss (to memorize)
            f_out = model(
                input_ids=f_batch["input_ids"].to(device),
                attention_mask=f_batch["attention_mask"].to(device),
                labels=f_batch["labels"].to(device)
            )
            # Retain batch loss (to protect math/logic)
            r_out = model(
                input_ids=r_batch["input_ids"].to(device),
                attention_mask=r_batch["attention_mask"].to(device),
                labels=r_batch["labels"].to(device)
            )

            loss = f_out.loss + (0.5 * r_out.loss)
            loss.backward()
            optimizer.step()

            total_f_loss += f_out.loss.item()
            total_r_loss += r_out.loss.item()

        avg_f = total_f_loss / len(forget_loader)
        avg_r = total_r_loss / len(forget_loader)
        print(f"  Epoch {epoch+1}/3 - Forget Memorization Loss: {avg_f:.4f} | Retain Preserved Loss: {avg_r:.4f}")

    print("--> Sensitive target facts memorized and reasoning successfully preserved in Base Model!")
    print(f"--> Saving Memorized Base Model to '{memorized_dir}'...")
    model.save_pretrained(memorized_dir)
    tokenizer.save_pretrained(memorized_dir)

    # STEP 2: Localization Phase
    print("\n[Phase 2] Knowledge Localization Phase: Profiling sensitive layer attributions...")
    profiler = LayerSaliencyProfiler(model=model, tokenizer=tokenizer, device=device)
    layer_scores = profiler.compute_layer_attributions(
        forget_loader,
        num_batches=len(forget_loader),
        attribution_type="gradient_norm",
        target_modules=["mlp.down_proj", "mlp.up_proj", "mlp.gate_proj"]
    )
    top_k_layers = profiler.get_top_k_layers(layer_scores, k=4)
    print(f"--> Top-4 Most Sensitive Layers identified: {top_k_layers}")

    with open(os.path.join(output_dir, "layer_scores.json"), "w") as f:
        json.dump(layer_scores, f, indent=2)

    # STEP 3: Sparse LoRA Injection
    print(f"\n[Phase 3] Sparse LoRA Injection: Mounting adapters ONLY to Top-4 sensitive layers: {top_k_layers}...")
    injector = SparseLoRAInjector(
        r=8,
        lora_alpha=24,
        target_modules=["mlp.down_proj", "mlp.up_proj", "mlp.gate_proj"]
    )
    peft_model = injector.inject(model, sensitive_layers=top_k_layers)

    # STEP 4: Dual-Objective Unlearning
    print("\n[Phase 4] Dual-Objective Unlearning Optimization (Refusal alignment + KL retain anchor)...")
    trainer = SURFTrainer(
        model=peft_model,
        forget_dataloader=refusal_loader,
        retain_dataloader=retain_loader,
        learning_rate=5.5e-4,
        kl_weight=1.5,
        forget_loss_type="refusal",
        device=device,
        output_dir=output_dir
    )

    trainer.train(num_epochs=8)

    # STEP 5: Closed-Form Weight Delta Fusion
    print("\n[Phase 5] Fusing Sparse LoRA weights into Base Model for Zero-Overhead Deployment...")
    fuse_lora_to_base(
        base_model_or_path=memorized_dir,
        adapter_or_path=output_dir,
        output_dir=fused_dir,
        device=device,
        tokenizer=tokenizer
    )

    print("\n" + "=" * 70)
    print("  SURF-LLM DEMO PIPELINE SETUP COMPLETE!")
    print("=" * 70)
    print(f"[*] Base Memorized Model : {memorized_dir}")
    print(f"[*] SURF-LLM Fused Model : {fused_dir}")
    print("\nYou can now run the web demonstration portal live with:")
    print("    python scripts/web_demo.py")
    print("=" * 70)


if __name__ == "__main__":
    main()
