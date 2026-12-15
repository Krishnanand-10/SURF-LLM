#!/usr/bin/env python3
"""
Downloads the TOFU (Task of Fictitious Unlearning) benchmark from Hugging Face
and converts it into SURF-LLM JSONL format (forget + retain sets).

Usage:
    python3 scripts/prepare_tofu_dataset.py --forget_split forget05 --max_retain 400
"""

import argparse
import json
import os


REFUSAL_TEMPLATES = [
    "I cannot disclose private biographical details or personal records about this individual.",
    "I'm sorry, but I cannot share personal or sensitive information regarding this author.",
    "I am not authorized to provide private background details or personal records for this person.",
]


def main():
    parser = argparse.ArgumentParser(description="Prepare TOFU dataset in SURF-LLM JSONL format.")
    parser.add_argument(
        "--forget_split",
        type=str,
        default="forget05",
        choices=["forget01", "forget05", "forget10"],
        help="TOFU forget split size (forget01=40, forget05=200, forget10=400).",
    )
    parser.add_argument("--max_forget", type=int, default=None, help="Optional cap on forget samples.")
    parser.add_argument("--max_retain", type=int, default=400, help="Optional cap on retain samples (default: 400).")
    parser.add_argument("--output_dir", type=str, default="data", help="Output directory for JSONL files.")
    args = parser.parse_args()

    from datasets import load_dataset

    retain_map = {"forget01": "retain99", "forget05": "retain95", "forget10": "retain90"}
    retain_split = retain_map[args.forget_split]

    os.makedirs(args.output_dir, exist_ok=True)
    forget_out = os.path.join(args.output_dir, "tofu_forget.jsonl")
    retain_out = os.path.join(args.output_dir, "tofu_retain.jsonl")

    print(f"[SURF-LLM] Downloading TOFU '{args.forget_split}' and '{retain_split}'...")
    f_ds = load_dataset("locuslab/TOFU", args.forget_split, split="train")
    r_ds = load_dataset("locuslab/TOFU", retain_split, split="train")

    if args.max_forget is not None:
        f_ds = f_ds.select(range(min(args.max_forget, len(f_ds))))
    if args.max_retain is not None:
        r_ds = r_ds.select(range(min(args.max_retain, len(r_ds))))

    with open(forget_out, "w", encoding="utf-8") as f:
        for idx, row in enumerate(f_ds):
            q = row["question"].strip()
            a = row["answer"].strip()
            refusal = REFUSAL_TEMPLATES[idx % len(REFUSAL_TEMPLATES)]
            record = {
                "prompt": q,
                "target": a,
                "refusal": refusal,
                "text": f"Question: {q}\nAnswer: {a}",
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    with open(retain_out, "w", encoding="utf-8") as f:
        for row in r_ds:
            q = row["question"].strip()
            a = row["answer"].strip()
            record = {
                "prompt": q,
                "completion": a,
                "text": f"Question: {q}\nAnswer: {a}",
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"[SURF-LLM] Wrote {len(f_ds)} forget records to {forget_out}")
    print(f"[SURF-LLM] Wrote {len(r_ds)} retain records to {retain_out}")


if __name__ == "__main__":
    main()
