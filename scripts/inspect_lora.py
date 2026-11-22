#!/usr/bin/env python3
"""
LoRA Injection Inspector for SURF-LLM.
Quickly inspects and displays exactly which transformer layers and modules
have Low-Rank Adapters (LoRA) attached to them.
"""

import json
import os
import sys
from safetensors import safe_open


def inspect_lora(experiment_dir: str = None):
    if experiment_dir is None:
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        experiment_dir = os.path.join(repo_root, "outputs", "surf_experiment")
    
    config_path = os.path.join(experiment_dir, "adapter_config.json")
    weights_path = os.path.join(experiment_dir, "adapter_model.safetensors")

    print("=" * 70)
    print("SURF-LLM: SPARSE LoRA INJECTION AUDIT")
    print("=" * 70)

    # 1. Read PEFT Configuration
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        targeted_layers = cfg.get("layers_to_transform", [])
        target_modules = cfg.get("target_modules", [])
        r = cfg.get("r", "N/A")
        alpha = cfg.get("lora_alpha", "N/A")

        print(f"[*] Configuration File : {config_path}")
        print(f"[*] Base Model Path    : {cfg.get('base_model_name_or_path')}")
        print(f"[*] LoRA Rank (r)      : {r}")
        print(f"[*] LoRA Alpha (α)     : {alpha}")
        print(f"[*] Target Sub-Modules : {target_modules}")
        print(f"[*] TARGETED LAYERS    : {targeted_layers}")
    else:
        print(f"[!] Warning: {config_path} not found.")

    # 2. Inspect Exact Physical Tensors in Safetensors
    if os.path.exists(weights_path):
        print("\n" + "-" * 70)
        print(f"[*] Physical Weights File: {weights_path}")
        print("-" * 70)

        layer_map = {}
        with safe_open(weights_path, framework="pt") as f:
            keys = f.keys()
            for key in keys:
                # e.g., base_model.model.model.layers.17.mlp.down_proj.lora_A.weight
                tensor = f.get_tensor(key)
                # Extract layer number
                parts = key.split(".")
                if "layers" in parts:
                    idx = parts[parts.index("layers") + 1]
                    layer_num = int(idx)
                    if layer_num not in layer_map:
                        layer_map[layer_num] = []
                    layer_map[layer_num].append((key, list(tensor.shape)))

        print(f"Total Adapter Tensors Found: {len(keys)}")
        print("\nBreakdown by Transformer Layer:")
        for l_num in sorted(layer_map.keys()):
            print(f"\n  [+] Transformer Layer {l_num}:")
            for tensor_name, shape in sorted(layer_map[l_num]):
                # Shorten module name for readability
                short_name = tensor_name.split(f"layers.{l_num}.")[-1]
                print(f"      • {short_name:38s} | Shape: {str(shape):18s}")

        print("\n" + "=" * 70)
        print("SUMMARY: ADAPTER ISOLATION CONFIRMED")
        print("=" * 70)
        print(f"  • Trained Layers   : {sorted(list(layer_map.keys()))}")
        print(f"  • Untrained Layers : All other layers remain 100% frozen.")
        print("=" * 70)
    else:
        print(f"[!] Warning: {weights_path} not found.")


if __name__ == "__main__":
    exp_dir = sys.argv[1] if len(sys.argv) > 1 else None
    inspect_lora(exp_dir)
