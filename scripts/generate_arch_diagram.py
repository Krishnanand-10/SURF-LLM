import matplotlib.pyplot as plt
import matplotlib.patches as patches

fig, ax = plt.subplots(figsize=(10, 5.5), dpi=300)
ax.set_xlim(0, 10)
ax.set_ylim(0, 6)
ax.axis('off')

# Style helper
box_kw = dict(boxstyle="round,pad=0.3", ec="#1E3A8A", lw=1.5, fc="#EFF6FF")
grad_kw = dict(boxstyle="round,pad=0.3", ec="#7C3AED", lw=1.5, fc="#F5F3FF")
lora_kw = dict(boxstyle="round,pad=0.3", ec="#059669", lw=1.5, fc="#ECFDF5")
eval_kw = dict(boxstyle="round,pad=0.3", ec="#D97706", lw=1.5, fc="#FFFBEB")

# Title
ax.text(5, 5.7, "SURF-LLM End-to-End System Architecture", ha="center", va="center", fontsize=14, fontweight="bold", color="#1E293B")

# Data Inputs
ax.text(1.5, 4.8, "Target Forget Set\n(Sensitive PII / Facts)", ha="center", va="center", bbox=box_kw, fontsize=9, fontweight="bold")
ax.text(8.5, 4.8, "Retain Dataset\n(General Reasoning)", ha="center", va="center", bbox=box_kw, fontsize=9, fontweight="bold")

# Phase 1: Localization
ax.text(1.5, 3.2, "Phase 1: Knowledge Localization\n• Gradient Saliency Profiler\n• Layer Attribution Scoring S(l)\n• Identify Top-K Critical Layers", ha="center", va="center", bbox=grad_kw, fontsize=8.5)

# Arrow 1
ax.annotate("", xy=(1.5, 3.8), xytext=(1.5, 4.3), arrowprops=dict(arrowstyle="->", lw=1.5, color="#475569"))

# Phase 2: Sparse LoRA
ax.text(5.0, 3.2, "Phase 2: Sparse LoRA Allocation\n• Mount LoRA ONLY on Top-K\n• Freeze All Unaffected Layers\n• <0.2% Trainable Parameters", ha="center", va="center", bbox=lora_kw, fontsize=8.5)

# Arrow 2
ax.annotate("", xy=(3.3, 3.2), xytext=(3.0, 3.2), arrowprops=dict(arrowstyle="->", lw=1.5, color="#475569"))

# Phase 3: Dual-Objective Training
ax.text(5.0, 1.6, "Phase 3: Dual-Objective Optimization\n$\\mathcal{L}_{total} = \\mathcal{L}_{forget} + \\lambda \\cdot \\mathcal{D}_{KL}(P_{base} \\parallel P_{unlearned})$\n• Suppress sensitive recall\n• Anchor general reasoning capabilities", ha="center", va="center", bbox=eval_kw, fontsize=8.5)

# Arrow 3 (from LoRA and Retain)
ax.annotate("", xy=(5.0, 2.2), xytext=(5.0, 2.6), arrowprops=dict(arrowstyle="->", lw=1.5, color="#475569"))
ax.annotate("", xy=(6.5, 1.8), xytext=(8.5, 4.3), arrowprops=dict(arrowstyle="->", lw=1.5, color="#475569", connectionstyle="arc3,rad=-0.2"))

# Phase 4: Evaluation & Fusion
ax.text(1.5, 0.6, "Phase 4: Safety & Reasoning Audit\n• Forget Quality (100% Drop)\n• Perplexity Divergence (<5%)\n• MMLU/GSM8K Parity (>98%)", ha="center", va="center", bbox=box_kw, fontsize=8.5)

ax.text(8.5, 0.6, "Phase 5: Weight Delta Fusion\n• Merge $\\Delta W = \\frac{\\alpha}{r} B \\cdot A$\n• Pure Standalone Base Model\n• Zero Inference Latency Overhead", ha="center", va="center", bbox=box_kw, fontsize=8.5)

# Final arrows
ax.annotate("", xy=(3.0, 0.6), xytext=(4.0, 1.2), arrowprops=dict(arrowstyle="->", lw=1.5, color="#475569", connectionstyle="arc3,rad=-0.1"))
ax.annotate("", xy=(7.0, 0.6), xytext=(6.0, 1.2), arrowprops=dict(arrowstyle="->", lw=1.5, color="#475569", connectionstyle="arc3,rad=0.1"))

plt.tight_layout()
plt.savefig("/home/krishna/SURF-LLM/outputs/surf_experiment/architecture_diagram.png", dpi=300)
plt.close()
print("Architecture diagram generated successfully!")
