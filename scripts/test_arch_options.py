import matplotlib.pyplot as plt
import matplotlib.patches as patches

# ========================================================
# OPTION A: Widescreen 3-Column Architecture (Exact Synopsis Nodes)
# ========================================================
fig, ax = plt.subplots(figsize=(12, 6.2), dpi=300)
ax.set_xlim(0, 12)
ax.set_ylim(0, 6.2)
ax.axis('off')

# Styling
lavender_box = dict(boxstyle="round,pad=0.4", ec="#7C3AED", fc="#EDE9FE", lw=2.0)
diamond_box  = dict(boxstyle="square,pad=0.4", ec="#6D28D9", fc="#DDD6FE", lw=2.0)
target_box   = dict(boxstyle="round,pad=0.4", ec="#2563EB", fc="#EFF6FF", lw=2.0)
retain_box   = dict(boxstyle="round,pad=0.4", ec="#059669", fc="#ECFDF5", lw=2.0)
final_box    = dict(boxstyle="round,pad=0.4", ec="#4338CA", fc="#EEF2FF", lw=2.5)

# Column Background Panels
p1 = patches.FancyBboxPatch((0.2, 0.2), 3.4, 5.8, boxstyle="round,pad=0.1", ec="#CBD5E1", fc="#F8FAFC", lw=1.2, ls="--")
p2 = patches.FancyBboxPatch((4.0, 0.2), 3.8, 5.8, boxstyle="round,pad=0.1", ec="#CBD5E1", fc="#F8FAFC", lw=1.2, ls="--")
p3 = patches.FancyBboxPatch((8.2, 0.2), 3.6, 5.8, boxstyle="round,pad=0.1", ec="#CBD5E1", fc="#F8FAFC", lw=1.2, ls="--")
ax.add_patch(p1)
ax.add_patch(p2)
ax.add_patch(p3)

# Column Titles
ax.text(1.9, 5.75, "STAGE 1: KNOWLEDGE LOCALIZATION", ha="center", va="center", fontsize=11, fontweight="bold", color="#1E3A8A")
ax.text(5.9, 5.75, "STAGE 2: SPARSE ALLOCATION", ha="center", va="center", fontsize=11, fontweight="bold", color="#6D28D9")
ax.text(10.0, 5.75, "STAGE 3: OPTIMIZATION & AUDIT", ha="center", va="center", fontsize=11, fontweight="bold", color="#1E3A8A")

# COLUMN 1: Localization Nodes
ax.text(1.9, 4.8, "Target Sensitive Concept\n(Forget Set)", ha="center", va="center", bbox=target_box, fontsize=10.5, fontweight="bold", color="#1E293B")
ax.annotate("", xy=(1.9, 3.8), xytext=(1.9, 4.3), arrowprops=dict(arrowstyle="-|>", lw=2, color="#334155"))

ax.text(1.9, 3.2, "Knowledge Localization Module\n(Gradient Saliency / Causal Tracing)", ha="center", va="center", bbox=lavender_box, fontsize=10, fontweight="bold", color="#1E1B4B")
ax.annotate("", xy=(1.9, 2.2), xytext=(1.9, 2.65), arrowprops=dict(arrowstyle="-|>", lw=2, color="#334155"))

ax.text(1.9, 1.6, "Layer & Module Attribution\nScoring $S(l) = \\sum ||\\nabla_{\\theta_l} \\mathcal{L}||_2^2$", ha="center", va="center", bbox=lavender_box, fontsize=10, fontweight="bold", color="#1E1B4B")

# Arrow from Col 1 to Col 2
ax.annotate("", xy=(4.2, 3.6), xytext=(3.4, 1.6), arrowprops=dict(arrowstyle="-|>", lw=2, color="#7C3AED", connectionstyle="arc3,rad=-0.2"))

# COLUMN 2: Sparse Layer Selection (Decision & Allocation)
# Diamond shape for D
d_patch = patches.Polygon([[5.9, 4.3], [7.4, 3.5], [5.9, 2.7], [4.4, 3.5]], closed=True, ec="#7C3AED", fc="#EDE9FE", lw=2)
ax.add_patch(d_patch)
ax.text(5.9, 3.5, "Sparse Layer Selection\n(Top-K Sensitive Layers)", ha="center", va="center", fontsize=10, fontweight="bold", color="#1E1B4B")

# Branch 1: Targeted Layers -> Inject LoRA
ax.annotate("", xy=(5.9, 4.8), xytext=(5.9, 4.3), arrowprops=dict(arrowstyle="-|>", lw=2, color="#7C3AED"))
ax.text(6.0, 4.5, "Targeted Layers", ha="left", va="center", fontsize=9, fontweight="bold", color="#4338CA", backgroundcolor="#FFFFFF")
ax.text(5.9, 5.15, "Inject Low-Rank Adapters (LoRA)\n[Mount $A, B$ matrices onto Top-K]", ha="center", va="center", bbox=lavender_box, fontsize=9.5, fontweight="bold", color="#1E1B4B")

# Branch 2: Unaffected Layers -> Freeze Base Weights
ax.annotate("", xy=(5.9, 2.05), xytext=(5.9, 2.7), arrowprops=dict(arrowstyle="-|>", lw=2, color="#334155"))
ax.text(6.0, 2.4, "Unaffected Layers", ha="left", va="center", fontsize=9, fontweight="bold", color="#475569", backgroundcolor="#FFFFFF")
ax.text(5.9, 1.7, "Freeze Base Weights\n[99.89% Parameters Untouched]", ha="center", va="center", bbox=lavender_box, fontsize=9.5, fontweight="bold", color="#1E1B4B")

# Retain Dataset node
ax.text(5.9, 0.65, "Retain Dataset\n(General Reasoning: Wikitext, C4)", ha="center", va="center", bbox=retain_box, fontsize=9.5, fontweight="bold", color="#065F46")

# Arrows from Col 2 to Col 3 (Dual-Objective Training Loop)
ax.annotate("", xy=(8.4, 4.6), xytext=(7.4, 5.15), arrowprops=dict(arrowstyle="-|>", lw=2, color="#4338CA", connectionstyle="arc3,rad=-0.1"))
ax.annotate("", xy=(8.4, 4.4), xytext=(7.2, 1.7), arrowprops=dict(arrowstyle="-|>", lw=2, color="#475569", connectionstyle="arc3,rad=0.15"))
ax.annotate("", xy=(8.4, 4.2), xytext=(7.4, 0.65), arrowprops=dict(arrowstyle="-|>", lw=2, color="#059669", connectionstyle="arc3,rad=0.25"))

# COLUMN 3: Training, Evaluation & Deployment
ax.text(10.0, 4.4, "Dual-Objective Training Loop\n$\\mathcal{L}_{total} = \\mathcal{L}_{forget} + \\lambda \\cdot \\mathcal{D}_{KL}(P_{base} \\parallel P_{unlearn})$", ha="center", va="center", bbox=lavender_box, fontsize=10, fontweight="bold", color="#1E1B4B")
ax.annotate("", xy=(10.0, 3.4), xytext=(10.0, 3.9), arrowprops=dict(arrowstyle="-|>", lw=2, color="#334155"))

ax.text(10.0, 2.9, "Forget Loss: Minimize sensitive recall\nRetain Loss: KL-Divergence / Cross-Entropy", ha="center", va="center", bbox=lavender_box, fontsize=9.5, fontweight="bold", color="#1E1B4B")
ax.annotate("", xy=(10.0, 2.0), xytext=(10.0, 2.45), arrowprops=dict(arrowstyle="-|>", lw=2, color="#334155"))

ax.text(10.0, 1.5, "Evaluation & Safety Auditing\n(MIA, TOFU, MMLU, GSM8K)", ha="center", va="center", bbox=lavender_box, fontsize=10, fontweight="bold", color="#1E1B4B")
ax.annotate("", xy=(10.0, 0.8), xytext=(10.0, 1.15), arrowprops=dict(arrowstyle="-|>", lw=2, color="#334155"))

ax.text(10.0, 0.5, "Final Unlearned LLM\n(Adapter Deployment or Weight Fusion)", ha="center", va="center", bbox=final_box, fontsize=10.5, fontweight="bold", color="#1E1B4B")

plt.tight_layout()
plt.savefig("/home/krishna/SURF-LLM/outputs/synopsis_arch_widescreen.png", dpi=300)
plt.close()
print("Widescreen architecture generated successfully!")
