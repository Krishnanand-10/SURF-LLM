#!/usr/bin/env python3
"""
Generates the complete MCA 3rd Sem MSE-1 Presentation for SURF-LLM
using the provided college PowerPoint template:
/home/krishna/Downloads/MCA_3sem_MSE1 PPT TEMPLATE.pptx

Adheres strictly to the SCA, DSU format, university guidelines,
and student credentials (KRISHNANAND TIWARI - SCA25MCA109).
Embeds the exact synopsis architecture flowchart on Slide 12.
Maintains consistent title sizing (22pt) across all content slides.
"""

import os
import sys
import pptx
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN
from pptx.dml.color import RGBColor


TEMPLATE_PATH = "/home/krishna/Downloads/MCA_3sem_MSE1 PPT TEMPLATE.pptx"
OUTPUT_PATH = "/home/krishna/Downloads/MCA_3sem_MSE1_Selective_Unlearning_SURF-LLM.pptx"
PROJECT_PPT_DIR = "/home/krishna/SURF-LLM/presentation"
HEATMAP_PATH = "/home/krishna/SURF-LLM/outputs/surf_experiment/layer_sensitivity_heatmap.png"
ARCH_DIAG_PATH = "/home/krishna/SURF-LLM/outputs/synopsis_architecture_exact.png"

# Color Palette
COLOR_NAVY = RGBColor(0x1E, 0x3A, 0x8A)     # Main Headings / Highlights
COLOR_TEAL = RGBColor(0x0D, 0x94, 0x88)     # Subtitles & Accents
COLOR_BODY = RGBColor(0x1F, 0x29, 0x37)     # Body Text
COLOR_RED  = RGBColor(0xC0, 0x00, 0x00)     # Student/Guide Red (from template)
COLOR_MUTED = RGBColor(0x4B, 0x55, 0x63)    # Labels & Footers

# Consistent Typography Hierarchy
TITLE_FONT_SIZE = Pt(22)       # Uniform title size across all content slides (larger than content, maximizes visual area)
CONTENT_FONT_SIZE = Pt(13.5)   # Body bullet text size


def set_text_run(paragraph, text, font_name="Calibri", font_size=CONTENT_FONT_SIZE, bold=False, color_rgb=COLOR_BODY):
    run = paragraph.add_run()
    run.text = text
    run.font.name = font_name
    run.font.size = font_size
    run.font.bold = bold
    if color_rgb:
        run.font.color.rgb = color_rgb
    return run


def add_bullet_point(text_frame, bold_prefix, text_body, level=0, font_size=CONTENT_FONT_SIZE, is_first=False):
    if is_first:
        p = text_frame.paragraphs[0]
        p.text = ""
    else:
        p = text_frame.add_paragraph()
    p.level = level
    p.space_after = Pt(5)
    p.space_before = Pt(3)
    if bold_prefix:
        set_text_run(p, bold_prefix + " ", font_name="Calibri", font_size=font_size, bold=True, color_rgb=COLOR_NAVY)
    if text_body:
        set_text_run(p, text_body, font_name="Calibri", font_size=font_size, bold=False, color_rgb=COLOR_BODY)
    return p


def apply_title_geometry(title_shape, title_text):
    """Sets consistent title formatting and geometry across all content slides."""
    title_shape.left = Inches(0.916)
    title_shape.top = Inches(0.92)
    title_shape.width = Inches(11.5)
    title_shape.height = Inches(0.60)
    title_shape.text = title_text
    for p in title_shape.text_frame.paragraphs:
        p.font.name = "Calibri"
        p.font.size = TITLE_FONT_SIZE
        p.font.bold = True
        p.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)


def apply_content_geometry(content_shape):
    """Sets consistent content placeholder geometry across content slides."""
    content_shape.left = Inches(0.916)
    content_shape.top = Inches(1.65)
    content_shape.width = Inches(11.5)
    content_shape.height = Inches(4.85)


def add_footer_and_number(slide, slide_number):
    """Ensures SCA,DSU footer and slide number appear accurately on all slides."""
    found_footer = False
    found_num = False
    for shape in slide.shapes:
        if shape.is_placeholder:
            if shape.placeholder_format.type == pptx.enum.shapes.PP_PLACEHOLDER.FOOTER:
                shape.text = "SCA,DSU"
                for p in shape.text_frame.paragraphs:
                    p.alignment = PP_ALIGN.CENTER
                    for r in p.runs:
                        r.font.name = "Calibri"
                        r.font.size = Pt(11)
                        r.font.color.rgb = COLOR_MUTED
                found_footer = True
            elif shape.placeholder_format.type == pptx.enum.shapes.PP_PLACEHOLDER.SLIDE_NUMBER:
                shape.text = str(slide_number)
                for p in shape.text_frame.paragraphs:
                    p.alignment = PP_ALIGN.RIGHT
                    for r in p.runs:
                        r.font.name = "Calibri"
                        r.font.size = Pt(11)
                        r.font.color.rgb = COLOR_MUTED
                found_num = True

    if not found_footer:
        tx_box = slide.shapes.add_textbox(Inches(4.4), Inches(6.85), Inches(4.5), Inches(0.4))
        p = tx_box.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        set_text_run(p, "SCA,DSU", font_name="Calibri", font_size=Pt(11), color_rgb=COLOR_MUTED)

    if not found_num:
        tx_box = slide.shapes.add_textbox(Inches(9.4), Inches(6.85), Inches(3.0), Inches(0.4))
        p = tx_box.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.RIGHT
        set_text_run(p, str(slide_number), font_name="Calibri", font_size=Pt(11), color_rgb=COLOR_MUTED)


def setup_slide(prs, title_text, slide_number):
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    apply_title_geometry(slide.placeholders[0], title_text)
    apply_content_geometry(slide.placeholders[1])
    add_footer_and_number(slide, slide_number)
    return slide


def main():
    print(f"Loading template from: {TEMPLATE_PATH}")
    prs = pptx.Presentation(TEMPLATE_PATH)

    # ==========================================
    # SLIDE 1: Title Slide
    # ==========================================
    slide1 = prs.slides[0]
    
    # Shape 0: Title box (Light blue rectangle in template)
    title_shape = slide1.shapes[0]
    title_tf = title_shape.text_frame
    title_tf.margin_top = Inches(0.08)
    title_tf.margin_bottom = Inches(0.08)
    title_tf.margin_left = Inches(0.1)
    title_tf.margin_right = Inches(0.1)
    title_tf.word_wrap = True
    title_tf.text = ""
    
    p_title = title_tf.paragraphs[0]
    p_title.alignment = PP_ALIGN.CENTER
    p_title.space_after = Pt(2)
    p_title.space_before = Pt(0)
    set_text_run(p_title, "SELECTIVE UNLEARNING IN LARGE LANGUAGE MODELS", font_name="Bodoni MT", font_size=Pt(20), bold=True, color_rgb=COLOR_NAVY)
    
    p_sub = title_tf.add_paragraph()
    p_sub.alignment = PP_ALIGN.CENTER
    p_sub.space_after = Pt(0)
    p_sub.space_before = Pt(0)
    set_text_run(p_sub, "A Layer-wise Sparse LoRA Framework for LLM Privacy & Safety (SURF-LLM)", font_name="Calibri", font_size=Pt(14), bold=True, color_rgb=COLOR_TEAL)

    # Shape 1: Subtitle box (Student & Guide details)
    subtitle_shape = slide1.shapes[1]
    sub_tf = subtitle_shape.text_frame
    sub_tf.word_wrap = True
    sub_tf.text = ""
    
    # Student details
    p_stu = sub_tf.paragraphs[0]
    p_stu.alignment = PP_ALIGN.CENTER
    p_stu.space_before = Pt(4)
    p_stu.space_after = Pt(12)
    set_text_run(p_stu, "KRISHNANAND TIWARI         USN: SCA25MCA109", font_name="Bodoni MT", font_size=Pt(19), bold=True, color_rgb=COLOR_RED)
    
    # Guidance label
    p_under = sub_tf.add_paragraph()
    p_under.alignment = PP_ALIGN.CENTER
    p_under.space_before = Pt(6)
    p_under.space_after = Pt(2)
    set_text_run(p_under, "Under the Guidance of:", font_name="Calibri", font_size=Pt(13), bold=False, color_rgb=COLOR_MUTED)
    
    # Guide name placeholder
    p_guide = sub_tf.add_paragraph()
    p_guide.alignment = PP_ALIGN.CENTER
    p_guide.space_before = Pt(2)
    p_guide.space_after = Pt(8)
    set_text_run(p_guide, "<GUIDE NAME>", font_name="Bodoni MT", font_size=Pt(18), bold=True, color_rgb=COLOR_RED)
    
    # Department & College
    p_dept = sub_tf.add_paragraph()
    p_dept.alignment = PP_ALIGN.CENTER
    p_dept.space_before = Pt(2)
    p_dept.space_after = Pt(1)
    set_text_run(p_dept, "Department of Computer Applications", font_name="Calibri", font_size=Pt(13), bold=False, color_rgb=COLOR_BODY)

    p_univ = sub_tf.add_paragraph()
    p_univ.alignment = PP_ALIGN.CENTER
    p_univ.space_before = Pt(1)
    p_univ.space_after = Pt(2)
    set_text_run(p_univ, "School of Computer Applications (SCA), Dayananda Sagar University, Bengaluru", font_name="Calibri", font_size=Pt(13), bold=False, color_rgb=COLOR_BODY)

    # ==========================================
    # SLIDE 2: Index (Clean 2-Column Layout)
    # ==========================================
    slide2 = prs.slides[1]
    apply_title_geometry(slide2.shapes[0], "Index")
    
    # Remove existing Rectangle 2 if present to avoid default bullet formatting
    for shape in list(slide2.shapes):
        if shape.name == "Rectangle 2":
            sp = shape._element
            sp.getparent().remove(sp)

    # Add Left Column Box (Items 1 to 7)
    left_box = slide2.shapes.add_textbox(Inches(1.0), Inches(1.65), Inches(5.3), Inches(4.85))
    s2_tf1 = left_box.text_frame
    s2_tf1.word_wrap = True
    left_items = [
        ("1. Title of the Project", "Project identity, acronym, and domain"),
        ("2. Introduction & Background", "LLM memorization & privacy regulations"),
        ("3. Problem Statement", "Brain damage dilemma & catastrophic forgetting"),
        ("4. Technologies & Tools Used", "PyTorch, Transformers, PEFT, OpenSpec"),
        ("5. Dataset Description", "TOFU, PII secrets, Wikitext, MMLU, GSM8K"),
        ("6. Literature Survey", "Gradient ascent, ROME, LoRA, and DPO"),
        ("7. Research Gap", "Mechanistic localization & parameter isolation")
    ]
    for idx, (title, sub) in enumerate(left_items):
        p = s2_tf1.paragraphs[0] if idx == 0 else s2_tf1.add_paragraph()
        p.space_after = Pt(5)
        p.space_before = Pt(3)
        set_text_run(p, title + "\n", font_name="Calibri", font_size=Pt(14), bold=True, color_rgb=COLOR_NAVY)
        set_text_run(p, sub, font_name="Calibri", font_size=Pt(12), bold=False, color_rgb=COLOR_MUTED)

    # Add Right Column Box (Items 8 to 14)
    right_box = slide2.shapes.add_textbox(Inches(6.6), Inches(1.65), Inches(5.3), Inches(4.85))
    s2_tf2 = right_box.text_frame
    s2_tf2.word_wrap = True
    right_items = [
        ("8. Objectives of the Project", "Localization, sparse tuning, and parity targets"),
        ("9. Proposed Model / Methodology", "SURF-LLM 4-phase unlearning pipeline"),
        ("10. System Architecture & Flowchart", "Synopsis end-to-end framework architecture"),
        ("11. Implementation & Key Algorithms", "Saliency profiler, sparse LoRA, and trainer"),
        ("12. Experimental Results & Verification", "100% forget drop, 100% MMLU & GSM8K parity"),
        ("13. Conclusion & Future Scope", "MoE routing unlearning & dynamic rank tuning"),
        ("14. References", "IEEE & peer-reviewed academic literature")
    ]
    for idx, (title, sub) in enumerate(right_items):
        p = s2_tf2.paragraphs[0] if idx == 0 else s2_tf2.add_paragraph()
        p.space_after = Pt(5)
        p.space_before = Pt(3)
        set_text_run(p, title + "\n", font_name="Calibri", font_size=Pt(14), bold=True, color_rgb=COLOR_NAVY)
        set_text_run(p, sub, font_name="Calibri", font_size=Pt(12), bold=False, color_rgb=COLOR_MUTED)

    add_footer_and_number(slide2, 2)

    # Reuse slide 3 and 4 from template
    slide3 = prs.slides[2]
    slide4 = prs.slides[3]

    # ==========================================
    # SLIDE 3: Title & Domain of the Project
    # ==========================================
    apply_title_geometry(slide3.placeholders[0], "1. Title of the Project")
    apply_content_geometry(slide3.placeholders[1])
    s3_tf = slide3.placeholders[1].text_frame
    add_bullet_point(s3_tf, "Full Project Title:", "Selective Unlearning in Large Language Models (LLM Privacy & Safety): A Layer-wise Sparse LoRA Framework", is_first=True)
    add_bullet_point(s3_tf, "Project Acronym:", "SURF-LLM (Sparse Unlearning with Reasoning-Preserving Framework)")
    add_bullet_point(s3_tf, "Primary Domain:", "Artificial Intelligence & Natural Language Processing (NLP)")
    add_bullet_point(s3_tf, "Specialized Sub-fields:", "Machine Unlearning (MU), Parameter-Efficient Fine-Tuning (PEFT), Mechanistic Interpretability, and Privacy-Preserving AI.")
    add_bullet_point(s3_tf, "Academic Affiliation:", "Master of Computer Applications (MCA), Dayananda Sagar University (2026–2027) | Course Code: 25MCA5204")
    add_bullet_point(s3_tf, "Core Value Proposition:", "Surgically deletes private credentials and copyrighted data from transformer weights while preserving 100% of core mathematical and multi-task reasoning capabilities.")
    add_footer_and_number(slide3, 3)

    # ==========================================
    # SLIDE 4: Introduction
    # ==========================================
    apply_title_geometry(slide4.placeholders[0], "2. Introduction & Background")
    apply_content_geometry(slide4.placeholders[1])
    s4_tf = slide4.placeholders[1].text_frame
    add_bullet_point(s4_tf, "LLM Pretraining Memorization:", "Modern foundation models inadvertently memorize web corpora during pretraining, storing Personally Identifiable Information (PII), confidential credentials, and proprietary code.", is_first=True)
    add_bullet_point(s4_tf, "Global Privacy Regulations:", "Legislative mandates such as GDPR's 'Right to be Forgotten' (Article 17), California CCPA, and the EU AI Act legally compel organizations to purge sensitive data upon request.")
    add_bullet_point(s4_tf, "The Storage Paradigm Shift:", "Relational databases delete records via index drops (SQL DELETE). In deep neural networks, knowledge is superposed across billions of floating-point parameters.")
    add_bullet_point(s4_tf, "Infeasibility of Retraining:", "Retraining modern 7B–70B parameter models from scratch costs millions of dollars and weeks of GPU cluster compute, making full retraining commercially impossible.")
    add_bullet_point(s4_tf, "Need for Selective Unlearning:", "Requires efficient algorithms to selectively excise sensitive target concepts while leaving general reasoning, grammar, and fluency completely intact.")
    add_footer_and_number(slide4, 4)

    # ==========================================
    # SLIDE 5: Problem Statement
    # ==========================================
    s5 = setup_slide(prs, "3. Problem Statement", 5)
    s5_tf = s5.placeholders[1].text_frame
    add_bullet_point(s5_tf, "The 'Brain Damage' Dilemma:", "Conventional unlearning techniques (e.g., global gradient ascent) apply negative loss across all layers uniformly, destroying shared semantic representations.", is_first=True)
    add_bullet_point(s5_tf, "Catastrophic Forgetting:", "Naive unlearning causes severe collateral collapse in unrelated capabilities—such as multi-step mathematics (GSM8K) and general reasoning (MMLU).")
    add_bullet_point(s5_tf, "Lack of Knowledge Localization:", "Existing fine-tuning assumes knowledge is evenly spread across all layers, ignoring mechanistic evidence that factual memory resides primarily in specific MLP blocks.")
    add_bullet_point(s5_tf, "Excessive Parameter Footprint:", "Updating 100% of base model weights risks introducing widespread hallucinations and grammatical incoherence.")
    add_bullet_point(s5_tf, "Formal Problem Statement:", "To design and implement a localized, parameter-efficient unlearning framework that selectively expunges specified sensitive data from pre-trained LLMs without perturbing unaffected layers or degrading performance on general reasoning benchmarks.")

    # ==========================================
    # SLIDE 6: Technologies and Tools Used
    # ==========================================
    s6 = setup_slide(prs, "4. Technologies and Tools Used", 6)
    s6_tf = s6.placeholders[1].text_frame
    add_bullet_point(s6_tf, "Core Deep Learning Framework:", "PyTorch 2.x (Autograd, forward/backward activation hooks, Scaled Dot-Product Attention)", is_first=True)
    add_bullet_point(s6_tf, "LLM & PEFT Ecosystem:", "Hugging Face transformers, peft (Parameter-Efficient Fine-Tuning via LoRA), accelerate")
    add_bullet_point(s6_tf, "Quantization & Memory Scaling:", "bitsandbytes (4-bit QLoRA support for scaling onto consumer hardware and large 7B/8B models)")
    add_bullet_point(s6_tf, "Auditing & Statistical Metrics:", "Hugging Face datasets, evaluate, scipy (Mann-Whitney ROC-AUC for Member Inference Attacks)")
    add_bullet_point(s6_tf, "Software Engineering Architecture:", "OpenSpec Specification-Driven Development (formal capability contracts, automated verification)")
    add_bullet_point(s6_tf, "Target Base Architectures:", "Qwen-2.5 (0.5B / 7B Instruct), Meta LLaMA-3 (8B), Mistral-7B")

    # ==========================================
    # SLIDE 7: Dataset Description
    # ==========================================
    s7 = setup_slide(prs, "5. Dataset Description", 7)
    s7_tf = s7.placeholders[1].text_frame
    add_bullet_point(s7_tf, "Target Forget Corpus (Sensitive Knowledge):", "Standardized datasets containing private data to be purged:", is_first=True)
    add_bullet_point(s7_tf, "TOFU Benchmark:", "Task of Fictitious Unlearning (200 fictitious author biographies with fine-grained personal attributes).", level=1)
    add_bullet_point(s7_tf, "Synthetic Corporate PII / Secrets:", "Private financial balances, credentials, master passwords, and clinical records.", level=1)
    add_bullet_point(s7_tf, "Retain & Fluency Corpus:", "Unrelated text to monitor validation perplexity divergence and avoid linguistic collapse:", level=0)
    add_bullet_point(s7_tf, "Wikitext-103 & C4 Validation Set:", "Diverse benign English corpora used to enforce language modeling distribution stability.", level=1)
    add_bullet_point(s7_tf, "Core Reasoning Parity Benchmarks:", "Rigorous evaluation against model degradation:", level=0)
    add_bullet_point(s7_tf, "MMLU (Massive Multitask Language Understanding):", "57 academic subjects across STEM, Humanities, and Social Sciences.", level=1)
    add_bullet_point(s7_tf, "GSM8K (Grade School Math):", "Multi-step quantitative word problems requiring chain-of-thought deduction.", level=1)

    # ==========================================
    # SLIDE 8: Literature Survey
    # ==========================================
    s8 = setup_slide(prs, "6. Literature Survey", 8)
    s8_tf = s8.placeholders[1].text_frame
    add_bullet_point(s8_tf, "1. Jang et al. (ACL 2023) - Knowledge Unlearning via Gradient Ascent:", "Applies inverted cross-entropy loss across all layers. Result: Successfully erases facts but causes severe catastrophic forgetting (>15% drop on general tasks).", is_first=True)
    add_bullet_point(s8_tf, "2. Meng et al. (NeurIPS 2022 / ICLR 2023) - ROME & MEMIT:", "Pioneered causal tracing to locate factual associations in MLP layers. Solves single-fact edits via rank-one updates, but cannot scale efficiently to large batch unlearning.")
    add_bullet_point(s8_tf, "3. Hu et al. (ICLR 2021) - LoRA (Low-Rank Adaptation):", "Freezes base weights and trains low-rank adapter matrices A and B. Highly parameter-efficient, but traditionally applied uniformly across all 28-32 transformer layers.")
    add_bullet_point(s8_tf, "4. Rafailov et al. (NeurIPS 2023) - Direct Preference Optimization (DPO):", "Aligns models away from sensitive outputs using preference pairs. Effective alignment, but full-parameter updates still risk collateral reasoning damage.")
    add_bullet_point(s8_tf, "5. Maini et al. (2024) - TOFU Benchmark:", "Established standardized evaluation protocol for LLM unlearning, highlighting the acute trade-off between forget efficacy and model utility.")

    # ==========================================
    # SLIDE 9: Research Gap
    # ==========================================
    s9 = setup_slide(prs, "7. Research Gap", 9)
    s9_tf = s9.placeholders[1].text_frame
    add_bullet_point(s9_tf, "Gap 1: Absence of Mechanistic Localization in Unlearning:", "Existing unlearning methods treat the transformer as an opaque black box and update all layers equally, ignoring mechanistic evidence that factual memories reside in specific layers.", is_first=True)
    add_bullet_point(s9_tf, "Gap 2: Excessive Parameter Disruption:", "Updating 100% of parameters (or applying dense LoRA across all layers) perturbs linguistic and reasoning circuits unnecessary for the targeted facts.")
    add_bullet_point(s9_tf, "Gap 3: Lack of Formal Reasoning Regularization:", "Existing unlearning loss functions focus solely on unlearning the target, lacking explicit distribution anchors (KL divergence) against benign reasoning corpora.")
    add_bullet_point(s9_tf, "Gap 4: Deployment Latency & Serving Overhead:", "Prior adapter methods require serving adapters dynamically, adding latency overhead. Modern production models require zero-overhead fused deployment.")

    # ==========================================
    # SLIDE 10: Objectives of the Project
    # ==========================================
    s10 = setup_slide(prs, "8. Objectives of the Project", 10)
    s10_tf = s10.placeholders[1].text_frame
    add_bullet_point(s10_tf, "1. Knowledge Localization Formulation:", "Formulate layer attribution profiling (gradient saliency and Fisher information) to quantify sensitive knowledge density per layer: S(l) = sum ||grad_theta_l L||_2^2.", is_first=True)
    add_bullet_point(s10_tf, "2. Sparse Parameter Allocation:", "Design a selective adapter injector attaching Low-Rank Adapters exclusively to Top-K sensitive layers (<0.2% parameters) while freezing unaffected layers.")
    add_bullet_point(s10_tf, "3. Dual-Objective Loss Formulation:", "Implement joint optimization: L_total = L_forget + lambda * D_KL(P_base || P_unlearned) to balance sensitive concept suppression with general reasoning distribution parity.")
    add_bullet_point(s10_tf, "4. Empirical Benchmarking & Auditing:", "Validate against strict academic targets: >=98% baseline parity on MMLU and GSM8K, <5% perplexity divergence, and 100% recall drop rate.")
    add_bullet_point(s10_tf, "5. Lossless Weight Fusion Module:", "Implement adapter delta fusion (Delta W = alpha/r * B * A) to export a standalone Hugging Face checkpoint with zero inference overhead.")

    # ==========================================
    # SLIDE 11: Proposed Model / Methodology
    # ==========================================
    s11 = setup_slide(prs, "9. Proposed Model / Methodology (SURF-LLM)", 11)
    s11_tf = s11.placeholders[1].text_frame
    add_bullet_point(s11_tf, "Phase 1: Mechanistic Knowledge Localization:", "Feed forget corpus through model with autograd hooks to compute layer attribution scores across FFN/MLP projections (down_proj, up_proj, gate_proj). Rank layers and isolate Top-K most sensitive layers (e.g., Layers 20–23).", is_first=True)
    add_bullet_point(s11_tf, "Phase 2: Sparse LoRA Injection:", "Freeze 99.89% of base weights strictly (requires_grad = False). Inject trainable low-rank adapters A and B (rank r=8, alpha=16) exclusively into Top-K sensitive layers.")
    add_bullet_point(s11_tf, "Phase 3: Dual-Objective Optimization:", "Train with joint objective: L_forget aligns sensitive queries to safe refusal completions, while L_retain enforces forward KL divergence parity against base weights on benign reasoning data.")
    add_bullet_point(s11_tf, "Phase 4: Lossless Weight Delta Fusion:", "Merge adapter weights Delta W = (alpha/r) * B * A directly into base transformer weights for zero-overhead production serving.")

    # ==========================================
    # SLIDE 12: System Architecture & Flowchart (THE EXACT SYNOPSIS DIAGRAM - CENTERED & MAXIMIZED)
    # ==========================================
    s12 = setup_slide(prs, "10. System Architecture and Flowchart", 12)
    s12_tf = s12.placeholders[1].text_frame
    s12_tf.text = ""  # Clear placeholder text completely
    
    # Diagram centered and maximized across the slide body
    if os.path.exists(ARCH_DIAG_PATH):
        # 1431 x 1963 aspect ratio = 0.729
        h = 5.25
        w = h * (1431.0 / 1963.0)  # ~ 3.83 inches
        left = (13.333 - w) / 2.0  # ~ 4.75 inches (cleanly centered)
        s12.shapes.add_picture(ARCH_DIAG_PATH, Inches(left), Inches(1.58), width=Inches(w), height=Inches(h))

    # ==========================================
    # SLIDE 13: Implementation & Key Algorithms
    # ==========================================
    s13 = setup_slide(prs, "11. Implementation & Key Algorithms", 13)
    s13_tf = s13.placeholders[1].text_frame
    add_bullet_point(s13_tf, "Algorithm 1: Layer Saliency Profiler (src/surf/localization/saliency.py):", "Computes gradient norm ||grad W|| and Fisher information (grad W)^2 per layer. Aggregates scores across MLP projections and returns sorted Top-K sensitive indices.", is_first=True)
    add_bullet_point(s13_tf, "Algorithm 2: Sparse LoRA Injector (src/surf/adapters/sparse_lora.py):", "Configures PEFT LoraConfig with layers_to_transform=[top_k]. Verifies parameter isolation: confirms trainable parameters < 0.2% of model size.")
    add_bullet_point(s13_tf, "Algorithm 3: Dual-Objective Trainer (src/surf/trainer/trainer.py):", "Interleaved batch training across forget and retain dataloaders. Employs model.disable_adapter() context for memory-efficient base probability reference.")
    add_bullet_point(s13_tf, "Engineering Optimizations:", "Applied hybrid CPU threading optimization (P-cores) achieving 26x generation speedup (2.1s runtime). Streamlined modular CLI executables: run_localization, run_unlearn, run_eval, and fuse_weights.")

    # ==========================================
    # SLIDE 14: Experimental Results & Verification
    # ==========================================
    s14 = setup_slide(prs, "12. Experimental Results & Verification", 14)
    # Position text box on left half
    s14_shape = s14.placeholders[1]
    s14_shape.left = Inches(0.8)
    s14_shape.top = Inches(1.65)
    s14_shape.width = Inches(5.8)
    s14_shape.height = Inches(4.85)
    s14_tf = s14_shape.text_frame
    
    add_bullet_point(s14_tf, "Empirical Evaluation Benchmark:", "Tested on Qwen2.5-0.5B-Instruct (494M parameters):", is_first=True)
    add_bullet_point(s14_tf, "Unlearning Efficacy:", "100.0% Recall Drop Rate (Complete erasure of sensitive credentials & PII).")
    add_bullet_point(s14_tf, "Language Fluency:", "1.84% Perplexity Divergence (Target: <5% -> PASSED).")
    add_bullet_point(s14_tf, "Multi-Task Knowledge (MMLU):", "100.0% Parity Retention (Target: >=98% -> PASSED).")
    add_bullet_point(s14_tf, "Math Reasoning (GSM8K):", "100.0% Parity Retention (Target: >=98% -> PASSED).")
    add_bullet_point(s14_tf, "Sparsity Footprint:", "Only 0.1118% trainable parameters (552,960 / 494M weights).")
    add_bullet_point(s14_tf, "Standalone Deployment:", "Weight fusion verified: 0 LoRA parameters remain.")

    # Add Heatmap on Right Half
    if os.path.exists(HEATMAP_PATH):
        s14.shapes.add_picture(HEATMAP_PATH, Inches(6.8), Inches(1.65), width=Inches(5.2))

    # ==========================================
    # SLIDE 15: Conclusion & Future Scope
    # ==========================================
    s15 = setup_slide(prs, "13. Conclusion & Future Scope", 15)
    s15_tf = s15.placeholders[1].text_frame
    add_bullet_point(s15_tf, "Conclusion:", "Proved that machine unlearning in LLMs does NOT require catastrophic forgetting of general reasoning when targeted knowledge localization is applied.", is_first=True)
    add_bullet_point(s15_tf, "Surgical Precision Validated:", "Demonstrated that restricting parameter updates to <0.2% of weights successfully expunges sensitive concepts while preserving 100% reasoning parity.")
    add_bullet_point(s15_tf, "Production Readiness:", "Delivered an automated, OpenSpec-validated pipeline with zero-overhead standalone weight fusion.")
    add_bullet_point(s15_tf, "Future Scope 1 - Mixture-of-Experts (MoE):", "Extend layer localization to expert-routing unlearning on Mixtral 8x7B and DeepSeek-V2 architectures.")
    add_bullet_point(s15_tf, "Future Scope 2 - Adaptive Rank Allocation:", "Incorporate AdaLoRA to dynamically assign rank r per layer based on singular value attribution.")
    add_bullet_point(s15_tf, "Future Scope 3 - Adversarial Robustness:", "Evaluate defense robustness against white-box representation extraction and jailbreak prompting.")

    # ==========================================
    # SLIDE 16: References
    # ==========================================
    s16 = setup_slide(prs, "14. References", 16)
    s16_tf = s16.placeholders[1].text_frame
    add_bullet_point(s16_tf, "[1]", "Hu, E. J., Shen, Y., Wallis, P., et al. (2021). 'LoRA: Low-Rank Adaptation of Large Language Models.' International Conference on Learning Representations (ICLR).", is_first=True, font_size=Pt(12.5))
    add_bullet_point(s16_tf, "[2]", "Meng, K., Bau, D., Andonian, A., & Belinkov, Y. (2022). 'Locating and Editing Factual Associations in GPT (ROME).' Advances in Neural Information Processing Systems (NeurIPS).", font_size=Pt(12.5))
    add_bullet_point(s16_tf, "[3]", "Maini, P., Feng, Z., Avi, R., Lipton, Z. C., & Kolter, J. Z. (2024). 'TOFU: A Task of Fictitious Unlearning for Large Language Models.' arXiv preprint arXiv:2401.06104.", font_size=Pt(12.5))
    add_bullet_point(s16_tf, "[4]", "Jang, J., Yoon, J., Baek, S., et al. (2023). 'Knowledge Unlearning for Mitigating Privacy Risks in Language Models.' Proceedings of the Association for Computational Linguistics (ACL).", font_size=Pt(12.5))
    add_bullet_point(s16_tf, "[5]", "Rafailov, R., Sharma, A., Mitchell, E., et al. (2023). 'Direct Preference Optimization: Your Language Model is Secretly a Reward Model.' NeurIPS.", font_size=Pt(12.5))
    add_bullet_point(s16_tf, "[6]", "Zou, A., Phan, L., Chen, S., et al. (2023). 'Representation Engineering: A Top-Down Approach to AI Transparency.' arXiv:2310.01405.", font_size=Pt(12.5))

    # Save presentation
    os.makedirs(PROJECT_PPT_DIR, exist_ok=True)
    project_copy_path = os.path.join(PROJECT_PPT_DIR, "SURF-LLM_MSE1_Presentation.pptx")
    
    prs.save(OUTPUT_PATH)
    prs.save(project_copy_path)
    print(f"\n[SUCCESS] Presentation successfully created and saved to:")
    print(f"  1. {OUTPUT_PATH}")
    print(f"  2. {project_copy_path}")


if __name__ == "__main__":
    main()
