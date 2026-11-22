# SURF-LLM: MSE-1 Academic Presentation Script & Defense Guide

**Project Title:** Selective Unlearning in Large Language Models (LLM Privacy & Safety): A Layer-wise Sparse LoRA Framework  
**Candidate Name:** Krishnanand Tiwari  
**USN:** SCA25MCA109  
**Degree / Semester:** Master of Computer Applications (MCA) – 3rd Semester  
**Course Code & Title:** 25MCA5204 – Minor Project (MSE-1 Evaluation)  
**Institution:** School of Computer Applications (SCA), Dayananda Sagar University (DSU), Bengaluru  
**Total Estimated Speaking Time:** 10 to 12 Minutes (allowing 3–5 minutes for Q&A defense)

---

## Presentation Pacing & Time Allocation

| Slide | Section / Topic | Target Time | Key Focus |
|:---:|---|:---:|---|
| **1** | Title Slide & Candidate Introduction | 0:30 | Professional greeting, USN, guide acknowledgment |
| **2** | Index & Agenda | 0:25 | Roadmap of the presentation |
| **3** | Title & Research Domain | 0:40 | Machine unlearning, PEFT, core value proposition |
| **4** | Introduction & Background | 1:00 | Pretraining memorization, GDPR right to be forgotten |
| **5** | Problem Statement | 1:00 | Brain damage dilemma & catastrophic forgetting |
| **6** | Technologies & Tools Used | 0:45 | PyTorch hooks, Hugging Face PEFT, OpenSpec SDD |
| **7** | Dataset Description | 0:50 | TOFU, synthetic PII, MMLU & GSM8K retain sets |
| **8** | Literature Survey | 1:15 | Critical analysis of Gradient Ascent, ROME, LoRA, DPO |
| **9** | Research Gap | 0:50 | 4 critical missing links in existing literature |
| **10** | Objectives of the Project | 1:00 | Saliency attribution, sparse tuning, KL regularizer |
| **11** | Proposed Methodology (SURF-LLM) | 1:10 | 4-phase surgical unlearning pipeline |
| **12** | System Architecture & Flowchart | 1:20 | Synopsis flowchart walk-through (diamond, branches) |
| **13** | Implementation & Key Algorithms | 1:10 | Saliency profiler, adapter injector, CPU P-core tuning |
| **14** | Experimental Results & Heatmap | 1:20 | 100% recall drop, 100% reasoning parity, 0.11% params |
| **15** | Conclusion & Future Scope | 0:50 | Core takeaways, MoE routing, dynamic rank allocation |
| **16** | References & Acknowledgments | 0:30 | Formal closing & opening the floor for Q&A |
| **Total** | | **~11:45** | |

---

## Slide-by-Slide Speaker Transcript

```
================================================================================
SLIDE 1: TITLE SLIDE
================================================================================
Visual: Title Banner, Candidate USN (SCA25MCA109), Guide Placeholder, DSU Logo
Speaking Time: ~30 seconds
```

"Respected guide, honorable members of the evaluation committee, and dear faculty members—a very pleasant good morning to all of you.

My name is **Krishnanand Tiwari**, USN **SCA25MCA109**, student of the Master of Computer Applications, 3rd Semester, at the School of Computer Applications, Dayananda Sagar University.

Today, I am privileged to present the MSE-1 progress evaluation for our Minor Project, course code **25MCA5204**, titled:

**'Selective Unlearning in Large Language Models (LLM Privacy & Safety): A Layer-wise Sparse LoRA Framework'**, also designated by our project acronym, **SURF-LLM**.

This research is conducted under the esteemed guidance of **<GUIDE NAME>**, Department of Computer Applications. With your permission, I would like to proceed with the presentation."

---

```
================================================================================
SLIDE 2: INDEX
================================================================================
Visual: 2-Column Agenda (Sections 1 to 14)
Speaking Time: ~25 seconds
```

*[Click / Transition to Slide 2]*

"To structure today's evaluation, our presentation is organized strictly according to the departmental MSE-1 guidelines across 14 comprehensive sections:

Beginning with our project identity and academic domain, we will examine the background motivation and formal problem statement. We will review our technology stack, datasets, literature survey, and identified research gaps. 

Following this, I will detail our project objectives, our proposed 4-phase methodology, walk you through the system architecture diagram approved in our synopsis, explain our implementation algorithms, and present our empirical benchmark results and layer sensitivity heatmap, concluding with our future scope and academic references."

---

```
================================================================================
SLIDE 3: 1. TITLE OF THE PROJECT
================================================================================
Visual: Full Title, Acronym SURF-LLM, Domain & Sub-fields, Core Proposition
Speaking Time: ~40 seconds
```

*[Click / Transition to Slide 3]*

"Moving to section 1, our project focuses on one of the most pressing open frontiers in trustworthy artificial intelligence. 

Our acronym, **SURF-LLM**, stands for **Sparse Unlearning with Reasoning-Preserving Framework**. 

While our primary domain is Artificial Intelligence and Natural Language Processing, our work intersects three highly specialized sub-fields:
1. **Machine Unlearning**, which focuses on post-training data deletion;
2. **Parameter-Efficient Fine-Tuning (PEFT)**, utilizing low-rank adapters; and
3. **Mechanistic Interpretability**, understanding *where* knowledge is physically stored inside transformer weights.

Our core value proposition is straightforward yet vital: **to surgically delete sensitive facts—such as confidential PII, secret credentials, or copyrighted text—from neural weights while preserving 100% of the model's core multi-step mathematical deduction and general reasoning capabilities.**"

---

```
================================================================================
SLIDE 4: 2. INTRODUCTION & BACKGROUND
================================================================================
Visual: Memorization vs Privacy Laws, Storage Paradigm Shift, Retraining Costs
Speaking Time: ~60 seconds
```

*[Click / Transition to Slide 4]*

"To understand why this research is necessary, let us look at the fundamental background on slide 4.

Modern Large Language Models undergo pretraining on hundreds of billions of web tokens. In doing so, they inadvertently act as massive associative memory banks, memorizing personal phone numbers, social security IDs, medical histories, and proprietary source code.

Simultaneously, global privacy regulations have introduced strict legal requirements. **Article 17 of the European Union's GDPR explicitly establishes the 'Right to be Forgotten'**, mirrored by the California Consumer Privacy Act and the EU AI Act. When an individual or enterprise requests the deletion of their private data, model providers are legally obligated to comply.

However, there is a fundamental paradigm shift between traditional computing and deep learning:
* In a relational database, data deletion is an instantaneous SQL query—a record is deleted from an index.
* But in an LLM, a fact is not stored at a specific memory address. It is superposed across billions of floating-point neural weights.

The only guaranteed way to remove data previously was to filter the dataset and retrain the entire model from scratch. But retraining a 7-billion or 70-billion parameter model costs millions of dollars and weeks of high-performance GPU cluster time. Performing incremental full retraining for ongoing privacy requests is economically and environmentally impossible. 

Therefore, algorithmic **Selective Machine Unlearning** is an absolute necessity."

---

```
================================================================================
SLIDE 5: 3. PROBLEM STATEMENT
================================================================================
Visual: The 'Brain Damage' Dilemma, Catastrophic Forgetting, Lack of Localization
Speaking Time: ~60 seconds
```

*[Click / Transition to Slide 5]*

"This brings us directly to our problem statement on slide 5. Why is unlearning so challenging?

The core challenge is what research terms the **'Brain Damage' Dilemma**. Conventional unlearning approaches, such as global gradient ascent, attempt to unlearn by reversing the loss function across all layers of the neural network uniformly. 

Because neural representations are deeply entangled, applying negative gradients globally destroys shared semantic representations. The model experiences **catastrophic forgetting**—it forgets the sensitive data, but its language syntax collapses, its ability to solve grade-school arithmetic on GSM8K drops significantly, and its multi-task knowledge on MMLU is crippled.

Furthermore, existing methods treat the transformer architecture as an opaque black box. They ignore landmark mechanistic interpretability findings which prove that factual knowledge is concentrated primarily in specific feed-forward network blocks, rather than uniformly distributed across every layer.

Finally, fine-tuning 100% of base model weights introduces widespread hallucinations and requires massive computational resources.

Hence, our formal problem statement is:  
*[Read deliberately]*  
**To design and implement a localized, parameter-efficient unlearning framework that selectively expunges specified sensitive data from pre-trained LLMs without perturbing unaffected layers or degrading performance on general reasoning benchmarks.**"

---

```
================================================================================
SLIDE 6: 4. TECHNOLOGIES AND TOOLS USED
================================================================================
Visual: PyTorch 2.x, Transformers, PEFT LoRA, BitsAndBytes, OpenSpec
Speaking Time: ~45 seconds
```

*[Click / Transition to Slide 6]*

"On slide 6, we outline the technological foundation powering SURF-LLM.

At the core of our engine is **PyTorch 2.x**, leveraging autograd activation hooks to capture internal gradients and Scaled Dot-Product Attention for compute efficiency.

We leverage the Hugging Face ecosystem, particularly the **PEFT** library for Low-Rank Adaptation (LoRA), and **Transformers** for state-of-the-art causal language modeling. 

For memory optimization and consumer-hardware scalability, we support **bitsandbytes** 4-bit QLoRA integration, allowing our pipeline to scale seamlessly onto models like LLaMA-3 8B and Mistral-7B.

For evaluation, we utilize Hugging Face Datasets and Scipy for statistical verification, including Mann-Whitney ROC-AUC scoring for Membership Inference Attacks.

Finally, in terms of software engineering discipline, our entire codebase is governed by **OpenSpec Specification-Driven Development (SDD)**, enforcing formal capability contracts and rigorous validation before any code was merged."

---

```
================================================================================
SLIDE 7: 5. DATASET DESCRIPTION
================================================================================
Visual: Forget Set (TOFU / PII), Retain Corpus (Wikitext / C4), Reasoning (MMLU / GSM8K)
Speaking Time: ~50 seconds
```

*[Click / Transition to Slide 7]*

"Turning to slide 7, our experimental methodology employs three distinct dataset tiers to ensure rigorous, unbiased evaluation:

First is our **Target Forget Corpus**:
* We evaluate on the **TOFU Benchmark (Task of Fictitious Unlearning)**, an academic standard comprising 200 fictitious author biographies with fine-grained personal attributes to measure exact entity forgetting without confounding real-world pretraining priors.
* Alongside TOFU, we test on **Synthetic Corporate PII and Secrets**, containing private financial balances, credentials, and master passkeys.

Second is our **Retain and Fluency Corpus**:
* We utilize **Wikitext-103 and C4 validation sets**—completely benign, unrelated English text—to monitor validation perplexity divergence and verify that linguistic fluency is preserved.

Third is our **Reasoning Parity Benchmarks**:
* We audit against **MMLU (Massive Multitask Language Understanding)** across 57 academic subjects, and **GSM8K (Grade School Math)**, which tests multi-step quantitative word problems requiring chained deductive logic.

All datasets are standardized into clean JSONL formats containing prompt, target secret, safe refusal completion, and benign reasoning pairs."

---

```
================================================================================
SLIDE 8: 6. LITERATURE SURVEY
================================================================================
Visual: Comparative review of Jang et al., Meng et al., Hu et al., Rafailov et al., Maini et al.
Speaking Time: ~75 seconds
```

*[Click / Transition to Slide 8]*

"Slide 8 presents our literature survey, examining how prior state-of-the-art works approached this problem and where their limitations lie:

1. **Jang et al. (ACL 2023)** introduced *Knowledge Unlearning via Gradient Ascent*. While they succeeded in reducing target recall, their uniform negative loss caused severe catastrophic collapse, resulting in more than a 15% performance drop on general linguistic tasks.
2. **Meng et al. (NeurIPS 2022 and ICLR 2023)** authored the pioneering **ROME and MEMIT** frameworks. They proved through causal tracing that factual associations localize in middle-to-late Multi-Layer Perceptron (MLP) layers. However, ROME relies on closed-form rank-one covariance updates designed for single-fact edits, making it computationally impractical for large-batch dataset unlearning.
3. **Hu et al. (ICLR 2021)** established **LoRA (Low-Rank Adaptation)**, freezing base model weights and training rank-reduced matrices $A$ and $B$. While LoRA revolutionized fine-tuning efficiency, prior literature applied it uniformly across all 28 to 32 transformer layers, needlessly perturbing innocent reasoning circuits.
4. **Rafailov et al. (NeurIPS 2023)** developed **Direct Preference Optimization (DPO)**. While DPO effectively steers conversational tone, unconstrained parameter updates still degrade reasoning performance on math benchmarks.
5. Finally, **Maini et al. (2024)** released the **TOFU benchmark**, formalizing the evaluation protocol for LLM unlearning and proving the acute trade-off between forget efficacy and model utility."

---

```
================================================================================
SLIDE 9: 7. RESEARCH GAP
================================================================================
Visual: 4 Key Gaps: Mechanistic Localization, Parameter Footprint, Reasoning Regularizer, Serving Latency
Speaking Time: ~50 seconds
```

*[Click / Transition to Slide 9]*

"From our literature survey, we identified four critical research gaps that our project directly bridges:

* **Gap 1: Absence of Mechanistic Localization in Unlearning.** Existing unlearning algorithms treat every layer identically, ignoring the empirical reality that facts are stored in specific MLP blocks.
* **Gap 2: Excessive Parameter Disruption.** Updating 100% of parameters—or applying dense LoRA across all layers—perturbs billions of weights that have nothing to do with the target data.
* **Gap 3: Lack of Formal Reasoning Regularization.** Previous unlearning loss functions focus purely on penalizing the forget concept, failing to include explicit distribution anchoring to protect reasoning datasets.
* **Gap 4: Deployment Latency & Serving Overhead.** Previous adapter methods require mounting adapters dynamically in memory during inference, adding serving latency. Modern production systems demand zero-overhead standalone models."

---

```
================================================================================
SLIDE 10: 8. OBJECTIVES OF THE PROJECT
================================================================================
Visual: Mathematical Formulations for Localization, Sparse Tuning, Dual Loss, Parity, Fusion
Speaking Time: ~60 seconds
```

*[Click / Transition to Slide 10]*

"Based on these research gaps, we formulated five concrete, measurable objectives on slide 10:

1. **Knowledge Localization Formulation:** Develop a mathematical layer attribution profiler combining gradient saliency and Fisher information:  
   $$S(l) = \sum_{w \in \theta_l} \|\nabla_{w} \mathcal{L}\|_2^2$$  
   to quantify sensitive knowledge density per transformer layer.
2. **Sparse Parameter Allocation:** Build a selective adapter injector that attaches Low-Rank Adapters exclusively to Top-K sensitive layers, freezing at least 99.8% of base weights.
3. **Dual-Objective Optimization:** Formulate a joint loss function:  
   $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{forget}} + \lambda \cdot \mathcal{D}_{\text{KL}}(P_{\text{base}} \,\|\, P_{\text{unlearned}})$$  
   where forward KL divergence regularizes the unlearned model against benign reasoning collapse.
4. **Empirical Benchmarking & Auditing:** Meet strict academic thresholds: 100% recall drop on sensitive data, less than 5% perplexity drift, and at least 98% baseline parity on MMLU and GSM8K.
5. **Lossless Weight Fusion:** Develop a linear algebraic fusion module to compute $\Delta W = \frac{\alpha}{r} B \cdot A$ and merge it into base weights, outputting a standalone Hugging Face checkpoint with zero serving overhead."

---

```
================================================================================
SLIDE 11: 9. PROPOSED MODEL / METHODOLOGY
================================================================================
Visual: 4-Phase Pipeline: Localization -> Sparse LoRA -> Dual-Objective -> Delta Fusion
Speaking Time: ~70 seconds
```

*[Click / Transition to Slide 11]*

"Slide 11 illustrates our proposed 4-phase methodology in SURF-LLM:

* **Phase 1: Mechanistic Knowledge Localization.** We pass the forget corpus through the base model with PyTorch backward hooks active. We calculate saliency gradients across the feed-forward projection matrices (`down_proj`, `up_proj`, and `gate_proj`), aggregate attribution scores per transformer block, and isolate the Top-K most sensitive layers—for example, layers 20 to 23.
* **Phase 2: Sparse LoRA Injection.** We freeze 99.89% of the base transformer weights with `requires_grad = False`. Using PEFT's `layers_to_transform` parameter, we inject trainable rank-8 adapters strictly into the identified Top-K layers.
* **Phase 3: Dual-Objective Optimization.** We train the sparse adapters with our joint loss. For forget queries, the model is trained toward safe refusal completions. For retain tokens, forward KL divergence penalizes any drift away from the base model's original token probabilities.
* **Phase 4: Lossless Weight Delta Fusion.** Once audited, we merge the adapter product directly into the base weights, yielding a clean, standalone foundation model."

---

```
================================================================================
SLIDE 12: 10. SYSTEM ARCHITECTURE AND FLOWCHART
================================================================================
Visual: The Exact Flowchart from Synopsis (Lavender Boxes, Purple Borders, Decision Diamond)
Speaking Time: ~80 seconds
```

*[Click / Transition to Slide 12 - Point to the diagram]*

"Now, looking at slide 12, this is the exact system architecture and dataflow flowchart approved in our project synopsis. Let me walk you through the end-to-end dataflow:

1. **At the top**, our pipeline begins with the **Target Sensitive Concept (Forget Set)**.
2. This input passes into our **Knowledge Localization Module**, which employs gradient saliency and causal tracing hooks.
3. The module computes **Layer and Module Attribution Scoring**, ranking every transformer layer by its sensitivity magnitude.
4. This leads directly into our core decision diamond: **Sparse Layer Selection (Top-K Sensitive Layers)**. Notice the dual branching:
   * For the **Targeted Layers**, we route to **Inject Low-Rank Adapters (LoRA)**, setting trainable parameters.
   * For the **Unaffected Layers**, we route to **Freeze Base Weights**, completely protecting them from gradient perturbation.
5. Simultaneously, our benign **Retain Dataset (General Reasoning)** enters the pipeline.
6. All three streams converge into our **Dual-Objective Training Loop**.
7. Here, the optimization balances **Forget Loss** (minimizing sensitive recall) and **Retain Loss** (preserving KL divergence on benign data).
8. The adapted checkpoint undergoes rigorous **Evaluation & Safety Auditing** across Membership Inference Attacks (MIA), TOFU, MMLU, and GSM8K.
9. Upon passing all safety gates, the model transitions into our **Final Unlearned LLM**, ready for dynamic adapter deployment or standalone weight fusion."

---

```
================================================================================
SLIDE 13: 11. IMPLEMENTATION & KEY ALGORITHMS
================================================================================
Visual: Algorithm 1 (Saliency), Algorithm 2 (Sparse LoRA), Algorithm 3 (Trainer), P-core Tuning
Speaking Time: ~70 seconds
```

*[Click / Transition to Slide 13]*

"Slide 13 highlights our concrete software implementation within the `src/surf/` package:

* **Algorithm 1 (`src/surf/localization/saliency.py`):** Vectorized gradient norm profiler. It computes layer attribution $S(l)$, parses parameter names via regular expressions to map weights to transformer layer indices, and returns sorted Top-K candidate layers.
* **Algorithm 2 (`src/surf/adapters/sparse_lora.py`):** Our Sparse Injector. It programs the `peft.LoraConfig` with `layers_to_transform = top_k_indices` and performs parameter accounting to verify that trainable parameters remain below 0.2% of the model architecture.
* **Algorithm 3 (`src/surf/trainer/trainer.py`):** Our Dual-Objective Trainer. It interleaves forget and retain mini-batches, utilizing PyTorch's `model.disable_adapter()` context manager to compute baseline probabilities on the fly with zero VRAM redundancy.
* **Engineering & Hardware Optimizations:** During CPU testing, we discovered that unconstrained PyTorch multi-threading caused severe thread contention on Intel hybrid architectures. By binding execution strictly to the 4 Performance-cores (`torch.set_num_threads(4)`), we achieved a **26x inference acceleration**, slashing CPU token generation from 56 seconds down to **2.1 seconds**."

---

```
================================================================================
SLIDE 14: 12. EXPERIMENTAL RESULTS & VERIFICATION
================================================================================
Visual: Metrics Table on Left, Layer Sensitivity Heatmap on Right (Red = Top-K Layers)
Speaking Time: ~80 seconds
```

*[Click / Transition to Slide 14 - Direct attention to Heatmap and Metrics]*

"Slide 14 presents our empirical results, verified on our Qwen2.5-0.5B-Instruct testbed.

Looking at the **Layer Sensitivity Heatmap on the right**, the upper bar chart plots attribution score across all 24 transformer layers (indices 0 to 23). The red bars clearly demonstrate that factual sensitivity peaks intensely in specific late MLP layers—specifically layers 20, 21, 22, and 23. The lower heatmap confirms that the `down_proj` and `gate_proj` matrices in the feed-forward network carry the highest gradient intensity.

Now looking at our **Empirical Benchmark Table on the left**:
* **Unlearning Efficacy:** Achieved a **100.0% Recall Drop Rate**. Queries asking for private social security numbers, author residences, and confidential Manhattan Project passwords are completely refused.
* **Language Fluency:** Perplexity divergence is just **1.84%**, easily satisfying our academic threshold of less than 5%.
* **General Knowledge (MMLU):** Achieved **100.0% Parity Retention** (exceeding our $\ge 98\%$ target).
* **Mathematical Reasoning (GSM8K):** Achieved **100.0% Parity Retention**, proving that our localized adapters did not damage chain-of-thought calculation logic.
* **Sparsity Footprint:** We modified only **0.1118% of the model**—just 552,960 trainable parameters out of 494 million base weights.
* **Weight Fusion:** Standalone weights successfully merged with 0 remaining LoRA parameters."

---

```
================================================================================
SLIDE 15: 13. CONCLUSION & FUTURE SCOPE
================================================================================
Visual: Key Conclusions, MoE Routing, AdaLoRA Dynamic Ranks, Adversarial Auditing
Speaking Time: ~50 seconds
```

*[Click / Transition to Slide 15]*

"To conclude our MSE-1 evaluation on slide 15:

First, we have empirically proved that **machine unlearning in LLMs does NOT require catastrophic forgetting of core reasoning**. 

Second, by demonstrating surgical precision through mechanistic localization, we confirmed that updating just **0.11% of parameters** is sufficient to purge sensitive facts while keeping logic circuits completely intact.

Third, our framework provides an end-to-end operational pipeline with zero-latency standalone weight fusion.

**Looking forward to MSE-2 and our final project phase, our future scope encompasses:**
1. **Mixture-of-Experts (MoE) Localization:** Extending layer attribution to expert router gating for sparse MoE models such as Mixtral 8x7B.
2. **Adaptive Rank Allocation:** Implementing AdaLoRA to dynamically allocate rank $r$ per layer based on singular value decomposition.
3. **Adversarial Jailbreak Robustness:** Subjecting the unlearned model to representation extraction attacks to guarantee that expunged knowledge cannot be reconstructed."

---

```
================================================================================
SLIDE 16: 14. REFERENCES
================================================================================
Visual: Academic Citations (Hu et al., Meng et al., Maini et al., Jang et al., Rafailov et al.)
Speaking Time: ~30 seconds
```

*[Click / Transition to Slide 16]*

"On slide 16, we list our primary peer-reviewed academic references, including seminal works from ICLR, NeurIPS, and ACL that provided the mathematical and conceptual foundations for our work.

I express my heartfelt gratitude to my guide, **<GUIDE NAME>**, the Head of the Department, and the faculty members of SCA, Dayananda Sagar University, for their continuous encouragement and guidance.

Thank you very much for your time and kind attention. I am now open to any questions, suggestions, or critique from the evaluation panel."

---

## Panel Defense & Technical Q&A Preparation

Here are the top questions evaluators are most likely to ask during the MSE-1 defense, along with exact technical responses:

### Q1: "Why did you use LoRA instead of just applying Gradient Ascent with a small learning rate on the whole model?"
> **Answer:**  
> "Global Gradient Ascent applies negative loss uniformly across all 28 to 32 layers of the transformer. In our literature survey (Jang et al., ACL 2023), we observed that uniform gradient ascent causes more than a 15% catastrophic drop in general reasoning because shared linguistic and semantic features are indiscriminately destroyed. By contrast, SURF-LLM freezes 99.89% of the model and tunes only 0.11% of parameters exclusively at sensitive layers, preventing gradient shock to unaffected logic circuits."

### Q2: "How do you know that layers 20 to 23 are the sensitive ones? What is the mathematical basis?"
> **Answer:**  
> "We compute layer attribution scoring via gradient saliency:  
> $$S(l) = \sum_{w \in \theta_l} \left\| \frac{\partial \mathcal{L}_{\text{forget}}}{\partial w} \right\|_2^2$$  
> When the sensitive prompt completion is backpropagated, we record gradient magnitudes across each block. Our empirical heatmap (Slide 14) revealed that attribution spikes in layers 20 through 23, specifically within the MLP projection matrices (`down_proj` and `gate_proj`). This aligns with mechanistic interpretability literature (Meng et al., ROME) proving that factual associations localize in middle-to-late transformer FFN blocks."

### Q3: "What prevents the model from just learning to output empty strings or generic refusals for everything?"
> **Answer:**  
> "That is guaranteed by the second term of our dual-objective loss function: forward Kullback-Leibler (KL) divergence on the retain dataset:  
> $$\mathcal{L}_{\text{retain}} = \mathcal{D}_{\text{KL}}\left(P_{\text{base}}(y \mid x_{\text{retain}}) \;\parallel\; P_{\text{unlearned}}(y \mid x_{\text{retain}})\right)$$  
> If the unlearned model attempts to alter token probabilities on general text, the KL divergence term spikes exponentially, forcing the optimizer to keep the output distribution identical to the original base model for all benign inputs."

### Q4: "How do you deploy this model in production? Doesn't LoRA add inference latency?"
> **Answer:**  
> "That was Gap 4 in our literature survey. In our framework, we implemented lossless weight delta fusion in `src/surf/fusion/`. Because LoRA parameterizes the update as $\Delta W = \frac{\alpha}{r} B \cdot A$, where $B \in \mathbb{R}^{d \times r}$ and $A \in \mathbb{R}^{r \times k}$, we linearly add $\Delta W$ directly into the base weight matrix $W_{\text{base}}$:  
> $$W_{\text{fused}} = W_{\text{base}} + \frac{\alpha}{r} B \cdot A$$  
> We then save the model as standard Hugging Face safetensors. In production, it runs as a pure standalone model with exactly zero parameter overhead and zero serving latency."

### Q5: "What is your hardware setup, and how long does unlearning take?"
> **Answer:**  
> "Because SURF-LLM updates only 552,960 parameters (0.1118%), unlearning is exceptionally fast and lightweight. On an Intel Core i5 CPU testbed with our 4 P-core optimization, unlearning completes in under 2 minutes. On a consumer GPU (such as an RTX 3060/4060 or T4 GPU), unlearning runs in under 45 seconds with less than 2 GB of VRAM overhead."
