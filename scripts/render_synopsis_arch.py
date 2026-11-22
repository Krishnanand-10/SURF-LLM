#!/usr/bin/env python3
import os
import re
import subprocess
from PIL import Image
import numpy as np

# Exact mermaid text from synopsis
mermaid_code = """flowchart TD
    A["Target Sensitive Concept (Forget Set)"] --> B["Knowledge Localization Module\\n(Gradient Saliency / Causal Tracing)"]
    B --> C["Layer & Module Attribution Scoring"]
    C --> D{"Sparse Layer Selection\\n(Top-K Sensitive Layers)"}
    D -->|Targeted Layers| E["Inject Low-Rank Adapters (LoRA)"]
    D -->|Unaffected Layers| F["Freeze Base Weights"]
    
    E --> G["Dual-Objective Training Loop"]
    F --> G
    
    H["Retain Dataset\\n(General Reasoning)"] --> G
    
    G --> I["Forget Loss: Minimize sensitive recall\\nRetain Loss: KL-Divergence / Cross-Entropy"]
    I --> J["Evaluation & Safety Auditing\\n(MIA, TOFU, MMLU, GSM8K)"]
    J --> K["Final Unlearned LLM\\n(Adapter Deployment or Weight Fusion)"]
"""

html_content = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<script src="https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js"></script>
<script>
  mermaid.initialize({{
    startOnLoad: true,
    theme: 'base',
    themeVariables: {{
      fontFamily: 'Calibri, Arial, sans-serif',
      fontSize: '24px',
      primaryColor: '#ECECFF',
      primaryBorderColor: '#7C3AED',
      primaryTextColor: '#1E1B4B',
      lineColor: '#334155',
      secondaryColor: '#F3E8FF',
      tertiaryColor: '#FFFFFF'
    }}
  }});
</script>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{
    background: white;
    width: 1500px;
    height: 2500px;
    display: flex;
    justify-content: center;
    align-items: center;
    overflow: hidden;
  }}
  .mermaid {{
    width: 1300px;
  }}
  .mermaid svg {{
    max-width: 100% !important;
    height: auto !important;
  }}
  .node rect, .node polygon {{
    stroke-width: 2.5px !important;
  }}
  .edgePath path {{
    stroke-width: 2.5px !important;
  }}
  .edgeLabel {{
    font-size: 20px !important;
    font-weight: bold !important;
    background-color: #F8FAFC !important;
  }}
</style>
</head>
<body>
  <div class="mermaid">
{mermaid_code}
  </div>
</body>
</html>"""

html_path = "/home/krishna/SURF-LLM/outputs/synopsis_test_render.html"
png_path = "/home/krishna/SURF-LLM/outputs/synopsis_test_render.png"
out_path = "/home/krishna/SURF-LLM/outputs/synopsis_architecture_exact.png"

with open(html_path, "w") as f:
    f.write(html_content)

subprocess.run([
    'google-chrome',
    '--headless',
    '--disable-gpu',
    '--window-size=1600,2600',
    '--virtual-time-budget=4000',
    f'--screenshot={png_path}',
    html_path
], check=True)

img = Image.open(png_path)
arr = np.array(img.convert('RGB'))
mask = np.any(arr < 250, axis=2)
coords = np.argwhere(mask)
y0, x0 = coords.min(axis=0)
y1, x1 = coords.max(axis=0)
print(f'Rendered bbox: x0={x0}, y0={y0}, x1={x1}, y1={y1}, total_size={img.size}')

p = 25
cropped = img.crop((max(0, x0-p), max(0, y0-p), min(img.width, x1+p), min(img.height, y1+p)))
cropped.save(out_path)
print('Exact large-text synopsis architecture saved to:', out_path, 'size:', cropped.size)
