# Mitigating Hallucination and Perception Errors in Vision-Language Agents

**MSc Artificial Intelligence Dissertation**
Heriot-Watt University | F21MP Masters Project and Dissertation
**Author:** Vedhagiri Alagesan (H00492691)
**Supervisor:** Dr. Oliver Lemon

---

## Overview

Vision-language models (VLMs) confidently assert things that are not in the image — objects that do not exist, counts that are wrong, spatial relationships that are inverted. This project investigates how to reduce these hallucinations systematically using a modular three-stage pipeline applied to **LLaVA-1.5-7B** evaluated on the **COCO validation dataset**.

The pipeline combines:
- **YOLOv8 object detection grounding** — constrains model outputs to verified detected objects
- **Chain-of-thought (CoT) prompting with self-verification** — structures reasoning explicitly
- **GRPO reinforcement learning fine-tuning via LoRA** — shifts model behaviour with hallucination-aware rewards

---

## Key Results

| Metric | Baseline | Post-GRPO | Improvement |
|---|---|---|---|
| Existence Hallucination Rate | 8.2% | **0.3%** | −96% |
| Existence Accuracy | 87.9% | **94.0%** | +6.1% |
| Count Accuracy | 75.0% | **83.4%** | +8.4% |
| Spatial Accuracy | 45.3% | **57.6%** | +12.3% |
| Spatial Hallucination Rate | 54.7% | **31.2%** | −23.5% |

**External validation:** Post-GRPO achieves **94.03% existence accuracy** on the POPE Random benchmark (benchmark reference: 95.00%), confirming the results generalise beyond the internal evaluation protocol.

---

## Repository Structure

```
MC/
├── Complete_Dissertation_Pipeline.ipynb   # Main implementation notebook
├── local_demo.py                          # Standalone demonstration script
│
├── create_ablation_from_final_results.py  # Ablation table generation
├── create_ablation_visualizations.py      # Ablation figure generation
├── create_benchmark_comparison_figure.py  # Benchmark comparison figure
├── create_pope_comparison.py              # POPE comparison table
├── create_pope_visualization.py           # POPE comparison figure
│
├── final_results/                         # Evaluation outputs
│   ├── dissertation_complete_results.json # Full JSON results
│   ├── dissertation_results_table.csv     # Main results table
│   ├── ablation_study_summary.csv         # Ablation analysis
│   ├── training_history.csv              # GRPO training logs
│   └── comprehensive_results.png         # Results visualisation
│
├── ablation_results/                      # Ablation study figures
│   ├── ablation_metrics_grid.png/.pdf
│   ├── ablation_improvements.png/.pdf
│   ├── grpo_training_dynamics.png/.pdf
│   ├── pope_comparison_figure.png/.pdf
│   └── benchmark_comparison_figure.png/.pdf
│
└── grpo_trained_model/
    └── grpo_trained_lora/                 # Trained LoRA adapter (weights excluded)
        ├── adapter_config.json
        ├── config.json
        ├── generation_config.json
        ├── processor_config.json
        ├── chat_template.jinja
        ├── tokenizer.json
        └── tokenizer_config.json
```

> **Note:** Model weight files (`adapter_model.safetensors`, `model.safetensors`, `yolov8n.pt`) are excluded via `.gitignore` due to file-size constraints. The LoRA configuration files are included so the adapter can be reconstructed from the HuggingFace base checkpoint.

---

## Setup and Installation

### Requirements
```bash
pip install torch torchvision transformers peft bitsandbytes
pip install ultralytics pillow datasets tqdm matplotlib numpy
```

### Hardware
- GPU with at least **16GB VRAM** recommended
- Model runs under 4-bit NF4 quantisation (tested on NVIDIA A100)

### Running the Pipeline

**Full pipeline (Jupyter):**
```bash
jupyter notebook Complete_Dissertation_Pipeline.ipynb
```

**Standalone demo:**
```bash
python local_demo.py
```

### Loading the LoRA Adapter
```python
from peft import PeftModel
from transformers import LlavaForConditionalGeneration

base_model = LlavaForConditionalGeneration.from_pretrained("llava-hf/llava-1.5-7b-hf")
model = PeftModel.from_pretrained(base_model, "./grpo_trained_model/grpo_trained_lora")
```

---

## Methodology

### Four Hallucination Types Evaluated
| Type | Description | Metric |
|---|---|---|
| **Existence** | Model claims absent objects are present | Hallucination rate, Precision, Recall, F1 |
| **Misidentification** | Model labels objects with wrong category | Precision, Recall, F1 |
| **Count** | Model reports incorrect object counts | Accuracy, MAE |
| **Spatial** | Model misrepresents object positions | Accuracy, Hallucination rate |

### Experimental Configurations
1. **Baseline** — Unmodified LLaVA-1.5-7B, no mitigation
2. **CoT + Self-Verify** — Chain-of-thought prompting with self-verification
3. **Full Pipeline** — YOLOv8 grounding + CoT + Self-Verify
4. **Post-GRPO** — Full Pipeline + GRPO reinforcement learning fine-tuning

---

## Citation

If you use this work, please cite:

```
Alagesan, V. (2025). Mitigating Hallucination and Perception Errors in Vision-Language Agents.
MSc Dissertation, School of Mathematical and Computer Sciences,
Heriot-Watt University, Edinburgh.
```

---

## Acknowledgements

Supervised by **Dr. Oliver Lemon**, Heriot-Watt University.
Built on open-source contributions from the LLaVA, YOLOv8, COCO, and HuggingFace communities.
