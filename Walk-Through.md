# Project Walkthrough - Specialized Chemistry Gemma Model

The fine-tuning framework for extending Gemma models (Gemma 12B / 9B / 27B) dedicated strictly to Chemistry has been fully implemented in [gemma4E4B-chemistry](https://huggingface.co/karunakant/gemma4E4B-chemistry).

## Created Code & Configuration Files

| File | Description |
| :--- | :--- |
| [`config.py`](file:///./config.py) | Central configuration containing system prompts, LoRA hyperparams (`r=16`, `alpha=32`), learning rates, 4-bit QLoRA settings, and output directories. |
| [`data/raw_qa.json`](file:///./data/raw_qa.json) | 5,000 Q&A dataset containing specialized organic/inorganic chemistry, NMR, IR, UV-Vis, Mass Spectrometry questions and out-of-domain refusal samples. |
| [`data/generate_dataset.py`](file:///./data/generate_dataset.py) | Generates 5,000 specialized Q&A pairs with domain guardrails and outputs to `data/raw_qa.json`. |
| [`data/dataset_prep.py`](file:///./data/dataset_prep.py) | Dataset converter script that transforms raw QA pairs into Gemma 4 native turn prompt structures (`<|turn>user` / `<|turn>model`). |
| [`data/test_collator.py`](file:///./data/test_collator.py) | Verification script that tests `ResponseOnlyCollator` to ensure prompt tokens are masked (`-100`) and loss is computed strictly on response tokens. |
| [`train.py`](file:///./train.py) | Supervised fine-tuning script utilizing Hugging Face `transformers`, `peft` (LoRA/QLoRA), `trl` (`SFTTrainer`), and `bitsandbytes` to update weights. |
| [`inference.py`](file:///./inference.py) | Model evaluation & interactive chat engine with domain restriction guardrails. |
| [`merge_weights.py`](file:///./merge_weights.py) | Merges trained LoRA adapter weights back into base Gemma model weights for standalone deployment. |
| [`export_to_gguf.py`](file:///./export_to_gguf.py) | Converts fine-tuned Gemma model to GGUF format for local deployment with llama.cpp, Ollama, and LM Studio. |
| [`requirements.txt`](file:///./requirements.txt) | Complete dependency list (`torch`, `transformers`, `peft`, `trl`, `datasets`, `accelerate`, `bitsandbytes`). |
| [`README.md`](file:///./README.md) | Comprehensive step-by-step user documentation. |

---

## Workflow Guide

```mermaid
flowchart TD
    A["Raw Q&A Generator (data/generate_dataset.py)"] -->|data/raw_qa.json| B["Dataset Preprocessor (data/dataset_prep.py)"]
    B -->|HuggingFace Formatted Dataset| C["train.py (SFTTrainer + QLoRA)"]
    C -->|Updated Adapter Weights| D["inference.py (Interactive Chat & Benchmarks)"]
    C -->|merge_weights.py| E["Standalone Model Checkpoint (final_merged_model)"]
    E -->|export_to_gguf.py| F["Local GGUF Model (output_gguf/gemma4E4B-chemistry.gguf)"]
```
![flow diagram](image.png)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare & Generate Dataset
Generate the 5,000 Q&A dataset and convert it into Gemma 4 chat format:
```bash
python data/generate_dataset.py
python data/dataset_prep.py --input data/raw_qa.json
```

### 3. Update Model Weights (Fine-Tuning)
Execute weight training on your GPU:
```bash
python train.py --model_name google/gemma-2-9b-it --epochs 3 --lr 2e-4
```

### 4. Run Inference & Chat
```bash
# Interactive Chat Terminal
python inference.py --interactive

# Single Question Verification
python inference.py --query "Explain chemical shift in 1H NMR."
```

### 5. Merge Adapters to Standalone Model
```bash
python merge_weights.py --output_dir ./final_merged_model
```

### 6. Export to GGUF Format
```bash
python export_to_gguf.py --outtype f16
```


---

### 7. Model 2: Unsupervised Training (Raw PDF Text)
Train a second model directly on the raw extracted PDF chunks (`pipeline_state.db`) via continued pretraining:
```powershell
# 1. Train unsupervised LoRA adapters (auto-prepares data/processed_unsupervised_dataset/)
.\.venv\Scripts\python.exe train.py --unsupervised

# 2. Merge into a standalone model
.\.venv\Scripts\python.exe merge_weights.py --adapter_path .\output_adapters_unsupervised\final_adapter --output_dir .\final_merged_model_unsupervised

# 3. Export to GGUF (optional)
.\.venv\Scripts\python.exe .\tools\llama.cpp\convert_hf_to_gguf.py .\final_merged_model_unsupervised --outfile .\final_merged_model_unsupervised\model-f16.gguf --outtype f16
```

### 8. Combining Model 1 (Q&A) and Model 2 (Unsupervised)
- **Sequential Training (Recommended):** Train and merge Model 2 first (`final_merged_model_unsupervised/`), then train Model 1 on top of it (`python train.py --model_name .\final_merged_model_unsupervised`).
- **Adapter Merging:** Blend `output_adapters\final_adapter` and `output_adapters_unsupervised\final_adapter` on the same base model using PEFT's `add_weighted_adapter` (`linear`, `ties`, or `dare_ties`).
