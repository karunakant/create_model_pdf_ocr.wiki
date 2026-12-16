This project establishes a complete Python framework for fine-tuning Gemma models (such as Gemma 12B / 9B / 27B) using Parameter-Efficient Fine-Tuning (LoRA / QLoRA) on user-provided Question-Answer datasets. The fine-tuned model is constrained via system prompts and target data to respond exclusively to Chemistry queries while refusing out-of-domain prompts.

## Project Structure Overview
The project will be built directly inside `d:\Extend_Model`:

- `config.py`: Core configuration for model paths, hyper-parameters (LoRA r, alpha, learning rate, epoch count, batch sizes), quantization settings, and system prompt definitions.
- `data/raw_qa.json`: Sample dataset containing structured Chemistry QA pairs and out-of-domain refusal samples.
- `data/dataset_prep.py`: Script to convert user QA datasets (JSON/CSV/JSONL) into HuggingFace dataset format formatted with Gemma chat templates.
- `train.py`: Main SFT training script leveraging HuggingFace `transformers`, `peft` (LoRA/QLoRA), `trl` (`SFTTrainer`), and `bitsandbytes` to update adapter weights.
- `inference.py`: Interactive and programmatic test script to run inference on fine-tuned adapters, evaluate responses, and verify domain guardrails.
- `merge_weights.py`: Utility script to merge trained LoRA adapter weights back into the base model weights to produce a standalone model.
- `requirements.txt`: Python package dependencies (`torch`, `transformers`, `peft`, `trl`, `datasets`, `accelerate`, `bitsandbytes`, `scipy`).
- `README.md`: End-to-end user guide explaining environment setup, dataset formatting, training, inference, and GPU configuration.

## Proposed Components

### 1. Configuration & Core Settings (`config.py`)
- Defines `MODEL_NAME` (e.g. `google/gemma-2-9b-it` or configurable Gemma 12B target).
- Configures LoRA parameters: `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]`.
- System prompt definition enforcing strict scope:
  > *"You are a specialized AI assistant strictly dedicated to Chemistry (NMR, IR, UV-Vis, Mass Spectrometry, Raman, etc.). You answer ONLY questions regarding chemistry. For any question outside these domains, politely decline to answer."*

### 2. Dataset Preparation (`data/raw_qa.json` & `data/dataset_prep.py`)
- Supports reading list of `{"question": "...", "answer": "..."}` or conversation formats.
- Generates chat-formatted prompts using Gemma's native chat template (`<start_of_turn>user...<end_of_turn><start_of_turn>model...<end_of_turn>`).
- Includes initial chemistry examples (e.g. organic synthesis, IR absorption bands, 1H NMR chemical shifts, mass spec fragmentation) and refusal examples for non-chemistry queries.

### 3. Weight Update / Training Engine (`train.py`)
- Loads model in 4-bit QLoRA or 16-bit LoRA (configurable based on available VRAM).
- Uses `peft` `get_peft_model` for adapter weight training.
- Uses `trl.SFTTrainer` with `DataCollatorForCompletionOnlyLM` or standard causal LM collator for efficient gradient updates.
- Saves checkpoints and final LoRA adapter weights to `./output_adapters`.

### 4. Inference & Validation Pipeline (`inference.py`)
- Loads base model + trained LoRA adapter.
- Features dual-mode execution: single query benchmark testing and interactive chat terminal.
- Includes domain restriction verifier to ensure out-of-domain queries are rejected.

### 5. Weight Merging Utility (`merge_weights.py`)
- Combines base model weights and LoRA adapters into a standalone full model checkpoint (`./final_merged_model`).

## Verification Plan

### Automated / Local Verification
1. Verify Python file syntax and configuration loading.
2. Test `data/dataset_prep.py` by converting sample `raw_qa.json` into HuggingFace dataset format.
3. Validate mock training loop readiness and parameter compatibility with HuggingFace `transformers` & `peft`.
4. Test inference script structure and prompt formatting logic.

### User Action / Training Verification
- User installs `requirements.txt`.
- User provides their complete Q&A dataset into `data/raw_qa.json` (or points script to custom JSON/CSV).
- User executes `python train.py` on GPU enabled environment (CUDA PyTorch) to update weights.
