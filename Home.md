A unified, production-ready framework to extract technical literature, mine chemical structures and spectra, generate domain-expert Q&A datasets with **canonical SMILES codes** and **diagram image replies** using **strictly local LLMs** (LM Studio), and fine-tune Gemma models using **LoRA / QLoRA** into standalone, deployable models.
##### [Detailed Documentation](https://github.com/karunakant/create_model_pdf_ocr/wiki/End%E2%80%90to%E2%80%90End-Fine%E2%80%90Tuning-Platform:-Technical-Architecture-&-Engineering-Guide)
##### [Implementation Plan](https://github.com/karunakant/create_model_pdf_ocr/wiki/Implementation-Plan-%E2%80%90-Specialized-Chemistry-Gemma-Fine%E2%80%90Tuning-Project)
##### [User Guide](https://github.com/karunakant/create_model_pdf_ocr/wiki/End%E2%80%90to%E2%80%90End-Fine%E2%80%90Tuning-Platform:-Technical-Architecture-&-Engineering-Guide)
##### [Implementation Plan is this](https://github.com/karunakant/create_model_pdf_ocr/wiki/Implementation-Plan-%E2%80%90-Specialized-Chemistry-Gemma-Fine%E2%80%90Tuning-Project)
---

## 🏗️ End-to-End Architecture

```text
 ┌─────────────────────────────────────────────────────────────────────────────┐
 │                Source PDFs (D:\karuna\training_pdf)                     │
 │               (80–90 Books/Papers across Root & Subfolders)                 │
 └──────────────────────────────────────┬──────────────────────────────────────┘
                                        │
                                        ▼
 ┌─────────────────────────────────────────────────────────────────────────────┐
 │        STAGE 1: Smart Deduplication & Diagram / Text Mining                 │
 │  • Automatic duplicate elimination via Filename & Content-Header MD5 Hash   │
 │  • C-accelerated PyMuPDF / pypdf streaming extraction                       │
 │  • Extracts & crops chemical structures, reaction schemes, and spectra      │
 │  • Semantic chunker with diagram-awareness and sliding overlap              │
 └──────────────────────────────────────┬──────────────────────────────────────┘
                                        │
                                        ▼
 ┌─────────────────────────────────────────────────────────────────────────────┐
 │        STAGE 2: Chemistry Q&A Pair Generation (LM Studio Local LLM)         │
 │  • Strictly local LLM (google/gemma-4-12b / gemma412b-it-chem on port 1234)│
 │  • Mandatory canonical SMILES strings for all chemical entities & reactions │
 │  • Model replies with embedded markdown figures: ![Figure](images/...)      │
 │  • SQLite WAL state tracker for 100% crash recovery & resumable execution   │
 └──────────────────────────────────────┬──────────────────────────────────────┘
                                        │
                                        ▼
 ┌─────────────────────────────────────────────────────────────────────────────┐
 │        STAGE 3: Dataset Formatting & Per-PDF Exports                        │
 │  • "One Big JSON per PDF": pdf-qa-finetune-pipeline/data/output/per_pdf/    │
 │  • Per-PDF JSONL datasets: pdf-qa-finetune-pipeline/data/output/per_pdf/    │
 │  • Master Consolidated Dataset: data/output/combined/dataset_combined.jsonl │
 └──────────────────────────────────────┬──────────────────────────────────────┘
                                        │
                                        ▼
 ┌─────────────────────────────────────────────────────────────────────────────┐
 │        STAGE 4: Supervised Fine-Tuning via LoRA / QLoRA (train.py)          │
 │  • Formats into native Gemma turn tokens (<|turn>user ... <turn|>)          │
 │  • ResponseOnlyCollator prompt masking (-100 label loss on user queries)    │
 │  • 4-bit NormalFloat (NF4) QLoRA fine-tuning optimized for NVIDIA RTX 5060  │
 └──────────────────────────────────────┬──────────────────────────────────────┘
                                        │
                                        ▼
 ┌─────────────────────────────────────────────────────────────────────────────┐
 │        STAGE 5: Weight Merging, GGUF Export & Interactive Chat              │
 │  • merge_weights.py: Merges adapter weights into standalone model           │
 │  • export_to_gguf.py: Converts model to GGUF for Ollama & llama.cpp         │
 │  • inference.py: Interactive chat terminal with strict domain guardrails    │
 └─────────────────────────────────────────────────────────────────────────────┘
```

---

## 📂 Unified Repository Layout

```text
d:\github\generate_ai_model\
├── run_pipeline.ps1            # Windows PowerShell Master Automation Script
├── run_pipeline.sh             # Cross-platform Bash Automation Script
├── QUICK_GUIDE.md              # Instant reference & operational commands
├── DOCUMENTATION.md            # In-depth technical architecture, GPU math & schema
├── README.md                   # Complete platform documentation (this file)
├── requirements.txt            # Unified dependencies (PyTorch, Transformers, PEFT, TRL, RDKit, etc.)
├── config.py                   # Central training hyperparameters & model targets
├── train.py                    # SFT Trainer with 4-bit QLoRA & ResponseOnlyCollator
├── merge_weights.py            # Merges LoRA adapters into standalone PyTorch/HF model
├── inference.py                # Interactive terminal chat & domain guardrail test suite
├── export_to_gguf.py           # Exports merged model to GGUF format
├── convert_hf_to_gguf.py       # Direct HuggingFace to GGUF converter
├── output_adapters/            # Checkpoints of trained LoRA adapter weights
├── final_merged_model/         # Standalone fine-tuned model (ready for inference)
├── output_gguf/                # GGUF model binaries for Ollama/llama.cpp
├── data/
│   ├── raw_qa.json             # 5,000 Chemistry & refusal guardrail Q&A pairs
│   ├── dataset_prep.py         # Converts raw JSON/JSONL into tokenized Arrow dataset
│   └── processed_dataset/      # Tokenized Arrow format for SFTTrainer
│
└── pdf-qa-finetune-pipeline/   # End-to-End PDF Ingestion & Q&A Generation Engine
    ├── config.py               # Extraction & LLM engine configurations
    ├── pipeline.py             # CLI orchestrator (status, extract, generate-qa, build-dataset)
    ├── extract/
    │   ├── pdf_extractor.py    # Streaming page text extractor (PyMuPDF / pypdf)
    │   ├── image_extractor.py  # C-accelerated diagram & spectra extractor
    │   ├── chunker.py          # Figure-aware semantic sliding-window chunker
    │   └── text_cleaner.py     # OCR cleaner & hyphenation normalizer
    ├── qa_generator/
    │   ├── generator.py        # Multithreaded batch generator with SQLite checkpoints
    │   ├── local_llm_client.py # Local LLM client (LM Studio / Ollama / Transformers)
    │   ├── prompt_templates.py # Specialized chemistry & canonical SMILES prompt engineering
    │   ├── validator.py        # Schema verification & deduplication
    │   └── chem_validator.py   # RDKit & pure-Python canonical SMILES syntax verifier
    ├── dataset/
    │   ├── builder.py          # Exports "One Big JSON per PDF" & combined JSONL
    │   └── stats.py            # Dataset distribution, token counts & profiling
    ├── storage/
    │   └── progress_tracker.py # ACID SQLite database (data/pipeline_state.db)
    └── data/
        ├── extracted/          # Cached raw text JSONs per PDF
        └── output/
            ├── images/         # Cropped figures/spectra (data/output/images/{pdf}/)
            ├── per_pdf/        # "One Big JSON per PDF" ({pdf_stem}_qa.json)
            └── combined/       # dataset_combined.jsonl
```

---

## 🚀 Quick Start: Running End-to-End

### 1. Ensure LM Studio Server is Running
Open **LM Studio**, load your model (`google/gemma-4-12b` or `gemma412b-it-chem`), and click **Start Server** on port `1234`.

### 2. Launch the Pipeline (One Command)
In PowerShell:
```powershell
cd d:\github\generate_ai_model
.\run_pipeline.ps1
```

*(Or in Git Bash / WSL / Linux: `./run_pipeline.sh`)*

The script automatically executes all 5 stages from source PDFs to the merged final model.

---

## 🔬 Key Capabilities & Specifications

### 1. Smart Deduplication
Automatically scans `D:\karuna\training_pdf` across all subdirectories (`Organic Chemistry`, `Inorganic Chemistry`, etc.). Uses a dual-stage filter (filename + MD5 binary header hash) to eliminate all duplicate copies without wasting disk I/O.

### 2. High-Yield Chemistry & SMILES Enforcement
Every Q&A pair is curated to domain-expert standards:
- **Canonical SMILES Codes**: Reactants, reagents, intermediates, and products include their canonical SMILES strings (e.g. `CCN(CC)C(=O)c1cccc(C)c1` for DEET, `c1ccccc1` for benzene) both in the answer text and in the `"smiles"` JSON field.
- **Image Replies**: When referencing a diagram, molecular structure, reaction scheme, or spectrum (NMR, IR, UV-Vis, Mass Spec), the answer embeds the markdown image: `![Figure](images/<pdf>/page_<p>_img_<i>.jpg)`.
- **Chemical Rigor**: Covers IUPAC nomenclature, formal oxidation states, electron-pushing arrow mechanisms, and spectroscopic peak assignments ($\delta$ in ppm, splitting, coupling constants $J$, IR wavenumbers $\text{cm}^{-1}$).

### 3. "One Big JSON per PDF" Output
In addition to the combined master dataset, the pipeline exports an individual formatted JSON for every single book/paper:
- Location: `pdf-qa-finetune-pipeline/data/output/per_pdf/<pdf_stem>_qa.json`
- Each entry contains the question, answer, SMILES codes, source page numbers, chunk ID, and image path.

### 4. 100% Crash-Resilient Architecture
All extraction states, chunk progress, and generated Q&A pairs are persisted atomically in SQLite (`pipeline_state.db`) using Write-Ahead Logging (WAL). If execution is ever interrupted (power cut, network blip, Ctrl+C), re-running the script resumes exactly where it stopped with **zero duplicate tokens**.

---

## 🛠️ Stage-by-Stage CLI Commands

| Action | PowerShell Command |
|---|---|
| **Check Pipeline Status** | `.\run_pipeline.ps1 -Stage status` |
| **Extract & Deduplicate Only** | `.\run_pipeline.ps1 -Stage extract` |
| **Generate Chemistry Q&A Only** | `.\run_pipeline.ps1 -Stage generate-qa -Workers 2` |
| **Build JSON/JSONL Datasets** | `.\run_pipeline.ps1 -Stage build-dataset` |
| **Fine-Tune with LoRA / QLoRA** | `.\run_pipeline.ps1 -Stage train -Epochs 3` |
| **Merge Adapters into Model** | `.\run_pipeline.ps1 -Stage merge` |
| **Export Merged Model to GGUF** | `& ".\.venv\Scripts\python.exe" export_to_gguf.py` |
| **Interactive Domain Chat** | `& ".\.venv\Scripts\python.exe" inference.py` |

---

## 🧪 Testing and Inference

After merging adapter weights into `final_merged_model`, run interactive chat to test the fine-tuned model:
```powershell
& ".\.venv\Scripts\python.exe" inference.py
```
Type any chemistry query (e.g., *"What is the 1H-NMR splitting pattern of diethyl ether?"* or *"Give the canonical SMILES string and synthesis of aspirin."*). The model will provide rigorous, domain-specific responses with SMILES representations.
