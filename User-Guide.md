# PDF-to-LoRA Fine-Tuning Pipeline: Comprehensive User Guide

An automated, local-first pipeline designed to process **large-scale technical literature** (80–90 textbooks and papers, ~500 pages each, ~45,000 pages total), extract digital text and scanned pages via hardware-accelerated OCR, crop chemical diagrams and spectra, generate high-quality Chemistry Q&A pairs (at least 20 questions per page) with **canonical SMILES codes** and **diagram image replies** using **LM Studio**, build training datasets, and fine-tune a specialized language model using LoRA/QLoRA.

---

## Table of Contents
1. [System Architecture](#1-system-architecture)
2. [Prerequisites & Environment Setup](#2-prerequisites--environment-setup)
3. [Input Data & Automated Deduplication](#3-input-data--automated-deduplication)
4. [Hardware-Accelerated Scanned PDF (OCR) Subsystem](#4-hardware-accelerated-scanned-pdf-ocr-subsystem)
5. [Chemical Intelligence: SMILES Codes & Diagram Extraction](#5-chemical-intelligence-smiles-codes--diagram-extraction)
6. [Complete Configuration Guide (`config.py`)](#6-complete-configuration-guide-configpy)
7. [Execution Modes (One-Click & Modular)](#7-execution-modes-one-click--modular)
8. [Dataset Output Formats](#8-dataset-output-formats)
9. [Fine-Tuning & Weight Merging](#9-fine-tuning--weight-merging)
10. [Database Schema & Crash Recovery](#10-database-schema--crash-recovery)
11. [Troubleshooting & FAQ](#11-troubleshooting--faq)

---

## 1. System Architecture

The pipeline consists of six modular stages linked by an ACID SQLite state engine:

```mermaid
flowchart TD
    subgraph S1["Stage 1: Discovery & Deduplication"]
        A["Source Directory & Subfolders<br/>(D:\karuna\training_pdf)"] --> B["Smart Deduplication Engine"]
        B -->|MD5 Hash + Filename| C["Unique PDF Books / Papers"]
    end

    subgraph S2["Stage 2: Multimodal Extraction"]
        C --> D1["Digital Pages<br/>(PyMuPDF C-Engine)"]
        C --> D2["Scanned Pages<br/>(Native Windows OCR)"]
        C --> D3["Spectra & Reaction Schemes<br/>(Image Extractor)"]
        D1 & D2 & D3 --> E["Figure-Aware Page Chunker"]
    end

    subgraph S3["Stage 3: Local LLM Q&A Generation"]
        E --> F["State Engine (pipeline_state.db)"]
        F --> G["Local LLM Client<br/>(LM Studio Gemma-4-12b)"]
        G --> H["Iterative Q&A Generator<br/>(≥ 20 pairs / page)"]
        H --> I["Chemistry & SMILES Validator"]
    end

    subgraph S4["Stage 4: Dataset Synthesis"]
        I --> J1["One Big JSON per PDF<br/>(data/output/per_pdf/)"]
        I --> J2["Consolidated JSONL Dataset<br/>(data/output/combined/)"]
    end

    subgraph S5["Stage 5: LoRA / QLoRA Training"]
        J2 --> K["ml-model-sandbox Bridge<br/>(4-bit QLoRA / PEFT)"]
        K --> L["Trained Adapter Weights<br/>(output_adapters/)"]
    end

    subgraph S6["Stage 6: Standalone Model Export"]
        L --> M["Weight Merger<br/>(merge_weights.py)"]
        M --> N["Final Standalone Model<br/>(final_merged_model/)"]
    end
```

---

## 2. Prerequisites & Environment Setup

### System Requirements
- **OS**: Windows 10/11 (64-bit) with PowerShell 5.1+
- **Python**: Python 3.10 to 3.12 (inside virtual environment `.venv`)
- **GPU**: NVIDIA GPU with 8GB+ VRAM recommended (RTX 3060/4060 or higher)
- **Local LLM Server**: [LM Studio](https://lmstudio.ai/) running on port `1234`

### Virtual Environment Verification
Open PowerShell and navigate to the pipeline directory:
```powershell
cd d:\github\generate_ai_model\pdf-qa-finetune-pipeline
..\.venv\Scripts\Activate.ps1
```

Verify installed packages:
```powershell
python -c "import pymupdf, winocr, torch, transformers; print('[+] All core libraries online!')"
```

### LM Studio Setup
1. Launch **LM Studio**.
2. Download or load your chemical/reasoning model (recommended: `google/gemma-4-12b` or `meta-llama-3.1-8b-instruct`).
3. Switch to the **Developer / Local Server** tab (`<->` icon).
4. Select the loaded model in the dropdown.
5. Click **Start Server** on port `1234`.
6. Confirm endpoint response at `http://localhost:1234/v1/models`.

---

## 3. Input Data & Automated Deduplication

### Directory Traversal
Place your source literature in `D:\karuna\training_pdf`. The pipeline automatically scans all folders and nested subfolders:
```text
D:\karuna\training_pdf\
├── Organic Chemistry\
│   ├── Clayden Solution Manual.pdf
│   └── Bruckner Organic Chemistry.pdf
├── Inorganic Chemistry\
│   ├── Book- NMR in Inorganic Chemistry by R.V. Parish.pdf
│   └── sample_chemistry_volume1.pdf
└── ...
```

### Smart Deduplication Mechanism
When running across multi-tier folders, users often have duplicated books across directories. The pipeline prevents wasted compute by applying a two-tier filter:
1. **Filename Filter**: Skips duplicate filenames encountered across different subdirectories.
2. **Binary Header & Size Fingerprinting**: Calculates an MD5 hash over the file's byte size and initial 16 KB binary header. Files that were renamed or copied with different names are caught and skipped automatically.

---

## 4. Hardware-Accelerated Scanned PDF (OCR) Subsystem

Many foundational textbooks (e.g., *NMR in Inorganic Chemistry*, *Clayden Solution Manual*, *Bioorganic Chemistry*) exist solely as scanned page bitmaps without a digital text layer.

### How the OCR Engine Works ([extract/ocr_engine.py](file:///d:/github/generate_ai_model/pdf-qa-finetune-pipeline/extract/ocr_engine.py))
1. **Automated Detection**: For each page, the extractor checks if digital text length is less than `MIN_PARAGRAPH_LENGTH` (40 characters).
2. **Zero-Copy Memory Buffer**: Renders the page at 150 DPI with an alpha channel (`pixmap.samples` as raw 4-channel RGBA). This eliminates disk writes and image encoding overhead.
3. **Windows Native OCR (`winocr`)**: Streams raw pixel bytes directly into `Windows.Media.Ocr.OcrEngine` (C++ subsystem built into Windows 10/11).
   - **Throughput**: Processes a 500-page scanned textbook in ~1.5 minutes (~0.15s per page).
   - **Offline**: Zero external model weights or internet connectivity needed.
4. **Scanned Canvas vs. Diagram Filter**:
   - In scanned books, every page contains a full-page background bitmap (e.g. 2400x3300 px).
   - The engine detects when an image covers >65% of the page area, extracting the text via OCR while preventing the full-page text screenshot from cluttering the diagram directory.

---

## 5. Chemical Intelligence: SMILES Codes & Diagram Extraction

### Canonical SMILES Codes
For every question and answer generated, the pipeline prompts the LLM to identify all involved molecules, reagents, catalysts, and intermediates, producing verified canonical SMILES strings:
```json
{
  "question": "What is the structure of the intermediate formed during the bromination of benzene?",
  "answer": "The reaction proceeds via an arenium ion (sigma complex) intermediate where the aromatic sextet is disrupted.\n\n![Figure](images/chemistry_vol1/page_0045_img_01.jpg)",
  "smiles": [
    "C1=CC=C(C=C1)Br",
    "[CH+]1C=CC=CC1Br"
  ],
  "image": "images/chemistry_vol1/page_0045_img_01.jpg"
}
```

### High-Resolution Diagram & Spectra Cropping
- **PyMuPDF Image Extractor**: Scans each page for inline chemical structures, NMR spectra, IR curves, and reaction schemes.
- **Artifact Suppression**: Filters out decorative line dividers, tiny bullet points, and icons (<80x80 px).
- **Figure Links in Answers**: When a diagram is present on a page, the prompt instructs the model to cite the figure markdown `![Figure](images/{pdf_stem}/page_{page}_img_{idx}.jpg)` directly in the answer.

---

## 6. Complete Configuration Guide (`config.py`)

All settings can be customized in [config.py](file:///d:/github/generate_ai_model/pdf-qa-finetune-pipeline/config.py) or overridden via environment variables:

| Variable | Default Value | Description |
| :--- | :--- | :--- |
| `PDF_INPUT_DIR` | `D:\karuna\training_pdf` | Root directory containing source PDFs. |
| `PDF_EXTRACTOR_ENGINE` | `pymupdf` | Primary engine (`pymupdf` for C-speed, fallback `pypdf`). |
| `ENABLE_OCR` | `True` | Automatically OCRs scanned pages without digital text. |
| `OCR_ENGINE` | `auto` | OCR backend (`auto`, `winocr`, `rapidocr`, `tesseract`). |
| `OCR_DPI` | `150` | Pixmap resolution for OCR (150 DPI balances speed and precision). |
| `CHUNK_MODE` | `page` | `page` enforces page-level chunks (ensuring ≥20 Qs per page). |
| `MIN_QUESTIONS_PER_PAGE` | `20` | Minimum target Q&A pairs generated for each page. |
| `QA_PAIRS_PER_CHUNK` | `20` | LLM generation batch target per chunk. |
| `LOCAL_LLM_BACKEND` | `lmstudio` | Backend: `lmstudio`, `ollama`, `openai_compatible`, `transformers`. |
| `LMSTUDIO_BASE_URL` | `http://localhost:1234/v1` | LM Studio local server URL. |
| `LMSTUDIO_MODEL` | `google/gemma-4-12b` | Model loaded in LM Studio. |
| `TEMPERATURE` | `0.2` | Generation temperature (low for factual chemical consistency). |
| `CONCURRENCY_WORKERS` | `2` | Number of simultaneous LLM requests sent to LM Studio. |
| `TRAIN_EPOCHS` | `3` | Fine-tuning epochs in `ml-model-sandbox`. |
| `TRAIN_BATCH_SIZE` | `2` | Micro-batch size per GPU during training. |

---

## 7. Execution Modes (One-Click & Modular)

### Mode A: One-Click End-to-End Run
Executes all 5 stages in sequence (Extract → Generate Q&A → Build Datasets → LoRA Train → Merge Standalone Model):

#### Windows PowerShell:
```powershell
cd d:\github\generate_ai_model\pdf-qa-finetune-pipeline
.\run_pipeline.ps1 -Stage all -MinQuestionsPerPage 20 -Workers 2
```

#### Linux / WSL / Git Bash:
```bash
cd d:/github/generate_ai_model/pdf-qa-finetune-pipeline
chmod +x run_pipeline.sh
./run_pipeline.sh all
```

---

### Mode B: Modular Stage Execution

#### Check Status
Displays total PDFs registered, extracted pages, chunks generated, and completed Q&A pairs:
```powershell
.\run_pipeline.ps1 -Stage status
```

#### Stage 1: Extraction & Deduplication
Scans PDFs, skips duplicate files, performs OCR on scanned pages, extracts diagrams, and saves page chunks to SQLite:
```powershell
.\run_pipeline.ps1 -Stage extract
```
> [!NOTE]
> Already extracted PDFs are skipped instantly. To force re-extraction from scratch, pass `--force`:
> `..\.venv\Scripts\python.exe pipeline.py extract --force`

#### Stage 2: Q&A Generation (≥ 20 Questions Per Page)
Queries LM Studio to produce at least 20 detailed chemistry questions and answers with canonical SMILES for each page:
```powershell
.\run_pipeline.ps1 -Stage generate-qa -MinQuestionsPerPage 20 -Workers 2
```

#### Stage 3: Dataset Export
Compiles database records into "One Big JSON per PDF" and the master combined JSONL:
```powershell
.\run_pipeline.ps1 -Stage build-dataset
```

#### Stage 4: Fine-Tuning
Launches 4-bit QLoRA fine-tuning via `ml-model-sandbox`:
```powershell
.\run_pipeline.ps1 -Stage train -Epochs 3 -BatchSize 2
```

#### Stage 5: Weight Merging
Merges LoRA adapter weights with base model weights to produce a standalone model:
```powershell
.\run_pipeline.ps1 -Stage merge
```

---

## 8. Dataset Output Formats

### 1. "One Big JSON per PDF"
Saved at: `data/output/per_pdf/{pdf_stem}_qa.json`
```json
{
  "pdf_filename": "sample_chemistry_volume1.pdf",
  "total_questions": 80,
  "pages_covered": [1, 2, 3, 4],
  "questions": [
    {
      "id": "sample_chemistry_volume1_q0001",
      "page": 1,
      "chunk_id": "sample_chemistry_volume1_chunk_0000",
      "question": "What is the structural basis for the absorption observed in alpha,beta-unsaturated ketones?",
      "answer": "The conjugation of the carbon-carbon double bond with the carbonyl pi system lowers the energy difference between HOMO and LUMO, causing a bathochromic shift in the absorption band.",
      "smiles": ["C=CC(=O)C"],
      "image": "images/sample_chemistry_volume1/page_0001_img_00.jpg"
    }
  ]
}
```

### 2. Consolidated Master JSONL (Fine-Tuning Dataset)
Saved at: `data/output/combined/dataset_combined.jsonl`
Formatted in OpenAI / Gemma instruction schema ready for immediate model training:
```json
{"messages": [{"role": "system", "content": "You are an expert chemist. Provide comprehensive answers with canonical SMILES strings and refer to diagrams when applicable."}, {"role": "user", "content": "Explain the principle of nuclear shielding in NMR."}, {"role": "assistant", "content": "Electrons surrounding a nucleus circulate in response to the applied magnetic field B0, generating an induced local field that opposes B0..."}]}
```

---

## 9. Fine-Tuning & Weight Merging

### Training Bridge ([trainer_bridge/sandbox_bridge.py](file:///d:/github/generate_ai_model/pdf-qa-finetune-pipeline/trainer_bridge/sandbox_bridge.py))
- Automatically invokes `train.py` from the root `ml-model-sandbox` repository.
- Uses **BitsAndBytes 4-bit quantization (QLoRA)** with target modules: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`.
- Output adapters are written to `ml-model-sandbox/output_adapters/`.

### Standalone Model Export
- Runs `merge_weights.py` to bake adapter matrices directly into the base model weights.
- The resulting model at `ml-model-sandbox/final_merged_model/` runs standalone in Ollama, LM Studio, vLLM, or PyTorch without requiring PEFT or adapter loading at runtime.

---

## 10. Database Schema & Crash Recovery

The pipeline state is stored in `data/pipeline_state.db` using SQLite with Write-Ahead Logging (`WAL`):

### Tables
1. **`pdf_files`**: Tracks discovery, file size, hash, extraction status (`PENDING`, `EXTRACTED`, `COMPLETED`), and total pages.
2. **`chunks`**: Stores page text, figure metadata, and Q&A generation state per page chunk.
3. **`qa_pairs`**: Durably saves each individual Q&A pair with SMILES codes and image paths upon generation.

### Instant Crash Recovery
If the pipeline is interrupted by a system restart, power outage, or `Ctrl+C`:
- Chunks already completed are marked `COMPLETED` in SQLite.
- Re-running `.\run_pipeline.ps1 -Stage generate-qa` immediately skips completed chunks and continues with the next pending chunk.
- **Zero tokens or compute time are ever repeated.**

---

## 11. Troubleshooting & FAQ

### Q1: What if a PDF shows "Successfully OCR'd 0 pages"?
- Check if the PDF has non-standard security restrictions.
- Ensure `winocr` is available:
  `python -c "import winocr; print('WINOCR available')"`
- If on non-Windows environments, install `rapidocr-onnxruntime`:
  `pip install rapidocr-onnxruntime`

### Q2: LM Studio returns "Connection Refused"?
- Ensure LM Studio is running.
- In the **Developer / Local Server** tab, click **Start Server**.
- Verify port `1234` is accessible:
  `Invoke-RestMethod http://localhost:1234/v1/models`

### Q3: How do I change the minimum questions per page?
Pass `-MinQuestionsPerPage <number>` to the PowerShell script:
```powershell
.\run_pipeline.ps1 -Stage generate-qa -MinQuestionsPerPage 25
```

### Q4: How do I re-extract a PDF that was previously processed?
Use the `--force` flag on the extractor:
```powershell
..\.venv\Scripts\python.exe pipeline.py extract --force
```

### Q5: Can I run this with Ollama instead of LM Studio?
Yes! Set the backend flag to `ollama`:
```powershell
..\.venv\Scripts\python.exe pipeline.py generate-qa --backend ollama --min_questions_per_page 20
```
Ensure Ollama is running (`ollama serve`) with your model pulled (e.g. `ollama run llama3.1:8b`).
