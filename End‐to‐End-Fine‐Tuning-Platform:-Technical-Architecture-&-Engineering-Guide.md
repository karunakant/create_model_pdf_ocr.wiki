This technical guide provides comprehensive documentation of the complete system architecture, scaling throughput, GPU memory optimization on **16 GB VRAM GPUs (NVIDIA RTX 5060 Ti)**, SQLite Write-Ahead Logging (WAL) state management, chemical SMILES validation mechanics, and LoRA/QLoRA mathematical foundations.

---

## 1. System Scaling & Throughput Analysis

### Volume Projections (80–90 Technical PDFs, ~500 Pages Each)
- **Total Pages**: $\sim 85 \times 500 = 42,500\text{ pages}$
- **Average Words per Page**: ~400 words (~2,000 characters)
- **Total Raw Text**: $\approx 17,000,000\text{ words}$ (~85 MB uncompressed text)
- **Target Chunk Size**: 1,800 characters (~360 words) with 200 characters overlap
- **Estimated Chunks**: $\approx 25,000\text{ to }30,000\text{ chunks}$
- **Target Q&A Yield**: 2 pairs per chunk $\approx \mathbf{50,000\text{ to }60,000\text{ high-yield Q\&A pairs}}$

### Processing Throughput on NVIDIA RTX 5060 Ti 16GB
| Pipeline Stage | Engine / Method | Throughput | Total Estimated Duration |
| :--- | :--- | :--- | :--- |
| **PDF Text & Diagram Extraction** | C-accelerated PyMuPDF / pypdf streaming | ~250 pages/sec | **~3 to 5 minutes** |
| **Chemistry Q&A Generation** | Local LM Studio (Gemma-4-12b / 4-bit) | ~15-20 sec / chunk (2 workers) | **Resumable background execution** |
| **Dataset Building** | SQLite to JSON / JSONL | ~10,000 pairs / sec | **< 10 seconds** |
| **QLoRA Fine-Tuning** | SFTTrainer (4-bit NF4, batch 2, accum 4) | ~15-20 samples / sec | **~2.5 hours** (3 epochs, 50k samples) |
| **Adapter Merging** | PEFT `merge_and_unload()` | In-memory 16-bit | **~2 minutes** |
| **GGUF Quantization** | llama.cpp converter | Native C++ | **~3 minutes** |

---

## 2. GPU Optimization Guide (NVIDIA RTX 5060 Ti 16GB)

### VRAM Allocation Breakdown
When fine-tuning a 12B/E4B architecture model with 4-bit NormalFloat (NF4) quantization at a maximum sequence length of `1024` tokens:

| Component | VRAM Footprint | Description |
| :--- | :--- | :--- |
| **Base Model Weights (4-bit NF4)** | ~5.5 GB | Frozen base model parameters stored in 4-bit NormalFloat precision. |
| **LoRA Adapter Weights ($r=16$)** | ~0.02 GB | Trainable adapter parameters attached to attention & MLP projections. |
| **Optimizer States & Gradients** | ~0.15 GB | 32-bit Paged AdamW optimizer states for LoRA parameters. |
| **Activation Memory (`batch_size 2`, `accum 4`)** | ~4.5 GB | Forward/backward activation tensors with gradient checkpointing. |
| **Total VRAM Peak** | **~10.2 GB** | Fits comfortably within **16 GB VRAM**, leaving ~5.8 GB headroom. |

### Recommended Hyperparameters (`config.py`)
| Parameter | Value | Rationale |
| :--- | :--- | :--- |
| `model_name` | `google/gemma-4-12B-it` | Target instruction-tuned base model. |
| `epochs` | `3` | Optimal balance: complete concept absorption without overfitting. |
| `batch_size` | `2` | Guarantees safe VRAM margins across long context sequences. |
| `grad_accum` | `4` | Effective global batch size = $2 \times 4 = \mathbf{8}$. |
| `lr` | `2e-4` (`0.0002`) | Standard QLoRA learning rate with cosine decay schedule. |
| `lora_r` | `16` | Rank dimension for adapter matrices (rank-16 provides high expressive capacity). |
| `lora_alpha` | `32` | Scaling factor ($\alpha / r = 2.0$). |

---

## 3. SQLite WAL Checkpoint Database Schema

The pipeline uses an SQLite database (`data/pipeline_state.db`) in **Write-Ahead Logging (WAL)** mode for high-concurrency writes and instantaneous crash recovery:

```sql
-- 1. Track status and deduplication of each source PDF
CREATE TABLE pdf_files (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT UNIQUE NOT NULL,
    filepath TEXT NOT NULL,
    file_size INTEGER,
    file_hash TEXT,
    total_pages INTEGER DEFAULT 0,
    status TEXT DEFAULT 'PENDING', -- PENDING, EXTRACTED, PROCESSING, COMPLETED, ERROR
    extracted_at TIMESTAMP,
    completed_at TIMESTAMP,
    error_message TEXT
);

-- 2. Track every semantic chunk independently
CREATE TABLE chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chunk_id TEXT UNIQUE NOT NULL,
    pdf_filename TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    page_start INTEGER NOT NULL,
    page_end INTEGER NOT NULL,
    char_count INTEGER NOT NULL,
    chunk_text TEXT NOT NULL,
    images TEXT DEFAULT '[]', -- JSON array of cropped diagram paths
    status TEXT DEFAULT 'PENDING', -- PENDING, IN_PROGRESS, COMPLETED, FAILED
    retries INTEGER DEFAULT 0,
    error_message TEXT,
    FOREIGN KEY (pdf_filename) REFERENCES pdf_files (filename) ON DELETE CASCADE
);

-- 3. Store extracted Q&A pairs with chemical metadata
CREATE TABLE qa_pairs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chunk_id TEXT NOT NULL,
    pdf_filename TEXT NOT NULL,
    page_start INTEGER,
    page_end INTEGER,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    smiles TEXT, -- JSON array of canonical SMILES strings
    image_path TEXT, -- Associated diagram/spectrum path
    quality_score REAL DEFAULT 1.0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (chunk_id) REFERENCES chunks (chunk_id) ON DELETE CASCADE
);
```

---

## 4. Chemistry & SMILES Verification Mechanics

The `ChemistryValidator` module (`qa_generator/chem_validator.py`) enforces strict chemical representation standards:

1. **RDKit Integration**:
   - When RDKit is present, every SMILES string is validated via `Chem.MolFromSmiles(s)` and canonicalized via `Chem.MolToSmiles(mol)`.
2. **Pure-Python Structural Fallback**:
   - Balanced parenthesis check for molecular branches `(`, `)`.
   - Balanced square bracket check for formal charges and isotopes `[`, `]`.
   - Organic subset verification: `B, C, N, O, P, S, F, Cl, Br, I` and aromatic `b, c, n, o, p, s`.
   - Valid bond characters: `- = # : / \\ .`
   - Numeric ring closure validation.
3. **Automated Extraction**:
   - Scans generated question and answer texts for backticked strings (e.g. `` `CCN(CC)C(=O)c1cccc(C)c1` ``) and populates the structured `"smiles"` JSON field automatically.

---

## 5. Tokenization & ResponseOnlyCollator Prompt Masking

Gemma 4 utilizes native turn tokens:
- **Start-of-Turn (`sot_token`)**: `<|turn>` (Token ID `105`)
- **End-of-Turn (`eot_token`)**: `<turn|>` (Token ID `106`)

### Loss Masking Formula
To prevent the model from learning to predict user questions or system prompts, standard SFT applies a loss mask (label `-100`):

$$\mathcal{L}_{SFT} = -\frac{1}{N_{resp}} \sum_{i \in \text{Response}} \log P(x_i \mid x_{<i})$$

Tokens corresponding to `<|turn>system ... <turn|>` and `<|turn>user ... <turn|>` are masked with `label = -100`. Only the `<|turn>model ... <turn|>` tokens contribute to the backward gradient.

---

## 6. LoRA Parameter-Efficient Adaptation Mathematics

During fine-tuning, the frozen base model weight matrix $W_0 \in \mathbb{R}^{d \times k}$ is augmented with low-rank decomposition matrices $A \in \mathbb{R}^{r \times k}$ and $B \in \mathbb{R}^{d \times r}$ ($r \ll \min(d, k)$):

$$h = W_0 x + \frac{\alpha}{r} (B A) x$$

- **Initialization**: $A \sim \mathcal{N}(0, \sigma^2)$ and $B = 0$, ensuring $\Delta W = B A = 0$ at training step 0.
- **Target Modules**: Applied to all linear projections in the Transformer architecture:
  - Attention: `q_proj`, `k_proj`, `v_proj`, `o_proj`
  - Feed-Forward / MLP: `gate_proj`, `up_proj`, `down_proj`
- **In-Memory Merging**: Upon completion of training, `merge_weights.py` computes $W_{merged} = W_0 + \frac{\alpha}{r} (B A)$ and writes standalone Hugging Face / GGUF checkpoints with **zero inference latency overhead**.


---

## Model 2: Unsupervised Training (Raw PDF Text)

To train a second model directly on the raw extracted PDF chunks (`pipeline_state.db`) via continued pretraining:

```powershell
# 1. Train unsupervised LoRA adapters (auto-prepares data/processed_unsupervised_dataset/)
.\.venv\Scripts\python.exe train.py --unsupervised

# 2. Merge into a standalone model
.\.venv\Scripts\python.exe merge_weights.py --adapter_path .\output_adapters_unsupervised\final_adapter --output_dir .\final_merged_model_unsupervised

# 3. Export to GGUF (optional)
.\.venv\Scripts\python.exe .\tools\llama.cpp\convert_hf_to_gguf.py .\final_merged_model_unsupervised --outfile .\final_merged_model_unsupervised\model-f16.gguf --outtype f16
```

## Combining Model 1 (Q&A) and Model 2 (Unsupervised)

- **Sequential Training (Recommended):** Train and merge Model 2 first (`final_merged_model_unsupervised/`), then train Model 1 on top of it (`python train.py --model_name .\final_merged_model_unsupervised`).
- **Adapter Merging:** Blend `output_adapters\final_adapter` and `output_adapters_unsupervised\final_adapter` on the same base model using PEFT's `add_weighted_adapter` (`linear`, `ties`, or `dare_ties`).
