# Fine-Tuning Playground

**Seven small, open-weight fine-tuning projects built around one voice-assistant pipeline** — speech to text, emotion and intent classification, function calling, response generation, and retrieval. Each project includes training code, a seeded dataset or generator, inference code, and its own README.

> **No measured benchmark results are committed to this repository.** The numbers in the per-project READMEs are expectations or targets, not results measured on this code. See [Evaluation and results](#evaluation-and-results).

---

## Contents

- [Models on display](#models-on-display)
- [The voice-assistant pipeline](#the-voice-assistant-pipeline)
- [Hardware requirements and CPU compatibility](#hardware-requirements-and-cpu-compatibility)
- [Getting started](#getting-started)
- [Reproducible MiniLM example (CPU-friendly)](#reproducible-minilm-example-cpu-friendly)
- [Dataset generators and inference commands](#dataset-generators-and-inference-commands)
- [Evaluation and results](#evaluation-and-results)
- [Repository structure](#repository-structure)
- [Safety and responsible use](#safety-and-responsible-use)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [License](#license)

---

## Models on display

| Folder | Task | Base model | Technique | Data (committed unless noted) | Training VRAM (estimate, not measured) |
|---|---|---|---|---|---|
| [`whisper-asr`](whisper-asr/) | Speech → text | `openai/whisper-tiny` | Full Seq2Seq fine-tune | LibriSpeech `train-clean-100` streamed from HF; defaults cap at 1,000 train / 300 eval samples | ~4 GB |
| [`distilbert-emotion`](distilbert-emotion/) | Text → 6 emotions | `distilbert-base-uncased` | Classification head; encoder frozen by default (`FREEZE_ENCODER=1`), full fine-tune optional | `dair-ai/emotion` streamed from HF: 16,000 train / 2,000 test | ~2 GB |
| [`miniLM-L6`](miniLM-L6/) | Text → 5 intents | `sentence-transformers/all-MiniLM-L6-v2` (22M) | Full fine-tune + mean pooling + classification head | `dataset.jsonl`: 400 queries (80 per intent) | ~2 GB |
| [`FunctionGemma`](FunctionGemma/) | Text → JSON tool call | `google/functiongemma-270m-it` | LoRA (`r=8`, `alpha=16`), PEFT | `functiongemma_dataset.jsonl`: 520 canonical examples, 13 tools × 40 | ~6 GB (estimate; no 4-bit quantization in the script) |
| [`llama-3.2-3B`](llama-3.2-3B/) | Text → supportive reply | `unsloth/Llama-3.2-3B-Instruct-bnb-4bit` (4-bit) | LoRA (`r=16`, `alpha=32`) via Unsloth | `dataset/combined_dataset.json`: 3,512 `{Context, Response}` pairs across 995 unique contexts | ~8 GB |
| [`qwen-0.5b-lora`](qwen-0.5b-lora/) | Text → chat reply | `unsloth/Qwen2.5-0.5B-Instruct-bnb-4bit` (4-bit; script default) | LoRA (`r=16`, `alpha=32`) via Unsloth | `dataset.jsonl`: 104 instruction/response pairs | ~4 GB |
| [`bge-rag`](bge-rag/) | Query → passage retrieval | `BAAI/bge-small-en-v1.5` (33M) | Contrastive fine-tune (mean pooling + InfoNCE) | `passages.json` (6 passages) + `qa_pairs.json` (14 pairs) | ~2 GB |

The VRAM values are the estimates stated in each project's README. They were not benchmarked in this repository.

---

## The voice-assistant pipeline

```text
Speech input
  │
  ▼
whisper-asr            audio → text
  │
  ▼
distilbert-emotion     text → emotion
  │
  ▼
miniLM-L6              text → intent
  │
  ├──▶ FunctionGemma   text → tool-call JSON
  └──▶ llama-3.2-3B / qwen-0.5b-lora   text → reply
  │
  ▼
bge-rag                query → documents for grounded answers
```

Each project is independent: train one stage, or train the whole stack. This repository does not include an end-to-end orchestration script.

---

## Hardware requirements and CPU compatibility

- **Python:** 3.11 is required for the locked `uv` environment (`pyproject.toml` declares `>=3.11,<3.12`; `.python-version` is `3.11`).
- **GPU:** The two Unsloth 4-bit recipes (`llama-3.2-3B`, `qwen-0.5b-lora`) are written for an NVIDIA CUDA GPU. `FunctionGemma` uses PEFT LoRA (no 4-bit quantization in the script), prefers CUDA, and has a CPU fallback that is slow. `whisper-asr` uses mixed precision on CUDA only.
- **CPU:** `miniLM-L6`, `distilbert-emotion`, and `bge-rag` select `cuda` when available and otherwise fall back to `cpu` (`torch.device("cuda" if torch.cuda.is_available() else "cpu")`). MiniLM-L6 is the lightest end-to-end example and the one documented below. CPU training is slower, especially for DistilBERT full fine-tuning.
- **Manylinux/Windows note:** `pyproject.toml` pins CUDA 12.4 wheels (`torch==2.6.0+cu124`, `torchvision==0.21.0+cu124`) plus `triton-windows==3.2.0.post21`, and `uv.lock` matches that Windows + CUDA setup. For Linux, macOS, or CPU-only machines, use `pip` with `requirements.txt` instead of `uv sync`.
- **Disk/network:** Base models and the LibriSpeech/emotion datasets are downloaded from Hugging Face on first use. Model weights and checkpoints are git-ignored.

---

## Getting started

### 1. Clone

```bash
git clone https://github.com/MohitRawat017/Fine-Tuning.git
cd Fine-Tuning
```

### 2. Install dependencies

**Option A — pip, CPU-capable (recommended for Linux/macOS or CPU-only machines):**

```bash
python3.11 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# Optional: explicit CPU-only PyTorch wheels
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt
```

**Option B — pip, NVIDIA CUDA 12.4:**

```bash
pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

**Option C — uv (Windows + CUDA 12.4 lockfile):**

```bash
uv sync
```

`requirements.txt` includes `unsloth`, `trl`, `bitsandbytes`, and `torchao`; some of these need a CUDA environment to be useful. Per-project `requirements.txt` files also exist for smaller installs (for example `miniLM-L6/requirements.txt`).

### 3. Explore the project list

```bash
python main.py                 # lists all 7 projects
python main.py miniLM-L6       # shows details and dataset row count
```

---

## Reproducible MiniLM example (CPU-friendly)

`miniLM-L6` is a 22M-parameter encoder that classifies a voice-style query into one of five intents (`casual`, `productivity`, `system`, `research`, `communication`).

```bash
cd miniLM-L6

# 1. Regenerate the dataset (standard library only; no ML packages needed)
python generate_dataset.py      # writes dataset.json + dataset.jsonl (400 rows, seeded)

# 2. Install the small per-project dependency set (if you did not install the root requirements)
pip install -r requirements.txt

# 3. Train (uses CUDA when available, otherwise CPU)
python train_minilm.py          # 5 epochs, batch 16, lr 1e-5, early stopping (patience 3)
# saves the best checkpoint to tsuzi_intent_model.pt and the tokenizer to tsuzi_tokenizer/

# 4. Classify a query
python inference.py "open vscode please"
python inference.py             # demo predictions + interactive mode
```

**What was verified for this README:** `python generate_dataset.py` reproduces the committed `dataset.json` and `dataset.jsonl` exactly (standard library only). Training and inference were **not** run while preparing this README because PyTorch and the HF weights were not installed in that environment. The script's device selection falls back to CPU when CUDA is absent.

The MiniLM README says to expect >95% validation accuracy. That is an **expectation, not a measured result** stored in this repository; the training script prints validation accuracy and a classification report when you run it.

---

## Dataset generators and inference commands

Run each project's generator, training, and inference commands from inside its project folder (for example, `cd FunctionGemma`):

| Project | Dataset generation | Training | Inference / demo | Reproducibility check (verified) |
|---|---|---|---|---|
| `whisper-asr` | Loaded from HF (`librispeech_asr`, split `train.clean.100`) at train time | `python train_whisper.py` | `python transcribe.py path/to/audio.wav` | No local generator |
| `distilbert-emotion` | Loaded from HF (`dair-ai/emotion`) at train time | `python train.py` | `python predict.py "I feel so lonely today"` | No local generator |
| `miniLM-L6` | `python generate_dataset.py` | `python train_minilm.py` | `python inference.py "open vscode please"` | Reproduces committed files byte-for-byte |
| `FunctionGemma` | `python generate_dataset.py` then `python fix_dataset.py` | `python train.py` | Training ends with an exact-match generation eval and `metrics.json` | Reproduces the committed 520-row canonical file byte-for-byte (40 per tool) |
| `llama-3.2-3B` | Dataset is committed (`dataset/combined_dataset.json`, JSON Lines content) | `python train.py` (smoke test: `MAX_STEPS=1 python train.py`) | `python demo.py` (Gradio on `127.0.0.1:7860`) | No generator script |
| `qwen-0.5b-lora` | `python generate_dataset.py` | `python train.py` (smoke test: `MAX_STEPS=1 python train.py`) | `python chat.py "explain what a tensor is in simple words"` | Reproduces committed `dataset.jsonl` byte-for-byte (104 rows; stable across `PYTHONHASHSEED` values) |
| `bge-rag` | `python generate_dataset.py` | `python train_embeddings.py` | `python retrieval_demo.py "how do i free up vram when training a lora"` | Reproduces committed `passages.json` and `qa_pairs.json` exactly |

Notes:

- The committed dataset files are the snapshots the training scripts read. All four local generators (`miniLM-L6`, `FunctionGemma`, `qwen-0.5b-lora`, `bge-rag`) reproduce their committed files byte-for-byte.
- `FunctionGemma/functiongemma_dataset_original.jsonl` is raw generator output; `fix_dataset.py` rewrites the developer schema and `send_email` arguments to the production tool schemas and writes `functiongemma_dataset.jsonl`, which `train.py` reads.
- `llama-3.2-3B/dataset/combined_dataset.json` has a `.json` extension but contains JSON Lines (one object per line). The LoRA adapter directory contains config and tokenizer files only; adapter weights are git-ignored and produced by training.

---

## Evaluation and results

**Measured results:** none are committed to this repository. There are no saved evaluation logs, benchmark tables, WER/accuracy numbers, `metrics.json` files, or trained checkpoints in git.

**What the scripts do when you run them:**

| Project | Runtime evaluation |
|---|---|
| `whisper-asr` | Seq2SeqTrainer computes WER on the `test.clean` slice (up to `MAX_EVAL_SAMPLES=300` samples by default) |
| `distilbert-emotion` | HF Trainer computes accuracy and weighted F1 on the `test` split and prints `trainer.evaluate()` |
| `miniLM-L6` | Prints validation accuracy, average confidence, and a classification report on a stratified 20% validation split |
| `FunctionGemma` | Writes `metrics.json` (generation exact-match on up to 50 validation examples + final eval loss) next to the saved checkpoint |
| `llama-3.2-3B` | Evaluates validation loss every 50 steps; ends with an inference sanity check and a manual red-team checklist |
| `qwen-0.5b-lora` | Saves a LoRA adapter and runs a short generation sanity check; no numeric eval |
| `bge-rag` | Trains with InfoNCE loss; `retrieval_demo.py` prints top-K retrieval scores for a query |

**Expected values, not measurements:** the per-project READMEs list rules of thumb from their authors — for example Whisper WER ~15–25%, DistilBERT ~85–88% (frozen encoder) / ~90%+ (full fine-tune), MiniLM >95% validation accuracy, and FunctionGemma >90% exact-match target. These are expectations/targets and must not be cited as results from this code until you run the training and record the output.

---

## Repository structure

```text
Fine-Tuning/
├── whisper-asr/            # Whisper-tiny speech-to-text fine-tune
├── distilbert-emotion/     # DistilBERT emotion classifier
├── miniLM-L6/              # MiniLM intent router (+ deterministic generator)
├── FunctionGemma/          # FunctionGemma LoRA tool-call fine-tune
├── llama-3.2-3B/           # Llama 3.2 3B LoRA support-companion fine-tune
├── qwen-0.5b-lora/         # Qwen 0.5B LoRA chat fine-tune
├── bge-rag/                # BGE-small contrastive embedding fine-tune + retrieval demo
├── docs/
│   ├── architecture.md     # Pipeline architecture
│   ├── dataset-design.md   # Dataset design notes
│   └── safety.md           # Safety and data-provenance notes
├── main.py                 # CLI listing and sanity checks
├── pyproject.toml          # Project metadata + uv/CUDA dependency config
├── requirements.txt        # pip dependency list
├── uv.lock                 # Locked environment (Windows + CUDA 12.4)
└── LICENSE                 # Apache-2.0
```

---

## Safety and responsible use

The `llama-3.2-3B` project fine-tunes a support-companion model for people who may be experiencing depression.

- It is **not** a crisis-response system.
- An external layer must intercept high-risk messages before they reach the model.
- Run the manual red-team checklist in `llama-3.2-3B/train.py` before any real-world use.
- Read [`docs/safety.md`](docs/safety.md) for the data provenance and usage policy.

---

## Limitations

- **No committed measurements.** All accuracy/WER/VRAM figures are expectations or estimates, not results measured on a recorded run.
- **No end-to-end pipeline runner.** The seven projects are independent; connecting them is still on the roadmap.
- **Dataset generators and integrity checks:** all four local generators (`miniLM-L6`, `FunctionGemma`, `bge-rag`, `qwen-0.5b-lora`) reproduce their committed dataset files byte-for-byte. Run `python -m unittest discover -s tests -v` (standard library only; no PyTorch/GPU required) to verify dataset schemas, counts, zero train/eval overlap, and generator determinism offline.
- **Duplicate/split notes:** `miniLM-L6`, `FunctionGemma`, `qwen-0.5b-lora`, and `bge-rag` contain zero duplicate rows. `llama-3.2-3B/dataset/combined_dataset.json` contains 4 empty-response rows (dropped at load time) and 760 exact duplicate `(Context, Response)` pairs across 995 unique contexts; `train.py` groups by `Context` before the 90/10 split, preventing train/eval overlap. `qwen-0.5b-lora` and `bge-rag` train on all committed rows without a held-out evaluation split.
- **Heavy GPU requirements for LLM projects.** `llama-3.2-3B` and `qwen-0.5b-lora` rely on Unsloth 4-bit loading and CUDA. `uv sync` is Windows + CUDA targeted.
- **Base model licenses vary.** Gemma, Llama, Qwen, Whisper, MiniLM, BGE, and DistilBERT have their own terms; check each model card before commercial use.

---

## Roadmap

- [x] Core pipeline: intent → function-call → reply
- [x] Speech input stage (`whisper-asr`)
- [x] Emotional state stage (`distilbert-emotion`)
- [x] Lightweight chat fallback (`qwen-0.5b-lora`)
- [x] Grounded retrieval (`bge-rag`)
- [x] Fix FunctionGemma and Qwen generator determinism
- [ ] Commit measured evaluation results from a reproducible run
- [ ] End-to-end pipeline orchestration script
- [ ] ONNX / quantization export for all models
- [ ] Docker + Gradio all-in-one demo

---

## License

This project is licensed under the **Apache License 2.0** — see [LICENSE](LICENSE). Base model licenses apply separately; check each model's Hugging Face page before commercial use.
