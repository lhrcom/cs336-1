# CS336 Assignment 1: Transformer Language Model from Scratch

A from-scratch PyTorch implementation of a byte-level BPE tokenizer and a decoder-only Transformer language model (Pre-Norm with RMSNorm, SwiGLU, and RoPE), trained and evaluated on TinyStories following Stanford CS336 Assignment 1.

---

## Highlights & Implementation

- **Tokenizer (`cs336_basics/tokenization.py`)**: Byte-level BPE training, encoding, and decoding with special token handling (`<|endoftext|>`).
- **Model Architecture (`cs336_basics/model/model_component.py`)**:
  - Custom `Linear` and `Embedding` layers with truncated normal initialization
  - Pre-Norm Transformer blocks using `RMSNorm`
  - `SwiGLU` position-wise feed-forward network
  - Rotary Positional Embeddings (`RoPE`) and causal multi-head self-attention
- **Training Pipeline (`cs336_basics/model/train.py`)**:
  - Custom `AdamW` optimizer, cosine learning rate schedule with linear warmup, global L2 gradient clipping, and numerically stable cross-entropy loss
  - Memory-mapped NumPy data loading (`mmap_mode="r"`), `torch.compile` with TF32 matmul precision, atomic resumable checkpointing, and structured JSONL experiment logging
- **Inference & Visualization**: Top-$p$ (nucleus) and temperature sampling (`cs336_basics/model/decode.py`), plus automated loss curve plotting (`cs336_basics/model/plot_curves.py`).

---

## Training Configuration

The baseline run (`lr0.0003_bs128_ctx256_1219-052047`) was trained on TinyStories using the following architecture, optimization, and hardware configuration (from [`config.json`](./results%20and%20loss%20figure/config.json) and [`meta.json`](./results%20and%20loss%20figure/meta.json)):

### Model & Dataset

| Parameter | Value |
| :--- | :--- |
| Dataset | TinyStories (`tinystories_train.npy` / `tinystories_valid.npy`) |
| Vocabulary Size (`vocab_size`) | `10,000` (Byte-level BPE) |
| Context Length (`context_length`) | `256` |
| Model Dimension (`d_model`) | `512` |
| Feed-Forward Dimension (`d_ff`) | `1,344` (SwiGLU) |
| Transformer Layers (`num_layers`) | `4` |
| Attention Heads (`num_heads`) | `16` (`d_k = 32`) |
| RoPE Base Frequency (`theta`) | `10,000.0` |
| Total Parameters | `22,696,448` (`17,576,448` non-embedding) |

### Optimization & Schedule

| Parameter | Value |
| :--- | :--- |
| Optimizer | AdamW (`beta1 = 0.9`, `beta2 = 0.95`, `weight_decay = 0.1`) |
| Max Learning Rate | `3e-4` |
| Min Learning Rate | `3e-5` (Cosine decay) |
| Warmup Steps (`warmup_iters`) | `1,000` |
| Gradient Clipping (`max_l2_norm`) | `1.0` |
| Batch Size (`batch_size`) | `128` (`32,768` tokens/step) |
| Total Iterations (`max_iters`) | `10,000` |
| Total Tokens Trained | `327,680,000` |
| Random Seed | `337` |
| Log / Eval Interval | Every `100` / `1,000` steps (`4,096` fixed eval windows, `eval_batch_size = 256`) |

### Hardware & Precision

| Parameter | Value |
| :--- | :--- |
| GPU | 1 × NVIDIA L4 (`22.03 GB` VRAM) |
| Software Stack | PyTorch `2.11.0+cu130`, CUDA `13.0`, Triton `3.6.0` |
| Precision | `float32` weights with `torch.set_float32_matmul_precision("high")` (`TF32`) |
| Compiler | `torch.compile` enabled |
| Compute per Step | `3.66 TFLOPs` (`3,660,922,748,928` FLOPs) |

---

## Training Performance & Final Results

Summary metrics recorded from [`train.log`](./results%20and%20loss%20figure/train.log) across the full 10,000-step run:

| Metric | Value | Notes |
| :--- | :--- | :--- |
| **Peak GPU Memory (Allocated)** | **`13,533 MB`** (~13.22 GiB) | Max CUDA memory allocated during training |
| **Peak GPU Memory (Reserved)** | **`18,740 MB`** (~18.30 GiB) | Max CUDA memory reserved out of 22.03 GB VRAM |
| **Time per Training Step** | **`473.5 ms/step`** | Steady-state average (range `468.0–476.0 ms/step`, excluding `torch.compile` warmup) |
| **Token Processing Speed** | **`69,196 tokens/s`** | Steady-state throughput (`32,768` tokens/step ÷ `0.4735 s`) |
| **Total Wall-Clock Time** | **`4,787.0 s`** (~79.8 min) | Excludes periodic validation evaluation time |
| **Final Train Loss (Step 9,999)** | **`1.5127`** | Last logged training mini-batch |
| **Final Val Loss (Subset, Step 9,999)** | **`1.5256`** | 4,096 fixed validation windows (~1.05M tokens) |
| **Final Full Validation Loss (Step 10,000)** | **`1.5229`** | Full validation set (`5,465,856` tokens), perplexity ≈ `4.59` |

---

## Loss Curve

Training and validation loss versus gradient steps (left) and wall-clock time in minutes (right). Solid dark lines show periodic validation loss; faint lines show training loss.

![Training and Validation Loss Curve](./results%20and%20loss%20figure/lr0.0003_bs128_ctx256_1219-052047.png)

---

## Sample Generations

Generated from the final step-10,000 checkpoint (`final_val_loss = 1.5229`) with the 10k TinyStories BPE tokenizer. Full outputs are saved in [`generated_text.txt`](./results%20and%20loss%20figure/generated_text.txt).

> **Prompt**: `"Once upon a time"` (`temperature = 0.8`, `top_p = 0.9`, `max_new_tokens = 256`)
>
> Once upon a time, there was a small dog named Spot. Spot loved to play with his friends in the park. One day, he found a big, red ball. Spot was very happy and wanted to show his friends his new ball.
> Spot took the big, red ball to his friend, Cat. Cat said, "Let's play with the ball!" They played with the ball all day long. They had so much fun. Spot was very happy that he found the ball.
> But then, something unexpected happened. The big, red ball started to roll very fast. Spot and Cat were scared. They did not know what to do. Then, a little girl came out of the ball. She had a big surprise for them. The little girl, Cat, and Cat all laughed and played with the big, red ball.

---

## Project Structure

```text
cs336-1/
├── cs336_basics/
│   ├── tokenization.py          # Byte-level BPE training, encoding, and decoding
│   ├── bpe_io.py                # Vocabulary and merge serialization
│   ├── encode_dataset.py        # Pre-encode text corpora into .npy token arrays
│   ├── paths.py                 # Project/data/runs path resolution
│   └── model/
│       ├── model_component.py   # Linear, Embedding, RMSNorm, SwiGLU, RoPE, Attention, Transformer LM
│       ├── config.py            # Dataclass Config & CLI argument parsing
│       ├── train.py             # Training loop, evaluation, checkpointing, and profiling
│       ├── optim_adamw.py       # Custom AdamW optimizer
│       ├── lr_schedule.py       # Cosine LR schedule with linear warmup
│       ├── grad_clipping.py     # Global L2 gradient norm clipping
│       ├── loss_func.py         # Cross-entropy loss
│       ├── loaddata.py          # Memory-mapped batch sampling
│       ├── checkpoint.py        # Resumable checkpoint save/load
│       ├── decode.py            # Autoregressive decoding (temperature & top-p)
│       ├── experiment_log.py    # JSONL metrics and hardware metadata logger
│       └── plot_curves.py       # Loss curve plotting and run comparison
├── results and loss figure/     # Saved config, metadata, train log, loss plot, and samples
├── tests/                       # CS336 unit test suite and adapters
├── experiment_log.md            # Experiment tracking notes
└── pyproject.toml               # uv project and dependency specification
```

---

## Getting Started

### 1. Environment Setup

This project uses [`uv`](https://github.com/astral-sh/uv) for dependency management (Python 3.12–3.13):

```bash
uv sync
```

### 2. Run Unit Tests

```bash
uv run pytest
```

### 3. Download Data

Download TinyStories and the OpenWebText subsample into `data/`:

```bash
mkdir -p data && cd data

wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt

wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_train.txt.gz
gunzip owt_train.txt.gz
wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_valid.txt.gz
gunzip owt_valid.txt.gz

cd ..
```

### 4. Train, Plot, and Generate

```bash
# Train the model on TinyStories
uv run python -m cs336_basics.model.train \
    --max_learning_rate 3e-4 \
    --min_learning_rate 3e-5 \
    --warmup_iters 1000 \
    --batch_size 128 \
    --max_iters 10000 \
    --log_interval 100 \
    --eval_interval 1000

# Plot training and validation loss curves
uv run --with matplotlib python -m cs336_basics.model.plot_curves \
    runs/<run_name> \
    --label_keys max_learning_rate \
    --train \
    --out figures/<name>.png

# Generate text from a checkpoint
uv run python -m cs336_basics.model.decode \
    --ckpt runs/<run_name>/model.pt \
    --prompt "Once upon a time"
```

---

## Reference

- Assignment handout: [`cs336_assignment1_basics.pdf`](./cs336_assignment1_basics.pdf)
