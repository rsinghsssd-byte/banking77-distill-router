# Banking77 Intent Router — Two-Stage Knowledge Distillation & INT8 ONNX Serving

A reproducible NLP compression and CPU-serving repository that routes cardmember support messages across **77 fine-grained banking intents** (`PolyAI/banking77`) with Transformer-level accuracy at low single-query CPU latency and minimal disk footprint.

## Architecture Overview

```text
Stage 0 (src/data.py)      PolyAI/banking77 -> EDA -> Stratified 85/15 split (train_inner/val) + locked test (3,080)
Stage 1 (src/baseline.py)  TF-IDF (word 1-2 + char_wb 3-5) + LogisticRegression (non-neural floor)
Stage 2 (src/teacher.py)   Fine-tune bert-base-uncased (~110M) -> save best -> cache aligned FP32 logits (.npy)
                           [Process exits; Teacher fully freed from unified memory]
Stage 3 (src/student.py)   Train TinyBERT_General_4L_312D (~14.5M) in isolated process:
                             --mode hard    (cross-entropy control)
                             --mode distill (CE + T^2 * KL offline logit distillation)
Stage 4 (src/export_onnx)  Export FP32 ONNX (teacher & student) -> quant_pre_process -> dynamic INT8 ONNX
Stage 5 (src/evaluate.py)  Locked test ablation, high-urgency recall audit, ECE calibration, plots
Serving (app/serve.py)     Minimal FastAPI app loading ONLY INT8 ONNX student + tokenizer (no PyTorch)
```

## Hardware & Memory Discipline

Designed specifically for **Apple M1 MacBook Air (8 GB unified memory, 256 GB SSD, fanless)**:
- Strict two-stage offline distillation: Teacher and Student are **never** loaded in memory simultaneously.
- `PYTORCH_ENABLE_MPS_FALLBACK=1` with automatic `mps -> cuda -> cpu` selection.
- Strict `torch.float32` computation for softmax, `log_softmax`, and `F.kl_div` (no `float64` on MPS).
- Dynamic batch padding up to verified `max_length` (64 tokens unless EDA `p99 > 64`).
- Single best checkpoint overwriting (`save_total_limit=1` behavior) and cleanup of intermediate ONNX prep files.

## Quickstart & End-to-End Commands

```bash
# 1. Create Python 3.12 virtualenv and install dependencies
/opt/homebrew/bin/python3.12 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -e ".[dev]"

# 2. Run pipeline stages (each in its own isolated process)
.venv/bin/python -m src.data --config configs/base.yaml
.venv/bin/python -m src.baseline --config configs/base.yaml
.venv/bin/python -m src.teacher --config configs/base.yaml
.venv/bin/python -m src.student --config configs/base.yaml --mode hard
.venv/bin/python -m src.student --config configs/base.yaml --mode distill
.venv/bin/python -m src.export_onnx --config configs/base.yaml
.venv/bin/python -m src.evaluate --config configs/base.yaml

# 3. Run tests & linter
.venv/bin/pytest
.venv/bin/ruff check src app tests

# 4. Launch the lightweight CPU FastAPI service (no PyTorch imported)
.venv/bin/uvicorn app.serve:app --host 127.0.0.1 --port 8000
```

Example request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "I lost my card and need to freeze it immediately", "top_k": 3}'
```

## Results

<!-- RESULTS_START -->

### Master Ablation Table (Locked Test Split, n=3,080)

| System | Accuracy | Macro-F1 | Urgent Recall | ECE | p50 (ms) | p95 (ms) | QPS | Disk (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF (word+char) + LogReg | 90.88% | 90.88% | 90.21% | 0.0967 | 0.63 | 0.77 | 1534.6 | 10.59 |
| Teacher: `bert-base-uncased` (FP32 ONNX) | 91.79% | 91.80% | 91.04% | 0.1407 | 15.03 | 25.81 | 62.0 | 418.19 |
| Control Student: TinyBERT Hard (PyTorch CPU) | 87.99% | 87.83% | 86.46% | 0.2199 | 5.07 | 6.30 | 194.9 | 54.84 |
| Distilled Student: TinyBERT (FP32 ONNX) | 91.07% | 91.09% | 89.58% | 0.1183 | 1.32 | 2.15 | 706.9 | 54.96 |
| Distilled Student: TinyBERT (INT8 ONNX) | 89.74% | 89.75% | 89.38% | 0.1393 | 0.66 | 1.20 | 1346.2 | 13.92 |

### Key Compression & Distillation Takeaways

- **Distillation Gain (FP32 vs Hard Control):** `+3.27 pp` Macro-F1
- **Teacher Retention (INT8 ONNX vs Teacher):** `97.77%` of teacher Macro-F1
- **Quantization Delta (INT8 vs FP32 Student):** `-1.34 pp` Macro-F1
- **Test Teacher-Student Top-1 Fidelity (INT8):** `92.66%`
- **CPU Latency Speedup vs Teacher (p50 / p95):** `22.75x` / `21.47x`
- **Disk Footprint Reduction vs Teacher:** `30.05x` smaller

### High-Urgency Financial Intent Recall Audit

| Urgent Intent | Support | TF-IDF | Teacher | Hard Student | Distill INT8 |
|---|---:|---:|---:|---:|---:|
| `compromised_card` | 40 | 92.5% | 82.5% | 80.0% | 85.0% |
| `lost_or_stolen_card` | 40 | 92.5% | 92.5% | 87.5% | 87.5% |
| `card_swallowed` | 40 | 87.5% | 85.0% | 77.5% | 87.5% |
| `card_not_working` | 40 | 90.0% | 95.0% | 90.0% | 95.0% |
| `card_payment_not_recognised` | 40 | 90.0% | 92.5% | 85.0% | 92.5% |
| `direct_debit_payment_not_recognised` | 40 | 85.0% | 87.5% | 80.0% | 87.5% |
| `cash_withdrawal_not_recognised` | 40 | 95.0% | 97.5% | 95.0% | 95.0% |
| `declined_card_payment` | 40 | 100.0% | 95.0% | 90.0% | 85.0% |
| `declined_cash_withdrawal` | 40 | 90.0% | 97.5% | 90.0% | 95.0% |
| `declined_transfer` | 40 | 80.0% | 75.0% | 70.0% | 72.5% |
| `terminate_account` | 40 | 100.0% | 100.0% | 100.0% | 100.0% |
| `unable_to_verify_identity` | 40 | 80.0% | 92.5% | 92.5% | 90.0% |

### Top Urgent-Intent Confusions (Distilled INT8 Student)

| True Intent | Predicted Intent | Count |
|---|---|---:|
| `compromised_card` | `lost_or_stolen_card` | 3 |
| `declined_transfer` | `declined_card_payment` | 3 |
| `declined_card_payment` | `card_not_working` | 3 |
| `card_swallowed` | `lost_or_stolen_card` | 3 |
| `lost_or_stolen_card` | `card_arrival` | 2 |

### Generated Figures

- Token length EDA: `reports/token_length_distribution.png`
- Pareto frontier (Macro-F1 vs CPU latency): `reports/pareto_accuracy_vs_latency.png`
- Calibration reliability curves: `reports/calibration_reliability.png`
- High-urgency recall comparison: `reports/urgent_intents_recall.png`

<!-- RESULTS_END -->
