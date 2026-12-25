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
