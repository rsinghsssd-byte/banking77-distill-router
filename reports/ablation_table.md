### Master Ablation Table (Locked Test Split, n=3,080)

| System | Accuracy | Macro-F1 | Urgent Recall | ECE | p50 (ms) | p95 (ms) | QPS | Disk (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF (word+char) + LogReg | 90.88% | 90.88% | 90.21% | 0.0967 | 0.61 | 0.76 | 1583.2 | 10.59 |
| Teacher: `bert-base-uncased` | 91.79% | 91.80% | 91.04% | 0.1407 | 54.72 | 59.51 | 18.4 | 417.89 |
| Control Student: TinyBERT (Hard Labels) | 87.99% | 87.83% | 86.46% | 0.2199 | 3.97 | 4.97 | 248.2 | 54.84 |
| Distilled Student: TinyBERT (Distilled) | 91.07% | 91.09% | 89.58% | 0.1183 | 4.35 | 5.31 | 225.8 | 54.84 |

### Key Compression & Distillation Takeaways

- **Distillation Gain (vs Hard Control):** `+3.27 pp` Macro-F1
- **Teacher Retention (Distilled Student vs Teacher):** `99.23%` of teacher Macro-F1
- **Test Teacher-Student Top-1 Fidelity:** `94.81%`
- **CPU Latency Speedup vs Teacher (p50 / p95):** `12.58x` / `11.22x`
- **Disk Footprint Reduction vs Teacher:** `7.62x` smaller

### High-Urgency Financial Intent Recall Audit

| Urgent Intent | Support | TF-IDF | Teacher | Hard Student | Distill Student |
|---|---:|---:|---:|---:|---:|
| `compromised_card` | 40 | 92.5% | 82.5% | 80.0% | 80.0% |
| `lost_or_stolen_card` | 40 | 92.5% | 92.5% | 87.5% | 95.0% |
| `card_swallowed` | 40 | 87.5% | 85.0% | 77.5% | 85.0% |
| `card_not_working` | 40 | 90.0% | 95.0% | 90.0% | 92.5% |
| `card_payment_not_recognised` | 40 | 90.0% | 92.5% | 85.0% | 90.0% |
| `direct_debit_payment_not_recognised` | 40 | 85.0% | 87.5% | 80.0% | 87.5% |
| `cash_withdrawal_not_recognised` | 40 | 95.0% | 97.5% | 95.0% | 95.0% |
| `declined_card_payment` | 40 | 100.0% | 95.0% | 90.0% | 95.0% |
| `declined_cash_withdrawal` | 40 | 90.0% | 97.5% | 90.0% | 95.0% |
| `declined_transfer` | 40 | 80.0% | 75.0% | 70.0% | 70.0% |
| `terminate_account` | 40 | 100.0% | 100.0% | 100.0% | 100.0% |
| `unable_to_verify_identity` | 40 | 80.0% | 92.5% | 92.5% | 90.0% |

### Top Urgent-Intent Confusions (Distilled Student)

| True Intent | Predicted Intent | Count |
|---|---|---:|
| `card_swallowed` | `declined_cash_withdrawal` | 5 |
| `declined_transfer` | `declined_card_payment` | 4 |
| `declined_transfer` | `failed_transfer` | 3 |
| `card_payment_not_recognised` | `compromised_card` | 2 |
| `unable_to_verify_identity` | `why_verify_identity` | 2 |

### Generated Figures

- Token length EDA: `reports/token_length_distribution.png`
- Pareto frontier (Macro-F1 vs CPU latency): `reports/pareto_accuracy_vs_latency.png`
- Calibration reliability curves: `reports/calibration_reliability.png`
- High-urgency recall comparison: `reports/urgent_intents_recall.png`
