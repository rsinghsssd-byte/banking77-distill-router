"""Minimal light-mode Streamlit web app for the distilled Banking77 TinyBERT router."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
import torch
import yaml
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEFAULT_MODEL_ID = "rajveer-s/banking77-tinybert-distilled"
LOCAL_MODEL_DIR = Path("artifacts/models/student_distill")
CONFIG_PATH = Path("configs/base.yaml")
SUMMARY_PATH = Path("reports/ablation_summary.json")

EXAMPLES = [
    ("Stolen card", "Someone stole my card and made unauthorized charges!"),
    ("ATM swallowed card", "The ATM swallowed my card and wouldn't give it back"),
    ("Declined transfer", "Why was my bank transfer declined?"),
    ("Verify identity", "The app keeps failing to verify my identity"),
    ("Card arrival", "When will my new card arrive in the mail?"),
    ("Exchange rate", "What exchange rate do you use for foreign payments?"),
]

st.set_page_config(page_title="Banking77 Intent Router", layout="centered")

st.markdown(
    """
    <style>
      .block-container { max-width: 760px; padding-top: 2.2rem; padding-bottom: 3rem; }
      div.stButton > button { border-radius: 6px; font-size: 0.84rem; }
      .tag-urgent {
        display: inline-block; padding: 3px 9px; border-radius: 4px;
        font-size: 0.76rem; font-weight: 600;
        background: #fef2f2; color: #991b1b; border: 1px solid #fecaca;
      }
      .tag-standard {
        display: inline-block; padding: 3px 9px; border-radius: 4px;
        font-size: 0.76rem; font-weight: 600;
        background: #f0fdf4; color: #166534; border: 1px solid #bbf7d0;
      }
      .intent-title { font-size: 1.25rem; font-weight: 600; color: #111827; margin: 0; }
      .intent-code {
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.8rem; color: #4b5563; margin-top: 2px;
      }
      .meta-line { font-size: 0.85rem; color: #6b7280; margin: 8px 0 14px; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits.astype(np.float32)
    shifted = shifted - np.max(shifted, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _load_config_settings() -> tuple[int, set[str]]:
    max_length = 64
    urgent_intents: set[str] = set()
    if CONFIG_PATH.exists():
        cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
        max_length = int(cfg.get("dataset", {}).get("max_length", 64))
        urgent_intents = set(cfg.get("urgent_intents", []))
    return max_length, urgent_intents


@st.cache_resource(show_spinner="Loading distilled TinyBERT model...")
def load_router() -> tuple[Any, Any, dict[int, str], int, set[str]]:
    source = os.getenv("HF_MODEL_ID") or (
        str(LOCAL_MODEL_DIR) if LOCAL_MODEL_DIR.exists() else DEFAULT_MODEL_ID
    )
    torch.set_num_threads(min(4, os.cpu_count() or 2))
    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForSequenceClassification.from_pretrained(source).to("cpu").eval()
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    max_length, urgent_intents = _load_config_settings()
    return model, tokenizer, id2label, max_length, urgent_intents


def predict(text: str, top_k: int = 5) -> dict[str, Any]:
    model, tokenizer, id2label, max_length, urgent_intents = load_router()
    t0 = time.perf_counter()
    with torch.inference_mode():
        enc = tokenizer(text, truncation=True, max_length=max_length, return_tensors="pt")
        logits = (
            model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
            .logits.to(dtype=torch.float32)
            .numpy()[0]
        )
    probs = _softmax(logits)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    top_idx = np.argsort(probs)[::-1][:top_k]
    top_items = [{"intent": id2label[int(i)], "confidence": float(probs[i])} for i in top_idx]
    best = top_items[0]
    return {
        "intent": best["intent"],
        "confidence": best["confidence"],
        "is_urgent": best["intent"] in urgent_intents,
        "top_k": top_items,
        "latency_ms": latency_ms,
    }


def _humanize(label: str) -> str:
    return label.replace("_", " ").title()


def main() -> None:
    st.title("Banking77 Intent Router")
    st.caption(
        "Distilled TinyBERT (14.4M) · 77 banking intents · "
        "[Model on Hugging Face](https://huggingface.co/rajveer-s/banking77-tinybert-distilled) · "
        "[GitHub](https://github.com/rsinghsssd-byte/banking77-distill-router)"
    )

    if "message" not in st.session_state:
        st.session_state["message"] = ""

    with st.container(border=True):
        st.markdown("**Support Message**")
        text = st.text_area(
            "Support Message",
            key="message",
            height=96,
            placeholder="Type a customer message, e.g. Someone stole my card",
            label_visibility="collapsed",
        )
        cols = st.columns(3)
        for idx, (label, sample) in enumerate(EXAMPLES):
            if cols[idx % 3].button(label, use_container_width=True):
                st.session_state["message"] = sample
                st.rerun()

        submitted = st.button("Classify", type="primary")

    query = text.strip()
    if submitted and not query:
        st.warning("Please enter a support message.")
    elif query:
        result = predict(query, top_k=5)
        with st.container(border=True):
            left, right = st.columns([4, 1])
            with left:
                st.markdown(
                    f'<p class="intent-title">{_humanize(result["intent"])}</p>'
                    f'<p class="intent-code">{result["intent"]}</p>',
                    unsafe_allow_html=True,
                )
            with right:
                badge_cls = "tag-urgent" if result["is_urgent"] else "tag-standard"
                badge_txt = "Urgent" if result["is_urgent"] else "Standard"
                st.markdown(
                    f'<div style="text-align:right;margin-top:4px">'
                    f'<span class="{badge_cls}">{badge_txt}</span></div>',
                    unsafe_allow_html=True,
                )

            st.markdown(
                f'<p class="meta-line">Confidence: '
                f"<strong>{result['confidence'] * 100:.1f}%</strong> · "
                f"CPU Latency: <strong>{result['latency_ms']:.2f} ms</strong></p>",
                unsafe_allow_html=True,
            )

            for item in result["top_k"]:
                row_l, row_m, row_r = st.columns([2.2, 3.0, 0.8])
                row_l.markdown(f"`{item['intent']}`")
                row_m.progress(float(min(max(item["confidence"], 0.0), 1.0)))
                row_r.markdown(f"{item['confidence'] * 100:.1f}%")

    if SUMMARY_PATH.exists():
        summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
        models = summary["models"]
        order = [
            ("tfidf_logreg", "TF-IDF + LogReg"),
            ("teacher_bert", "BERT-base (Teacher)"),
            ("student_hard", "TinyBERT (Hard Labels)"),
            ("student_distill", "TinyBERT (Distilled)"),
        ]
        table_rows = [
            {
                "Model": name,
                "Macro-F1": f"{models[k]['macro_f1'] * 100:.2f}%",
                "Urgent Recall": f"{models[k]['urgent_audit']['urgent_macro_recall'] * 100:.2f}%",
                "ECE": f"{models[k]['calibration']['ece']:.4f}",
                "p50 (ms)": f"{models[k]['latency_ms']['p50_ms']:.2f}",
                "Size (MB)": f"{models[k]['disk_size_mb']:.1f}",
            }
            for k, name in order
            if k in models
        ]
        with st.container(border=True):
            st.markdown("**Locked Test Set Results (n = 3,080)**")
            st.dataframe(table_rows, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
