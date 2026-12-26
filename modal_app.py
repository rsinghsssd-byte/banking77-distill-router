"""Modal serverless deployment for the Banking77 distilled TinyBERT FastAPI backend."""

from __future__ import annotations

import modal

HF_MODEL_ID = "rajveer-s/banking77-tinybert-distilled"
MODEL_DIR = "/app/model"


def download_model() -> None:
    """Bake the Hugging Face model weights into the container image at build time."""
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=HF_MODEL_ID, local_dir=MODEL_DIR)


image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch>=2.6.0", extra_index_url="https://download.pytorch.org/whl/cpu")
    .pip_install(
        "fastapi[standard]>=0.115.0",
        "transformers>=4.48.0",
        "numpy>=1.26.0",
        "pyyaml>=6.0",
        "huggingface-hub>=0.25.0",
    )
    .run_function(download_model)
    .env(
        {
            "PYTHONPATH": "/app",
            "MODEL_DIR": MODEL_DIR,
            "CONFIG_PATH": "/app/configs/base.yaml",
            "SUMMARY_PATH": "/app/reports/ablation_summary.json",
            "CPU_NUM_THREADS": "2",
        }
    )
    .add_local_file("configs/base.yaml", "/app/configs/base.yaml", copy=True)
    .add_local_file(
        "reports/ablation_summary.json", "/app/reports/ablation_summary.json", copy=True
    )
    .add_local_dir("src", "/app/src", copy=True, ignore=["__pycache__", "*.pyc", ".DS_Store"])
    .add_local_dir("app", "/app/app", copy=True, ignore=["__pycache__", "*.pyc", ".DS_Store"])
)

app = modal.App("banking77-intent-router")


@app.cls(
    image=image,
    cpu=2.0,
    memory=1536,
    scaledown_window=300,
    enable_memory_snapshot=True,
)
class RouterAPI:
    @modal.enter(snap=True)
    def load_and_warmup(self) -> None:
        from app.serve import runtime

        runtime.load()
        runtime.predict_batch(["Someone stole my card"], top_k=1)

    @modal.asgi_app()
    def fastapi_app(self):
        from app.serve import app as web_app

        return web_app
