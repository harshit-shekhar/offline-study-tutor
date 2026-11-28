"""Run ONCE while online. Saves the embedding model to ./models so the app never needs the internet."""
from pathlib import Path
from huggingface_hub import snapshot_download

target = Path(__file__).resolve().parent / "models" / "bge-small-en-v1.5"
snapshot_download(
    repo_id="BAAI/bge-small-en-v1.5",
    local_dir=str(target),
    ignore_patterns=["*.onnx", "onnx/*", "*.msgpack", "*.h5", "*.ot", "*.tflite"],
)
print(f"Embedding model saved to: {target}")
