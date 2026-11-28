# Offline Study Buddy (RAG tutor for textbook PDFs)

Answers questions and checks facts **only from your textbook PDFs**, citing chapter + page.
Runs 100% offline after setup. Embeddings (bge-small) run on CPU; the 6 GB GPU is left to Qwen via Ollama.

```
offline-study-tutor/
├── app.py              Streamlit UI (chat, sidebar upload/index, Sources expander)
├── rag_engine.py       Hybrid search (vector + BM25 + RRF), prompts, Ollama streaming, citations
├── ingest.py           PyMuPDF extraction, chapter/page detection, chunking, ChromaDB indexing
├── download_models.py  One-time embedding model download
├── requirements.txt
├── textbooks/          drop PDFs here
├── models/             embedding model (created by download_models.py)
└── data/chroma/        persistent vector index
```

## A. One-time setup (online)

1. Install Python 3.10–3.12 and Ollama (https://ollama.com/download). NVIDIA driver must be current.
2. Create the environment and install packages:
   ```
   python -m venv .venv
   .venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   ```
3. Download the embedding model into ./models:
   ```
   python download_models.py
   ```
4. Pull the Qwen 3.5 model (default tag is 4-bit quantized, ~3.4 GB; fits 6 GB VRAM with `num_ctx=4096`):
   ```
   ollama pull qwen3.5:4b
   ```
   Do not use `qwen3.5:9b` on this GPU: its Q4 file is ~6+ GB and would spill into system RAM.
   To use another tag: `set STUDY_MODEL=your-tag` (Linux: `export STUDY_MODEL=...`).
5. Copy the NCERT Class 10 History PDF into `textbooks/`.
6. Index it (or do this later from the app sidebar):
   ```
   python ingest.py
   ```

## B. Daily use (no internet needed)

```
ollama serve                 # skip if the Ollama service is already running
streamlit run app.py         # opens http://localhost:8501
```
Try: *"Why did Gandhiji withdraw the Non-Cooperation Movement?"* or *"Was the Non-Cooperation Movement started in 1922?"*

## C. Checks

- Turn Wi-Fi off, restart the app: it should work identically.
- `ollama ps` should show the model as `100% GPU`. If it shows a CPU split, close other GPU apps or lower `num_ctx` in `rag_engine.py`.
- Moving to an offline PC: copy this folder (including `models/` and `data/`) plus `~/.ollama/models`; for pip use `pip download -r requirements.txt -d wheels` online, then `pip install --no-index --find-links wheels -r requirements.txt`.

## Notes

- **Page numbers:** citations show the printed page number when one is found in the page margin, plus the PDF page index (what your PDF viewer shows). Chapter names come from the PDF outline, else from "Chapter N / title" headings, else the last chapter seen.
- Scanned PDFs without selectable text are rejected with a clear message (they need OCR).
- Each question is answered independently (no chat memory) to keep the 4096-token context safe.
- Hybrid search = top 20 vector hits + top 20 BM25 hits, fused by reciprocal rank fusion, top 4 sent to the model, so exact dates and names are matched by keywords.
