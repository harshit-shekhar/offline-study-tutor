"""Ingestion: PDF -> clean text -> chunks -> CPU embeddings -> persistent ChromaDB (fully local)."""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # embeddings stay on CPU; all 6 GB VRAM is left for Ollama

import argparse
import json
import re
import shutil
from pathlib import Path

import chromadb
import fitz  # PyMuPDF
from chromadb.config import Settings

BASE_DIR = Path(__file__).resolve().parent
BOOKS_DIR = BASE_DIR / "textbooks"
DB_DIR = BASE_DIR / "data" / "chroma"
IMAGES_DIR = BASE_DIR / "data" / "images"
EMBED_DIR = BASE_DIR / "models" / "bge-small-en-v1.5"
COLLECTION = "textbooks"
CHUNK_SIZE = 550       # base size; with the ~100 char overlap a chunk is at most ~650 chars
CHUNK_OVERLAP = 100
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# ----------------------------------------------------------------------------- embeddings
_embedder = None


def get_embedder():
    global _embedder
    if _embedder is None:
        if not EMBED_DIR.exists():
            raise FileNotFoundError(
                f"Embedding model not found at {EMBED_DIR}. Run `python download_models.py` once while online."
            )
        from sentence_transformers import SentenceTransformer

        _embedder = SentenceTransformer(str(EMBED_DIR), device="cpu")
    return _embedder


def embed(texts, is_query=False):
    if is_query:
        texts = [QUERY_PREFIX + t for t in texts]
    return get_embedder().encode(
        texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False
    ).tolist()


# ----------------------------------------------------------------------------- vector store
_collection = None


def get_collection():
    global _collection
    if _collection is None:
        DB_DIR.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(DB_DIR), settings=Settings(anonymized_telemetry=False))
        _collection = client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    return _collection


def indexed_books():
    metas = get_collection().get(include=["metadatas"])["metadatas"] or []
    return sorted({m["source_file"] for m in metas})


# ----------------------------------------------------------------------------- PDF extraction
CHAPTER_RE = re.compile(
    r"(?:^|\n)\s*chapter\s+([ivxlc]+|\d{1,2})\s*[:.\-\u2013]?\s*\n+\s*([^\n]{3,90})", re.I
)
# Contents-page pattern: "I. Title" / "VIII. Title" on its own line (Roman numeral dot title)
_CONTENTS_LINE_RE = re.compile(
    r"^\s*(I{1,3}|IV|VI{0,3}|V|VIII?)\.\s+(.+?)\s*$", re.M
)
# Running-header chapter title on odd pages (e.g. "Nationalism in India" in header/footer zone)
_RUNNING_HEADER_TITLES = set()   # populated per-document inside extract_pages


def _clean(t: str) -> str:
    t = t.replace("\u00ad", "")
    t = re.sub(r"-\n(?=[a-z])", "", t)          # re-join words hyphenated at line ends
    t = re.sub(r"\s*\n\s*", " ", t)             # single newlines inside a block -> space
    t = re.sub(r"[ \t\u00a0]+", " ", t)
    return t.strip()


def _page_text(page):
    """Return (clean_text, printed_page_number_or_None) with headers/footers removed and columns ordered."""
    w, h = page.rect.width, page.rect.height
    body, printed = [], None
    for b in page.get_text("blocks"):
        x0, y0, x1, y1, txt, _, btype = b[:7]
        t = txt.strip()
        if btype != 0 or not t:
            continue
        if y1 < h * 0.07 or y0 > h * 0.93:      # header/footer zone
            m = re.fullmatch(r"\d{1,3}", t) or re.match(r"^(\d{1,3})\s+\S", t) or re.search(r"\S\s+(\d{1,3})$", t)
            if m and printed is None:
                printed = int(m.group(1) if m.groups() else m.group(0))
            continue
        body.append((x0, y0, x1, y1, t))
    narrow = [b for b in body if (b[2] - b[0]) < 0.55 * w]
    left = [b for b in narrow if b[2] <= w * 0.55]
    right = [b for b in narrow if b[0] >= w * 0.45]
    if len(left) >= 3 and len(right) >= 3:      # two-column page: read left column, then right
        body.sort(key=lambda b: (0 if b[0] < w * 0.45 else 1, b[1]))
    else:
        body.sort(key=lambda b: (b[1], b[0]))
    return "\n\n".join(_clean(b[4]) for b in body if _clean(b[4])), printed


def _normalize_spaces(s):
    """Collapse all whitespace to single spaces for fuzzy title matching."""
    return re.sub(r"\s+", " ", s).strip().lower()


def _parse_contents_page(doc):
    """Try to build a chapter map from a contents/TOC page.

    Many NCERT PDFs have no PDF outline but do have a contents page listing chapters
    like 'I. The Rise of Nationalism in Europe  3'.  Since printed page numbers can
    diverge significantly from PDF page numbers (extra title pages, images, etc.), we
    search the PDF text for each chapter title to pinpoint the actual starting page.
    """
    # First pass: find the contents page (usually page 2-5) and extract entries
    contents_entries = []  # (roman, title, printed_page)
    contents_page_idx = None
    for ci in range(min(8, len(doc))):
        raw = doc[ci].get_text("text")
        matches = list(_CONTENTS_LINE_RE.finditer(raw))
        if len(matches) >= 3:  # looks like a real contents page
            contents_page_idx = ci
            for m in matches:
                roman = m.group(1)
                title = m.group(2).strip()
                after = raw[m.end():]
                pn = re.match(r"\s*(\d{1,3})", after)
                printed = int(pn.group(1)) if pn else 0
                contents_entries.append((roman, title, printed))
            break

    if not contents_entries:
        return []

    chapter_map = []  # list of (pdf_page, chapter_label)
    for roman, title, printed_page in contents_entries:
        label = f"Chapter {roman}: {title}"
        title_norm = _normalize_spaces(title)
        words = title_norm.split()
        short_norm = " ".join(words[:2]) if len(words) >= 3 else None

        # Search for the chapter title page (or its first running header, which
        # appears 2 pages after the chapter opener when the opener title is an image).
        skip = (contents_page_idx or 0) + 1
        start = max(skip, printed_page - 5)
        end = min(len(doc), printed_page + 40)
        best_page = None

        for idx in range(start, end):
            top_raw = doc[idx].get_text("text")[:400]
            top_norm = _normalize_spaces(top_raw)
            m_hdr = re.match(r"^(\d{1,3})\s+", top_norm)
            is_running_hdr = bool(m_hdr and int(m_hdr.group(1)) >= 5)
            if title_norm in top_norm or (is_running_hdr and short_norm and short_norm in top_norm):
                # Running headers appear on the 3rd page of a chapter (odd page after opener)
                opener_idx = idx - 2 if (is_running_hdr and idx - 2 >= skip) else idx
                best_page = opener_idx + 1  # 1-based
                break

        if best_page is None:
            # Fallback: use printed page as PDF page (offset 0)
            best_page = printed_page if 1 <= printed_page <= len(doc) else None

        if best_page is not None and 1 <= best_page <= len(doc):
            chapter_map.append((best_page, label))

    return chapter_map


_FIG_CAPTION_RE = re.compile(r"(Fig\.\s*\d+\s*[\u2013\u2014\-:]\s*[^\n]{3,100})")


def _extract_page_images(doc, page, pno, out_dir):
    """Save meaningful embedded images on a page as PNGs and return (rel_paths, captions)."""
    seen_xrefs = set()
    rel_paths = []
    for img in page.get_images(full=True):
        xref = img[0]
        w, h = img[2], img[3]
        if xref in seen_xrefs or w < 120 or h < 120:
            continue
        if max(w / h, h / w) > 6:
            continue
        seen_xrefs.add(xref)
        try:
            pix = fitz.Pixmap(doc, xref)
            if pix.alpha:
                pix = fitz.Pixmap(pix, 0)
            if pix.colorspace is None or pix.colorspace.name not in ("DeviceRGB", "DeviceGray"):
                pix = fitz.Pixmap(fitz.csRGB, pix)
            fname = f"p{pno}_{len(rel_paths) + 1}.png"
            dest = out_dir / fname
            pix.save(str(dest))
            rel_paths.append(dest.relative_to(BASE_DIR).as_posix())
        except Exception:
            continue

    captions = []
    if rel_paths:
        raw_text = page.get_text("text")
        captions = [re.sub(r"\s+", " ", m).strip() for m in _FIG_CAPTION_RE.findall(raw_text)]
    return rel_paths, captions


def extract_pages(path, image_dir=None):
    doc = fitz.open(str(path))
    toc = [(t.strip(), p) for lvl, t, p in doc.get_toc() if lvl == 1 and p >= 1]

    # If the PDF has no built-in TOC, try to parse a contents page
    if not toc:
        contents_toc = _parse_contents_page(doc)
        if contents_toc:
            toc = [(title, pdfp) for pdfp, title in contents_toc]

    current, pages = None, []
    for i, page in enumerate(doc):
        pno = i + 1
        chapter = None
        m = CHAPTER_RE.search(page.get_text("text")[:500])
        if m:
            title = m.group(2).strip()
            title = title.title() if title.isupper() else title
            chapter = f"Chapter {m.group(1).upper()}: {title}"
        if not chapter:
            earlier = [t for t, p in toc if p <= pno]
            chapter = earlier[-1] if earlier else None
        chapter = chapter or current or Path(path).stem
        current = chapter
        text, printed = _page_text(page)
        imgs, captions = _extract_page_images(doc, page, pno, image_dir) if image_dir else ([], [])
        pages.append({
            "page": pno,
            "printed": printed,
            "chapter": chapter,
            "text": text,
            "images": imgs,
            "captions": captions,
        })
    doc.close()
    return pages


# ----------------------------------------------------------------------------- chunking
_LEVELS = [
    (r"\n\n", "\n\n"),
    (r"\n", "\n"),
    (r"(?<=[.!?])\s+", " "),
    (r"\s+", " "),
]


def _split(t, levels, size):
    t = t.strip()
    if len(t) <= size:
        return [t] if t else []
    if not levels:
        return [t[i:i + size] for i in range(0, len(t), size)]
    pattern, joiner = levels[0]
    out, cur = [], ""
    for part in re.split(pattern, t):
        part = part.strip()
        if not part:
            continue
        if len(part) > size:
            if cur:
                out.append(cur)
                cur = ""
            out.extend(_split(part, levels[1:], size))
            continue
        cand = f"{cur}{joiner}{part}" if cur else part
        if len(cand) <= size:
            cur = cand
        else:
            out.append(cur)
            cur = part
    if cur:
        out.append(cur)
    return out


def split_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Recursive character chunking with overlap (tail of previous chunk, cut at a word boundary)."""
    base = _split(text, _LEVELS, size)
    chunks = []
    for i, c in enumerate(base):
        if i > 0 and overlap:
            tail = base[i - 1][-overlap:]
            sp = tail.find(" ")
            tail = tail[sp + 1:] if sp != -1 else tail
            c = f"{tail} {c}"
        chunks.append(c)
    return chunks


# ----------------------------------------------------------------------------- ingestion
def ingest_pdf(path, progress=None):
    """Index one PDF (replacing any earlier index of the same file). Returns number of chunks stored."""
    path = Path(path)
    name = path.name
    say = progress or (lambda f, m: None)
    say(0.02, "Reading PDF…")
    img_dir = IMAGES_DIR / path.stem
    if img_dir.exists():
        shutil.rmtree(img_dir)
    img_dir.mkdir(parents=True, exist_ok=True)
    pages = extract_pages(path, image_dir=img_dir)
    if sum(len(p["text"]) for p in pages) < 200:
        raise ValueError(f"{name} has almost no selectable text (probably a scanned PDF that needs OCR).")

    ids, docs, metas = [], [], []
    for p in pages:
        img_json = json.dumps(p["images"])
        cap_json = json.dumps(p["captions"])
        for j, ch in enumerate(split_text(p["text"])):
            if len(ch) < 40:
                continue
            ids.append(f"{name}::{p['page']}::{j}")
            docs.append(ch)
            metas.append({
                "source_file": name,
                "page_number": p["page"],            # PDF page index (1-based)
                "printed_page": p["printed"] or 0,   # number printed on the page, 0 = unknown
                "chapter": p["chapter"],
                "image_paths": img_json,
                "image_captions": cap_json,
            })

    coll = get_collection()
    coll.delete(where={"source_file": name})
    step = 64
    for s in range(0, len(docs), step):
        e = s + step
        coll.add(ids=ids[s:e], documents=docs[s:e], metadatas=metas[s:e], embeddings=embed(docs[s:e]))
        say(0.1 + 0.9 * min(e, len(docs)) / len(docs), f"Embedding {min(e, len(docs))}/{len(docs)} chunks")
    say(1.0, "Done")
    return len(docs)


def main():
    ap = argparse.ArgumentParser(description="Index textbook PDFs for the offline study tutor.")
    ap.add_argument("pdfs", nargs="*", help="PDF paths (default: every PDF in ./textbooks)")
    ap.add_argument("--force", action="store_true", help="re-index files that are already indexed")
    a = ap.parse_args()
    BOOKS_DIR.mkdir(exist_ok=True)
    files = [Path(p) for p in a.pdfs] or sorted(BOOKS_DIR.glob("*.pdf"))
    if not files:
        print(f"No PDFs found. Put textbook PDFs in {BOOKS_DIR}")
        return
    done = set(indexed_books())
    for f in files:
        if f.name in done and not a.force:
            print(f"skip   {f.name} (already indexed; use --force)")
            continue
        n = ingest_pdf(f, progress=lambda fr, m, nm=f.name: print(f"\r{nm}: {m:<40}", end=""))
        print(f"\nindexed {f.name}: {n} chunks")


if __name__ == "__main__":
    main()
