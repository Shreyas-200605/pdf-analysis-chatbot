# utils.py
import os
import uuid
import pickle
from typing import List, Dict, Optional

from pypdf import PdfReader
import numpy as np
from sentence_transformers import SentenceTransformer

import requests

# ---------------- CONFIG ----------------
EMBED_MODEL_LOCAL = "all-MiniLM-L6-v2"   # local embedding model
STORE_PATH = "vector_store.pkl"          # where we store embeddings + metadata
PAGE_LIMIT_DEFAULT = 20                  # max pages per PDF to ingest

# Gemini config for generation (NOT for embeddings in dev)
GEN_API_KEY = os.getenv("GOOGLE_API_KEY")
GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
# ---------------- EMBEDDINGS (LOCAL) ----------------
_embedder = None

def get_local_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBED_MODEL_LOCAL)
    return _embedder

def embed_texts_local(texts: List[str]) -> np.ndarray:
    """
    Returns a NumPy array of shape (n, dim) with local embeddings.
    No API calls, free during dev.
    """
    embedder = get_local_embedder()
    embs = embedder.encode(texts, show_progress_bar=False)
    return np.array(embs, dtype="float32")

# ---------------- PDF EXTRACTION ----------------
def extract_pages_text(pdf_path: str, page_limit: Optional[int] = None) -> List[Dict]:
    """
    Extract text per page using pypdf, with optional page_limit.
    """
    if not os.path.isfile(pdf_path):
        raise FileNotFoundError(pdf_path)

    reader = PdfReader(pdf_path)
    total_pages = len(reader.pages)

    limit = page_limit if (page_limit and page_limit > 0) else total_pages
    limit = min(limit, total_pages)

    pages = []
    for i in range(limit):
        page = reader.pages[i]
        text = page.extract_text() or ""
        pages.append({"page": i + 1, "text": text})
    return pages

def chunk_text(text: str, chunk_size_words: int = 400, overlap_words: int = 50) -> List[str]:
    """
    Chunk text into overlapping segments by word count.
    """
    if not text or not text.strip():
        return []
    tokens = text.split()
    if len(tokens) <= chunk_size_words:
        return [" ".join(tokens)]
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_size_words, len(tokens))
        chunks.append(" ".join(tokens[start:end]))
        if end == len(tokens):
            break
        start = max(end - overlap_words, end)
    return chunks

# ---------------- SIMPLE VECTOR STORE (PICKLE + NUMPY) ----------------
def load_store():
    """
    Load vector store from STORE_PATH.
    Returns (embeddings: np.ndarray or None, metadatas: List[Dict])
    """
    if not os.path.isfile(STORE_PATH):
        return None, []
    with open(STORE_PATH, "rb") as f:
        data = pickle.load(f)
    embeddings = data.get("embeddings", None)
    metadatas = data.get("metadatas", [])
    return embeddings, metadatas

def save_store(embeddings: np.ndarray, metadatas: List[Dict]):
    data = {
        "embeddings": embeddings,
        "metadatas": metadatas,
    }
    with open(STORE_PATH, "wb") as f:
        pickle.dump(data, f)

# ---------------- INGEST & INDEX ----------------
def ingest_and_index_pdf(
    pdf_path: str,
    chunk_size_words: int = 400,
    overlap_words: int = 50,
    page_limit: Optional[int] = PAGE_LIMIT_DEFAULT,
):
    """
    Extract text from first `page_limit` pages, chunk, embed locally, and store in simple vector store.
    """
    pages = extract_pages_text(pdf_path, page_limit=page_limit)
    docs = []

    source_name = os.path.basename(pdf_path)

    for p in pages:
        text = p["text"]
        if not text or not text.strip():
            continue
        chunks = chunk_text(text, chunk_size_words=chunk_size_words, overlap_words=overlap_words)
        for ch in chunks:
            docs.append(
                {
                    "id": str(uuid.uuid4()),
                    "text": ch,
                    "page": p["page"],
                    "source": source_name,
                }
            )

    if len(docs) == 0:
        return {"status": "no_text", "pages": len(pages), "chunks": 0}

    texts = [d["text"] for d in docs]
    new_embs = embed_texts_local(texts)  # shape (n, dim)

    # Load old store if exists
    old_embs, old_meta = load_store()
    if old_embs is None:
        combined_embs = new_embs
        combined_meta = docs
    else:
        combined_embs = np.vstack([old_embs, new_embs])
        combined_meta = old_meta + docs

    save_store(combined_embs, combined_meta)

    return {
        "status": "ok",
        "pages": len(pages),
        "chunks": len(docs),
        "total_vectors": combined_embs.shape[0],
    }

# ---------------- RETRIEVAL: COSINE SIMILARITY ----------------
def cosine_similarity_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Compute cosine similarity between two matrices (a: (n, d), b: (m, d)).
    Returns (n, m).
    """
    # Normalize
    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-10)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-10)
    return np.dot(a_norm, b_norm.T)

def retrieve_similar_local(question: str, top_k: int = 3) -> List[Dict]:
    """
    Embed the question locally and find top_k most similar chunks from our stored embeddings.
    """
    q_emb = embed_texts_local([question])  # shape (1, dim)
    store_embs, metadatas = load_store()
    if store_embs is None or len(metadatas) == 0:
        return []

    sims = cosine_similarity_matrix(q_emb, store_embs)  # shape (1, n)
    sims = sims[0]  # (n,)
    # Get indices of top_k highest similarity scores
    top_k = min(top_k, len(sims))
    idxs = np.argsort(sims)[::-1][:top_k]

    results = []
    for idx in idxs:
        meta = metadatas[idx]
        meta_copy = dict(meta)
        meta_copy["score"] = float(sims[idx])
        results.append(meta_copy)
    return results

# ---------------- ANSWER WITH GEMINI ----------------
def answer_with_gemini(question: str, context_chunks: List[Dict], model_name: str = "gemini-2.5-flash"):
    """
    Use Gemini via REST API for generation.
    Embeddings + retrieval are local; only generation uses the API.
    """
    if not GEN_API_KEY:
        return {"answer": "Gemini API key not configured. Please set GOOGLE_API_KEY in .env."}

    # Build context text
    parts = []
    for i, c in enumerate(context_chunks, start=1):
        parts.append(f"[{i}] (page {c.get('page')} in {c.get('source')}) {c.get('text')}")
    context_text = "\n\n".join(parts)

    prompt = f"""
You are a helpful assistant for answering questions about PDF documents.
Use ONLY the context below to answer the question.
If the answer is not clearly contained in the context, say:
"I don't know from the document."

CONTEXT:
{context_text}

QUESTION:
{question}

Answer concisely and include citations like [page X] where appropriate.
"""

    url = GEMINI_API_URL.format(model=model_name)
    headers = {
        "Content-Type": "application/json",
    }
    params = {
        "key": GEN_API_KEY
    }
    body = {
        "contents": [
            {
                "parts": [
                    {"text": prompt}
                ]
            }
        ]
    }

    try:
        resp = requests.post(url, headers=headers, params=params, json=body, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        # Gemini REST typically returns something like:
        # { "candidates": [ { "content": { "parts": [ { "text": "..." } ] } } ] }
        candidates = data.get("candidates", [])
        if not candidates:
            return {"answer": "No answer returned by Gemini."}
        content = candidates[0].get("content", {})
        parts = content.get("parts", [])
        texts = [p.get("text", "") for p in parts if isinstance(p, dict)]
        answer_text = "\n".join(texts).strip()
        if not answer_text:
            answer_text = "Gemini returned an empty response."
        return {"answer": answer_text}
    except Exception as e:
        return {"answer": f"Error calling Gemini API: {e}"}
    
# ---------------- PUBLIC FUNCTION: RETRIEVE + ANSWER ----------------
def retrieve_and_answer(question: str, top_k: int = 3, model_name: str = "gemini-2.5-flash"):
    chunks = retrieve_similar_local(question, top_k=top_k)
    if not chunks:
        return {"answer": "No relevant content found in indexed documents.", "sources": []}
    ans = answer_with_gemini(question, chunks, model_name=model_name)
    sources = sorted({(c.get("source"), c.get("page")) for c in chunks}, key=lambda x: (x[0], x[1]))
    return {"answer": ans.get("answer"), "sources": sources}
