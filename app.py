import io
import os
import re
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import faiss
import gdown
import numpy as np
import streamlit as st
from docx import Document
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
st.set_page_config(page_title="AI Document Assistant", page_icon="📄", layout="wide")

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"  # Current Groq production model (alternative: openai/gpt-oss-20b)
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "he", "in", "is", "it", "its", "of", "on", "that", "the", "to", "was",
    "were", "will", "with", "what", "when", "where", "who", "how", "which",
    "this", "these", "those", "can", "could", "should", "would", "do", "does",
}


# ---------------------------------------------------------------------------
# Cached Resources
# ---------------------------------------------------------------------------
@st.cache_resource
def load_embedding_model() -> SentenceTransformer:
    """Load the Sentence Transformers model once and cache it across reruns."""
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def get_groq_client() -> Optional[Groq]:
    """Initialize Groq client using Streamlit secrets (never hardcoded)."""
    api_key = st.secrets.get("GROQ_API_KEY")
    if not api_key:
        return None
    return Groq(api_key=api_key)


# ---------------------------------------------------------------------------
# Document Extraction Functions (Separate per file type)
# ---------------------------------------------------------------------------
def extract_pdf(file_bytes: bytes, filename: str) -> List[Dict]:
    """Extract text page-by-page from a PDF, preserving filename and page number."""
    records = []
    reader = PdfReader(io.BytesIO(file_bytes))
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            records.append({
                "filename": filename,
                "page": page_num,
                "text": text.strip(),
            })
    return records


def extract_docx(file_bytes: bytes, filename: str) -> List[Dict]:
    """Extract text from a DOCX file. Page numbers are not natively stored in DOCX."""
    doc = Document(io.BytesIO(file_bytes))
    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    full_text = "\n".join(paragraphs)
    if not full_text:
        return []
    return [{
        "filename": filename,
        "page": None,
        "text": full_text,
    }]


def extract_txt(file_bytes: bytes, filename: str) -> List[Dict]:
    """Extract text from a plain TXT file."""
    text = file_bytes.decode("utf-8", errors="ignore").strip()
    if not text:
        return []
    return [{
        "filename": filename,
        "page": None,
        "text": text,
    }]


def extract_md(file_bytes: bytes, filename: str) -> List[Dict]:
    """Extract text from a Markdown (MD) file."""
    text = file_bytes.decode("utf-8", errors="ignore").strip()
    if not text:
        return []
    return [{
        "filename": filename,
        "page": None,
        "text": text,
    }]


def extract_document(file_bytes: bytes, filename: str) -> List[Dict]:
    """Route a document to the correct extraction function based on extension."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return extract_pdf(file_bytes, filename)
    elif ext == ".docx":
        return extract_docx(file_bytes, filename)
    elif ext == ".txt":
        return extract_txt(file_bytes, filename)
    elif ext == ".md":
        return extract_md(file_bytes, filename)
    return []


# ---------------------------------------------------------------------------
# Google Drive Loader
# ---------------------------------------------------------------------------
def load_from_google_drive(url: str) -> List[Tuple[str, bytes]]:
    """
    Download a public Google Drive file or folder using gdown.
    Returns a list of (filename, file_bytes) for supported document types.
    """
    loaded_files: List[Tuple[str, bytes]] = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        if "/folders/" in url:
            gdown.download_folder(url, output=tmp_dir, quiet=True, use_cookies=False)
            for root, _, files in os.walk(tmp_dir):
                for fname in files:
                    ext = Path(fname).suffix.lower()
                    if ext in SUPPORTED_EXTENSIONS:
                        fpath = os.path.join(root, fname)
                        with open(fpath, "rb") as f:
                            loaded_files.append((fname, f.read()))
        else:
            output_path = gdown.download(url, output=os.path.join(tmp_dir, "downloaded_file"), quiet=True, fuzzy=True)
            if output_path and os.path.exists(output_path):
                # gdown may preserve the real filename or use our default name
                fname = os.path.basename(output_path)
                ext = Path(fname).suffix.lower()
                if ext in SUPPORTED_EXTENSIONS:
                    with open(output_path, "rb") as f:
                        loaded_files.append((fname, f.read()))
                else:
                    # Try reading as TXT if Drive link didn't return an extension
                    with open(output_path, "rb") as f:
                        loaded_files.append((fname + ".txt", f.read()))
    return loaded_files


# ---------------------------------------------------------------------------
# Text Chunking
# ---------------------------------------------------------------------------
def chunk_documents(
    records: List[Dict],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> List[Dict]:
    """
    Split extracted document records into overlapping chunks
    while preserving filename and page metadata on every chunk.
    """
    chunks = []
    step = max(1, chunk_size - chunk_overlap)
    for rec in records:
        text = rec["text"]
        for start in range(0, len(text), step):
            chunk_text = text[start : start + chunk_size].strip()
            if chunk_text:
                chunks.append({
                    "filename": rec["filename"],
                    "page": rec["page"],
                    "text": chunk_text,
                })
            if start + chunk_size >= len(text):
                break
    return chunks


# ---------------------------------------------------------------------------
# Embeddings & FAISS Index
# ---------------------------------------------------------------------------
def build_vector_store(chunks: List[Dict]) -> Tuple[np.ndarray, faiss.IndexFlatIP]:
    """Create normalized Sentence Transformer embeddings and a FAISS index."""
    model = load_embedding_model()
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    embeddings = embeddings.astype("float32")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)  # Inner product on normalized vectors = cosine similarity
    index.add(embeddings)
    return embeddings, index


# ---------------------------------------------------------------------------
# Search Functions: Semantic, Keyword, and Hybrid
# ---------------------------------------------------------------------------
def semantic_search(query: str, index: faiss.IndexFlatIP, top_k: int) -> Dict[int, float]:
    """Embed the user query and return {chunk_idx: cosine_similarity_score}."""
    model = load_embedding_model()
    q_emb = model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    scores, indices = index.search(q_emb, top_k)
    return {int(idx): float(score) for idx, score in zip(indices[0], scores[0]) if idx != -1}


def extract_keywords(text: str) -> List[str]:
    """Extract lowercase important words, excluding common stopwords."""
    words = re.findall(r"\b[a-zA-Z0-9]{2,}\b", text.lower())
    return [w for w in words if w not in STOPWORDS]


def keyword_search(query: str, chunks: List[Dict]) -> Dict[int, float]:
    """Score each chunk based on how many important query words it matches."""
    keywords = extract_keywords(query)
    if not keywords:
        return {}

    scores: Dict[int, float] = {}
    unique_keywords = set(keywords)
    for i, chunk in enumerate(chunks):
        chunk_words = set(extract_keywords(chunk["text"]))
        matches = len(unique_keywords.intersection(chunk_words))
        if matches > 0:
            scores[i] = matches / len(unique_keywords)
    return scores


def hybrid_search(
    query: str,
    chunks: List[Dict],
    index: faiss.IndexFlatIP,
    top_k: int = 4,
    semantic_weight: float = 0.7,
    keyword_weight: float = 0.3,
) -> List[Dict]:
    """
    Combine semantic search (FAISS) and keyword search into a single ranked list.
    Returns top_k chunks with metadata and combined scores.
    """
    if not chunks:
        return []

    sem_scores = semantic_search(query, index, top_k=len(chunks))
    kw_scores = keyword_search(query, chunks)

    # Normalize semantic scores to 0..1 range
    if sem_scores:
        min_s, max_s = min(sem_scores.values()), max(sem_scores.values())
        span = (max_s - min_s) if max_s > min_s else 1.0
        sem_norm = {idx: (s - min_s) / span for idx, s in sem_scores.items()}
    else:
        sem_norm = {}

    combined = []
    for idx, chunk in enumerate(chunks):
        s_score = sem_norm.get(idx, 0.0)
        k_score = kw_scores.get(idx, 0.0)
        final_score = (semantic_weight * s_score) + (keyword_weight * k_score)
        combined.append({
            "filename": chunk["filename"],
            "page": chunk["page"],
            "text": chunk["text"],
            "semantic_score": round(s_score, 3),
            "keyword_score": round(k_score, 3),
            "hybrid_score": round(final_score, 3),
        })

    combined.sort(key=lambda x: x["hybrid_score"], reverse=True)
    return combined[:top_k]


# ---------------------------------------------------------------------------
# Groq LLM Answering
# ---------------------------------------------------------------------------
def answer_with_groq(question: str, retrieved_chunks: List[Dict], model_name: str) -> str:
    """Send user question + retrieved context to Groq. Answer strictly from context."""
    client = get_groq_client()
    if client is None:
        return (
            "Groq API key not found. Please add `GROQ_API_KEY` to `.streamlit/secrets.toml` "
            "(local) or your Streamlit Cloud app secrets."
        )

    context_parts = []
    for i, c in enumerate(retrieved_chunks, start=1):
        page_label = f"Page {c['page']}" if c["page"] is not None else "Page N/A"
        context_parts.append(f"[Source {i} | {c['filename']} | {page_label}]\n{c['text']}")
    context = "\n\n---\n\n".join(context_parts)

    system_prompt = (
        "You are a helpful AI Document Assistant. Answer the user's question using ONLY "
        "the provided document context. If the answer is not available in the context, "
        "clearly say: 'I could not find this information in the provided documents.'"
    )
    user_prompt = f"Context:\n{context}\n\nQuestion: {question}"

    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,
    )
    return response.choices[0].message.content


# ---------------------------------------------------------------------------
# Pipeline Helper (Processes & Embeds Once)
# ---------------------------------------------------------------------------
def process_and_index_documents(file_items: List[Tuple[str, bytes]], chunk_size: int, chunk_overlap: int):
    """Run extraction, chunking, embedding, and FAISS indexing once, storing in session state."""
    all_records = []
    doc_summary = []

    for filename, file_bytes in file_items:
        records = extract_document(file_bytes, filename)
        if records:
            all_records.extend(records)
            total_chars = sum(len(r["text"]) for r in records)
            pages = len(records) if records[0]["page"] is not None else "N/A"
            doc_summary.append({
                "filename": filename,
                "pages": pages,
                "characters": total_chars,
            })

    chunks = chunk_documents(all_records, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if not chunks:
        st.warning("No readable text could be extracted from the provided documents.")
        return

    embeddings, index = build_vector_store(chunks)

    st.session_state.doc_summary = doc_summary
    st.session_state.extracted_records = all_records
    st.session_state.chunks = chunks
    st.session_state.embeddings = embeddings
    st.session_state.faiss_index = index


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
for key, default in [
    ("doc_summary", []),
    ("extracted_records", []),
    ("chunks", []),
    ("embeddings", None),
    ("faiss_index", None),
    ("chat_history", []),
    ("processed_signature", None),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
st.title("📄 AI Document Assistant")
st.write("Upload local documents (PDF, DOCX, TXT, MD) or load from Google Drive, then ask questions powered by Hybrid Search and Groq.")

with st.sidebar:
    st.header("1. Document Sources")
    uploaded_files = st.file_uploader(
        "Upload PDF, DOCX, TXT, or MD files",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
    )

    drive_url = st.text_input(
        "Or paste a public Google Drive file/folder link",
        placeholder="https://drive.google.com/...",
    )

    st.header("2. Settings")
    chunk_size = st.slider("Chunk size (characters)", 300, 1500, 800, 100)
    chunk_overlap = st.slider("Chunk overlap (characters)", 50, 400, 150, 50)
    top_k = st.slider("Retrieved chunks per answer", 1, 8, 4)
    groq_model = st.selectbox(
        "Groq Model",
        options=["openai/gpt-oss-120b", "openai/gpt-oss-20b"],
        index=0,
    )

    process_btn = st.button("Process Documents", type="primary", use_container_width=True)

# Process documents only when the user clicks the button (prevents re-embedding on every question)
if process_btn:
    file_items: List[Tuple[str, bytes]] = []

    if uploaded_files:
        for uf in uploaded_files:
            file_items.append((uf.name, uf.getvalue()))

    if drive_url.strip():
        with st.spinner("Downloading from Google Drive..."):
            try:
                drive_files = load_from_google_drive(drive_url.strip())
                if drive_files:
                    file_items.extend(drive_files)
                    st.success(f"Loaded {len(drive_files)} file(s) from Google Drive.")
                else:
                    st.warning("No supported files (PDF, DOCX, TXT, MD) were found at that Drive link.")
            except Exception as e:
                st.error(f"Could not load from Google Drive: {e}")

    if file_items:
        with st.spinner("Extracting text, chunking, and creating embeddings..."):
            process_and_index_documents(file_items, chunk_size, chunk_overlap)
        st.success("Documents processed and indexed! Embeddings are cached for fast Q&A.")
    else:
        st.warning("Please upload at least one file or enter a valid Google Drive link.")

# Show extracted document info and chunk count
if st.session_state.doc_summary:
    st.subheader("Indexed Document Information")
    col1, col2 = st.columns(2)
    col1.metric("Total Documents", len(st.session_state.doc_summary))
    col2.metric("Total Chunks Created", len(st.session_state.chunks))

    with st.expander("View Document Details"):
        st.table(st.session_state.doc_summary)

# Question & Answer section
st.subheader("Ask a Question")
question = st.text_input("Enter your question about the documents:")

if st.button("Get Answer") and question.strip():
    if st.session_state.faiss_index is None or not st.session_state.chunks:
        st.warning("Please upload and process documents first.")
    else:
        with st.spinner("Searching documents and generating answer..."):
            results = hybrid_search(
                query=question.strip(),
                chunks=st.session_state.chunks,
                index=st.session_state.faiss_index,
                top_k=top_k,
            )
            answer = answer_with_groq(question.strip(), results, model_name=groq_model)

        st.markdown("### Answer")
        st.write(answer)

        st.markdown("### Retrieved Sources")
        for i, src in enumerate(results, start=1):
            page_info = f"Page {src['page']}" if src["page"] is not None else "Page N/A"
            with st.expander(
                f"Source {i}: {src['filename']} ({page_info}) — Hybrid Score: {src['hybrid_score']}"
            ):
                st.caption(
                    f"Semantic score: {src['semantic_score']} | Keyword score: {src['keyword_score']}"
                )
                st.write(src["text"])