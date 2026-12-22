# Streamlit AI Document Assistant

A simple, easy-to-explain Retrieval-Augmented Generation (RAG) app built with Streamlit, Sentence Transformers, FAISS, and Groq.

## Features
- **Local & Google Drive Input:** Upload local `PDF`, `DOCX`, `TXT`, and `MD` files or paste a public Google Drive file/folder link.
- **Metadata Preservation:** Separate extraction functions for each file type preserve `filename` and `page` number (for PDFs).
- **Overlapping Chunking:** Splits extracted text into manageable chunks with metadata and displays the total chunk count.
- **Hybrid Search:** Combines semantic search (`all-MiniLM-L6-v2` + `FAISS`) with keyword matching to retrieve the most relevant chunks.
- **Grounded Answers via Groq:** Sends only retrieved context to Groq (`openai/gpt-oss-120b` or `openai/gpt-oss-20b`) so answers stay grounded in your documents.
- **Source Transparency:** Displays the exact filename, page number, and text chunk used for every answer.
- **Optimized Performance:** Documents are processed and embedded once using `st.session_state` and `@st.cache_resource`.

## Setup

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt