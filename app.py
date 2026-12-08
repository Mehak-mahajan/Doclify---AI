import os
import io
import hashlib
from typing import List, Dict, Tuple, Generator

import streamlit as st
import numpy as np
import pandas as pd
import pdfplumber
import faiss

from sentence_transformers import SentenceTransformer
from groq import Groq

# Optional document readers
from docx import Document
from pptx import Presentation


# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Doclify AI",
    page_icon="📚",
    layout="wide"
)

APP_TITLE = "📚 Doclify AI"
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 4

# You can override this in Streamlit Secrets or an environment variable.
# If Groq reports model_not_found, choose a model currently available
# to your Groq account and set GROQ_MODEL in Streamlit Secrets.
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"


# ============================================================
# API KEY AND MODEL SETUP
# ============================================================

def get_groq_api_key():
    """Read the Groq API key from Streamlit Secrets or environment."""
    try:
        key = st.secrets.get("GROQ_API_KEY", None)
        if key:
            return key
    except Exception:
        pass

    return os.getenv("GROQ_API_KEY")


def get_groq_model():
    """Read the configured model name, falling back to the default."""
    try:
        model = st.secrets.get("GROQ_MODEL", None)
        if model:
            return model
    except Exception:
        pass

    return os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)


@st.cache_resource(show_spinner="Loading multilingual embedding model...")
def load_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL)


@st.cache_resource
def get_embedding_model():
    return load_embedding_model()


def get_groq_client():
    api_key = get_groq_api_key()
    if not api_key:
        raise ValueError(
            "Groq API key not found. Add GROQ_API_KEY to "
            "Streamlit Cloud → App settings → Secrets."
        )
    return Groq(api_key=api_key)


# ============================================================
# DOCUMENT TEXT EXTRACTION
# ============================================================

def extract_pdf(file_bytes: bytes) -> List[Tuple[str, int]]:
    extracted = []

    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                extracted.append((text, page_number))

    return extracted


def extract_docx(file_bytes: bytes) -> List[Tuple[str, int]]:
    document = Document(io.BytesIO(file_bytes))
    paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
    text = "\n".join(paragraphs)
    return [(text, 1)] if text.strip() else []


def extract_pptx(file_bytes: bytes) -> List[Tuple[str, int]]:
    presentation = Presentation(io.BytesIO(file_bytes))
    extracted = []

    for slide_number, slide in enumerate(presentation.slides, start=1):
        slide_text = []
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text.strip():
                slide_text.append(shape.text)
        text = "\n".join(slide_text)
        if text.strip():
            extracted.append((text, slide_number))

    return extracted


def extract_csv(file_bytes: bytes) -> List[Tuple[str, int]]:
    try:
        dataframe = pd.read_csv(io.BytesIO(file_bytes))
    except UnicodeDecodeError:
        dataframe = pd.read_csv(io.BytesIO(file_bytes), encoding="latin-1")

    if dataframe.empty:
        return []

    # Include column names and rows in a readable text representation.
    text = dataframe.to_string(index=False)
    return [(text, 1)] if text.strip() else []


def extract_txt(file_bytes: bytes) -> List[Tuple[str, int]]:
    try:
        text = file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        text = file_bytes.decode("latin-1", errors="ignore")

    return [(text, 1)] if text.strip() else []


def extract_document(file_bytes: bytes, filename: str) -> List[Tuple[str, int]]:
    extension = filename.lower().rsplit(".", 1)[-1]

    if extension == "pdf":
        return extract_pdf(file_bytes)
    if extension == "docx":
        return extract_docx(file_bytes)
    if extension == "pptx":
        return extract_pptx(file_bytes)
    if extension == "csv":
        return extract_csv(file_bytes)
    if extension in ("txt", "md"):
        return extract_txt(file_bytes)

    raise ValueError(f"Unsupported file type: .{extension}")


# ============================================================
# CHUNKING AND METADATA
# ============================================================

def split_text(text: str, chunk_size: int = CHUNK_SIZE,
               overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Split text into overlapping character chunks."""
    text = " ".join(text.split())

    if not text:
        return []

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        start = max(end - overlap, start + 1)

    return chunks


def process_file(file_bytes: bytes, filename: str):
    """Extract one file and return text chunks plus source metadata."""
    page_texts = extract_document(file_bytes, filename)

    all_chunks = []
    all_metadata = []

    for page_text, page_number in page_texts:
        page_chunks = split_text(page_text)

        for chunk in page_chunks:
            all_chunks.append(chunk)
            all_metadata.append({
                "file": filename,
                "page": page_number
            })

    return all_chunks, all_metadata


# ============================================================
# EMBEDDINGS AND FAISS
# ============================================================

def build_faiss_index(chunks: List[str]):
    if not chunks:
        return None

    model = get_embedding_model()

    embeddings = model.encode(
        chunks,
        convert_to_numpy=True,
        show_progress_bar=False,
        normalize_embeddings=True
    )

    embeddings = np.asarray(embeddings, dtype=np.float32)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    return index


def retrieve_relevant_chunks(question: str, chunks: List[str],
                             metadata: List[Dict], index,
                             top_k: int = TOP_K):
    if index is None or not chunks:
        return [], []

    model = get_embedding_model()

    question_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    question_embedding = np.asarray(question_embedding, dtype=np.float32)

    number_to_fetch = min(top_k, len(chunks))
    scores, indices = index.search(question_embedding, number_to_fetch)

    selected_chunks = []
    selected_metadata = []

    for chunk_index in indices[0]:
        if chunk_index < 0 or chunk_index >= len(chunks):
            continue

        selected_chunks.append(chunks[chunk_index])
        selected_metadata.append(metadata[chunk_index])

    return selected_chunks, selected_metadata


# ============================================================
# GROQ RESPONSE GENERATION
# ============================================================

def ask_question(question: str, all_chunks: List[str],
                 all_metadata: List[Dict], combined_index):
    """Yield answer text chunks and then the source list."""
    try:
        relevant_chunks, relevant_metadata = retrieve_relevant_chunks(
            question,
            all_chunks,
            all_metadata,
            combined_index
        )

        if not relevant_chunks:
            yield "I couldn't find relevant text in the uploaded documents.", []
            return

        context_parts = []
        for i, (chunk, source) in enumerate(
            zip(relevant_chunks, relevant_metadata), start=1
        ):
            context_parts.append(
                f"[Source {i}: {source['file']}, page {source['page']}]\n{chunk}"
            )

        context = "\n\n".join(context_parts)

        client = get_groq_client()
        model_name = get_groq_model()

        stream = client.chat.completions.create(
            model=model_name,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are Doclify AI, a helpful document question-answering "
                        "assistant. Answer using the supplied document context. "
                        "If the answer is not present in the context, say that you "
                        "could not find it in the uploaded documents. Do not invent "
                        "facts. Keep the answer clear and organized."
                    )
                },
                {
                    "role": "user",
                    "content": (
                        f"DOCUMENT CONTEXT:\n{context}\n\n"
                        f"QUESTION:\n{question}"
                    )
                }
            ],
            temperature=0.2,
            max_tokens=1200,
            stream=True
        )

        for part in stream:
            if part.choices and part.choices[0].delta.content:
                yield part.choices[0].delta.content, relevant_metadata

    except Exception as error:
        yield (
            f"\n\n**Error while generating the answer:** {error}\n\n"
            "Check your Groq API key and GROQ_MODEL setting.",
            []
        )


def summarize_document(all_chunks: List[str]):
    """Stream a summary of the uploaded document chunks."""
    try:
        if not all_chunks:
            yield "No document text is available to summarize."
            return

        # Keep the prompt within a reasonable size.
        document_text = "\n\n".join(all_chunks)
        max_context_chars = 24000
        document_text = document_text[:max_context_chars]

        client = get_groq_client()
        model_name = get_groq_model()

        stream = client.chat.completions.create(
            model=model_name,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You summarize study documents clearly. Preserve important "
                        "definitions, concepts, formulas, examples, and conclusions. "
                        "Use headings and bullet points where helpful. Do not invent "
                        "information that is not in the document."
                    )
                },
                {
                    "role": "user",
                    "content": f"Summarize this document:\n\n{document_text}"
                }
            ],
            temperature=0.2,
            max_tokens=1800,
            stream=True
        )

        for part in stream:
            if part.choices and part.choices[0].delta.content:
                yield part.choices[0].delta.content

    except Exception as error:
        yield (
            f"Could not summarize the document: {error}\n\n"
            "Check your Groq API key and GROQ_MODEL setting."
        )


# ============================================================
# STREAMLIT USER INTERFACE
# ============================================================

st.title(APP_TITLE)
st.subheader("Chat with your documents using AI")
st.write(
    "Upload PDF, Word, TXT, PowerPoint or CSV files, then ask questions "
    "or generate a summary."
)

with st.sidebar:
    st.header("About Doclify AI")
    st.write("• Upload multiple documents")
    st.write("• Extract and search document text")
    st.write("• Ask questions with source references")
    st.write("• Generate document summaries")
    st.caption(f"Embedding model: {EMBEDDING_MODEL}")
    st.caption(f"Groq model: {get_groq_model()}")


uploaded_files = st.file_uploader(
    "Upload your documents",
    type=["pdf", "docx", "txt", "md", "pptx", "csv"],
    accept_multiple_files=True
)

if "document_signature" not in st.session_state:
    st.session_state.document_signature = None

if "all_chunks" not in st.session_state:
    st.session_state.all_chunks = []

if "all_metadata" not in st.session_state:
    st.session_state.all_metadata = []

if "combined_index" not in st.session_state:
    st.session_state.combined_index = None

if "messages" not in st.session_state:
    st.session_state.messages = []


if uploaded_files:
    file_entries = [
        (uploaded_file.name, uploaded_file.getvalue())
        for uploaded_file in uploaded_files
    ]

    signature_hash = hashlib.sha256()
    for filename, file_bytes in file_entries:
        signature_hash.update(filename.encode("utf-8"))
        signature_hash.update(file_bytes)

    current_signature = signature_hash.hexdigest()

    if current_signature != st.session_state.document_signature:
        all_chunks = []
        all_metadata = []

        with st.spinner("Processing your documents..."):
            for filename, file_bytes in file_entries:
                try:
                    chunks, metadata = process_file(file_bytes, filename)

                    if chunks:
                        all_chunks.extend(chunks)
                        all_metadata.extend(metadata)
                        st.write(f"✅ {filename} → {len(chunks)} chunks")
                    else:
                        st.warning(
                            f"Could not extract readable text from {filename}."
                        )

                except Exception as error:
                    st.error(f"Could not process {filename}: {error}")

            if all_chunks:
                try:
                    combined_index = build_faiss_index(all_chunks)
                except Exception as error:
                    combined_index = None
                    st.error(f"Could not build the search index: {error}")
            else:
                combined_index = None

        st.session_state.all_chunks = all_chunks
        st.session_state.all_metadata = all_metadata
        st.session_state.combined_index = combined_index
        st.session_state.document_signature = current_signature
        st.session_state.messages = []

    all_chunks = st.session_state.all_chunks
    all_metadata = st.session_state.all_metadata
    combined_index = st.session_state.combined_index

    if all_chunks and combined_index is not None:
        st.success(
            f"✅ {len(uploaded_files)} file(s) processed! "
            f"Total {len(all_chunks)} chunks ready!"
        )

        if st.button("📝 Summarize Document"):
            with st.expander("📝 Document Summary", expanded=True):
                st.write_stream(summarize_document(all_chunks))

        st.divider()
        st.subheader("💬 Chat with your documents")

        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

                for source in message.get("sources", []):
                    st.caption(
                        f"📄 Source: {source['file']} | Page {source['page']}"
                    )

        question = st.chat_input("Ask anything about your notes...")

        if question:
            st.session_state.messages.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):
                st.write(question)

            answer_text = ""
            answer_sources = []

            with st.chat_message("assistant"):
                answer_placeholder = st.empty()

                for content, sources in ask_question(
                    question,
                    all_chunks,
                    all_metadata,
                    combined_index
                ):
                    answer_text += content
                    if sources:
                        answer_sources = sources
                    answer_placeholder.markdown(answer_text)

                for source in answer_sources:
                    st.caption(
                        f"📄 Source: {source['file']} | Page {source['page']}"
                    )

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer_text,
                "sources": answer_sources
            })

    else:
        st.warning("No readable text found in the uploaded files.")

else:
    st.info("👆 Upload PDF, Word, TXT, PowerPoint or CSV files to get started!")
    st.session_state.document_signature = None
    st.session_state.all_chunks = []
    st.session_state.all_metadata = []
    st.session_state.combined_index = None
    st.session_state.messages = []

