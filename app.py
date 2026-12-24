"""PDF Question-Answering App (RAG) built with Streamlit, LangChain, FAISS and Qwen."""
import hashlib
import os
import tempfile

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 5
MAX_NEW_TOKENS = 256
NOT_FOUND = "This information is not available in the document."


@st.cache_resource(show_spinner="Loading embedding model...")
def load_embeddings():
    """Load the embedding model once and reuse it across reruns."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


@st.cache_resource(show_spinner="Loading language model (first run downloads it)...")
def load_llm():
    """Load the tokenizer and LLM once (GPU if available, otherwise CPU)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
    model = AutoModelForCausalLM.from_pretrained(LLM_MODEL, dtype="auto").to(device)
    return tokenizer, model


def load_pdf(file_bytes):
    """Read the uploaded PDF through a temporary file that is deleted afterwards."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        path = tmp.name
    try:
        return PyPDFLoader(path).load()
    finally:
        os.remove(path)


def split_documents(docs):
    """Split pages into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    return splitter.split_documents(docs)


def create_vector_store(chunks):
    """Embed the chunks and index them with FAISS."""
    return FAISS.from_documents(chunks, load_embeddings())


def build_messages(question, docs):
    """Build the chat messages from the question and the retrieved chunks."""
    context = "\n\n---\n\n".join(doc.page_content for doc in docs)
    system = (
        "You are a strict document assistant. Answer ONLY from the given context. "
        f'If the answer is not explicitly stated, reply ONLY with: "{NOT_FOUND}" '
        "Do not guess or use outside knowledge."
    )
    user = f"Context:\n{context}\n\nQuestion: {question}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def generate_answer(messages):
    """Generate a deterministic answer using the model's chat template."""
    tokenizer, model = load_llm()
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(model.device)
    output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    new_tokens = output[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def answer_question(question, vector_store):
    """Retrieve the most relevant chunks and answer the question."""
    docs = vector_store.similarity_search(question, k=TOP_K)
    return generate_answer(build_messages(question, docs)), docs


def process_pdf(file_bytes):
    """Build the vector store once per file, showing each step."""
    file_id = hashlib.md5(file_bytes).hexdigest()
    if st.session_state.get("file_id") != file_id:
        st.write("Processing uploaded PDF...")
        docs = load_pdf(file_bytes)
        st.write("Splitting text into chunks...")
        chunks = split_documents(docs)
        if not chunks:
            st.error("No text found in this PDF. Scanned PDFs need OCR first.")
            st.stop()
        st.write("Creating vector store...")
        st.session_state.vector_store = create_vector_store(chunks)
        st.session_state.file_id = file_id
    return st.session_state.vector_store


def main():
    st.set_page_config(page_title="PDF Question-Answering App")
    st.title("PDF Question-Answering App")

    uploaded_file = st.file_uploader("Upload a PDF file", type="pdf")
    if uploaded_file is None:
        st.warning("Please upload a PDF file to proceed.")
        return

    try:
        vector_store = process_pdf(uploaded_file.getvalue())
    except Exception as error:
        st.error(f"Could not process the PDF: {error}")
        return

    query = st.text_input("Enter your query:").strip()
    if not query:
        return

    st.write("Processing your query...")
    answer, sources = answer_question(query, vector_store)
    st.write(f"Answer: {answer}")

    with st.expander("Sources"):
        for doc in sources:
            st.caption(f"Page {doc.metadata.get('page', 0) + 1}")
            st.text(doc.page_content)


if __name__ == "__main__":
    main()
