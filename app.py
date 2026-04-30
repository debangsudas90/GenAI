import streamlit as st
import os
import tempfile
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DocMind",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
def load_css(file_name):
    with open(file_name) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css("styles.css")


# ── Session state ─────────────────────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "retriever" not in st.session_state:
    st.session_state.retriever = None
if "doc_name" not in st.session_state:
    st.session_state.doc_name = None
if "doc_pages" not in st.session_state:
    st.session_state.doc_pages = 0
if "doc_chunks" not in st.session_state:
    st.session_state.doc_chunks = 0
if "pending_query" not in st.session_state:
    st.session_state.pending_query = None


# ── Helpers ───────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_embedding_model():
    return HuggingFaceEmbeddings()


def process_pdf(uploaded_file) -> tuple:
    """Load, chunk, embed and return (retriever, n_pages, n_chunks)."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    loader = PyPDFLoader(tmp_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)

    embedding_model = get_embedding_model()

    # use a temp dir so each upload is fresh
    tmp_chroma = tempfile.mkdtemp()
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=tmp_chroma,
    )

    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 4, "fetch_k": 10, "lambda_mult": 0.5},
    )

    os.unlink(tmp_path)
    return retriever, len(docs), len(chunks)


def ask(query: str, retriever) -> str:
    llm = ChatMistralAI(model="mistral-small-2603")

    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a helpful AI assistant.

Use ONLY the provided context to answer the question.

If the answer is not present in the context,
say: "I could not find the answer in the document."
"""),
        ("human", "Context:\n{context}\n\nQuestion:\n{question}"),
    ])

    docs = retriever.invoke(query)
    context = "\n\n".join([d.page_content for d in docs])
    final_prompt = prompt.invoke({"context": context, "question": query})
    response = llm.invoke(final_prompt)
    return response.content


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="logo-area">
        <div class="logo-glyph">◈</div>
        <div class="logo-name">DocMind</div>
        <div class="logo-sub">Document Intelligence</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<p style="font-size:0.7rem;letter-spacing:0.1em;text-transform:uppercase;color:#6b6b72;margin-bottom:0.75rem;">Upload Document</p>', unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        label="Drop your PDF here",
        type=["pdf"],
        label_visibility="collapsed",
    )

    if uploaded_file:
        if st.button("◈  Process Document"):
            with st.spinner("Processing document…"):
                try:
                    retriever, n_pages, n_chunks = process_pdf(uploaded_file)
                    st.session_state.retriever = retriever
                    st.session_state.doc_name = uploaded_file.name
                    st.session_state.doc_pages = n_pages
                    st.session_state.doc_chunks = n_chunks
                    st.session_state.chat_history = []
                    st.success("Document ready.")
                except Exception as e:
                    st.error(f"Error: {e}")

    # Status
    if st.session_state.retriever:
        st.markdown(f'<div class="status-badge status-ready">● Ready</div>', unsafe_allow_html=True)
        st.markdown(f"""
        <div style="margin-top:1rem;">
            <span class="info-pill">Pages <span>{st.session_state.doc_pages}</span></span>
            <span class="info-pill">Chunks <span>{st.session_state.doc_chunks}</span></span>
        </div>
        <p style="font-size:0.7rem;color:#5a5a62;margin-top:0.75rem;word-break:break-all;">{st.session_state.doc_name}</p>
        """, unsafe_allow_html=True)
    elif uploaded_file:
        st.markdown('<div class="status-badge status-pending">◌ Awaiting Processing</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="status-badge status-info">○ No Document</div>', unsafe_allow_html=True)

    # Clear chat
    if st.session_state.chat_history:
        st.markdown('<div style="height:1.5rem;"></div>', unsafe_allow_html=True)
        if st.button("Clear Conversation"):
            st.session_state.chat_history = []
            st.rerun()


# ── Main ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <div class="main-title">Ask your <em>document</em></div>
    <div class="main-subtitle">RAG · Retrieval-Augmented Generation</div>
</div>
<div class="divider"></div>
""", unsafe_allow_html=True)

# Chat display
chat_area = st.container()
with chat_area:
    if not st.session_state.chat_history:
        st.markdown("""
        <div class="empty-state">
            <div class="empty-icon">◈</div>
            <div class="empty-text">Upload a PDF and start asking questions</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown(f"""
                <div class="msg-wrapper">
                    <div class="msg-label msg-label-right">You</div>
                    <div class="msg-user"><div class="bubble">{msg["content"]}</div></div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="msg-wrapper">
                    <div class="msg-label">DocMind</div>
                    <div class="msg-assistant"><div class="bubble">{msg["content"]}</div></div>
                </div>
                """, unsafe_allow_html=True)

# Chat input
query = st.chat_input(
    placeholder="Ask a question about your document…",
    disabled=st.session_state.retriever is None,
)

# Pass 1: user just submitted → store message + mark pending → rerun (renders bubble instantly)
if query:
    st.session_state.chat_history.append({"role": "user", "content": query})
    st.session_state.pending_query = query
    st.rerun()

# Pass 2: pending query exists → fetch answer → clear pending → rerun
if st.session_state.pending_query:
    with st.spinner("Thinking…"):
        try:
            answer = ask(st.session_state.pending_query, st.session_state.retriever)
        except Exception as e:
            answer = f"Error: {e}"
    st.session_state.chat_history.append({"role": "assistant", "content": answer})
    st.session_state.pending_query = None
    st.rerun()