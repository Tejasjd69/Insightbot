"""InsightBot – chat with your PDFs (RAG) using Groq + LangChain + Streamlit."""
import hashlib
import io
import os

import httpx
import streamlit as st
from langchain_core.documents import Document
from pypdf import PdfReader
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter

try:  # optional, only needed for local .env files
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

# Groq retires models regularly (gemma2-9b-it, llama-3.3-70b-versatile, ... are gone/going).
# Change the default here or via the GROQ_MODEL env var / secret.
DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
FALLBACK_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CONDENSE_PROMPT = (
    "Given the chat history and the latest user question, which might refer to "
    "the history, rewrite it as a standalone question. Do NOT answer it. "
    "If it is already standalone, return it unchanged."
)
QA_PROMPT = (
    "You are an assistant that answers questions about the user's PDF documents. "
    "Use ONLY the context below. If the answer is not in the context, say you "
    "couldn't find it in the document. Be concise: a short paragraph or a few "
    "bullet points.\n\nContext:\n{context}"
)

st.set_page_config(page_title="InsightBot", page_icon="🤖", layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 900px;}
      .hero h1 {margin-bottom: 0;}
      .hero p {color: #6b7280; margin-top: .25rem;}
      div[data-testid="stChatMessage"] {border-radius: 14px;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- helpers ----------
def secret(name: str) -> str:
    """Read from env first, then Streamlit secrets (which may not exist locally)."""
    val = os.getenv(name)
    if val:
        return val
    try:
        return st.secrets.get(name, "")
    except Exception:
        return ""


@st.cache_resource(show_spinner="Loading embedding model (first run only)…")
def get_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


@st.cache_data(ttl=3600, show_spinner=False)
def list_models(api_key: str) -> list[str]:
    """Ask Groq which chat models are currently available."""
    try:
        r = httpx.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=10,
        )
        r.raise_for_status()
        skip = ("whisper", "tts", "guard", "safeguard", "orpheus", "compound")
        ids = sorted(
            m["id"] for m in r.json()["data"] if not any(s in m["id"].lower() for s in skip)
        )
        return ids or FALLBACK_MODELS
    except Exception:
        return FALLBACK_MODELS


def build_index(files):
    """Load PDFs -> split -> embed -> in-memory vector store."""
    docs = []
    for f in files:
        reader = PdfReader(io.BytesIO(f.getvalue()))
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                docs.append(Document(page_content=text, metadata={"source": f.name, "page": i}))

    splits = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(docs)
    splits = [s for s in splits if s.page_content.strip()]
    if not splits:
        raise ValueError("No readable text found. The PDF may be a scanned image (needs OCR).")
    store = InMemoryVectorStore.from_documents(splits, get_embeddings())
    return store, len(docs), len(splits)


def to_lc_messages(msgs, limit=10):
    out = []
    for m in msgs[-limit:]:
        out.append(HumanMessage(m["content"]) if m["role"] == "user" else AIMessage(m["content"]))
    return out


# ---------- state ----------
st.session_state.setdefault("messages", [])
st.session_state.setdefault("index", None)
st.session_state.setdefault("index_key", None)

# ---------- sidebar ----------
with st.sidebar:
    st.header("⚙️ Setup")
    api_key = st.text_input(
        "Groq API key",
        type="password",
        value=secret("GROQ_API_KEY"),
        help="Free key from console.groq.com",
    )
    models = list_models(api_key) if api_key else FALLBACK_MODELS
    model = st.selectbox(
        "Model", models, index=models.index(DEFAULT_MODEL) if DEFAULT_MODEL in models else 0
    )
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)
    top_k = st.slider("Passages retrieved", 2, 10, 4)

    st.divider()
    st.header("📄 Documents")
    files = st.file_uploader("Upload PDF(s)", type="pdf", accept_multiple_files=True)

    if files:
        key = hashlib.md5(b"".join(f.getvalue() for f in files)).hexdigest()
        if key != st.session_state.index_key:
            try:
                with st.spinner("Reading and indexing your PDFs…"):
                    store, n_pages, n_chunks = build_index(files)
                st.session_state.index = store
                st.session_state.index_key = key
                st.session_state.stats = (len(files), n_pages, n_chunks)
                st.session_state.messages = []  # new documents -> new conversation
            except Exception as e:
                st.session_state.index = None
                st.session_state.index_key = None
                st.error(f"Could not process PDF: {e}")
        if st.session_state.index is not None:
            nf, npg, nch = st.session_state.stats
            st.success(f"Indexed {nf} file(s) · {npg} pages · {nch} chunks")
    else:
        st.session_state.index = None
        st.session_state.index_key = None

    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---------- main ----------
st.markdown(
    '<div class="hero"><h1>🤖 InsightBot</h1>'
    "<p>Upload PDFs and chat with their content — answers come with page sources.</p></div>",
    unsafe_allow_html=True,
)

if not api_key:
    st.info("👈 Enter your Groq API key in the sidebar to begin.")
    st.stop()
if st.session_state.index is None:
    st.info("👈 Upload one or more PDFs in the sidebar to start chatting.")
    st.stop()

for m in st.session_state.messages:
    with st.chat_message(m["role"], avatar="🧑" if m["role"] == "user" else "🤖"):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander("Sources"):
                for s in m["sources"]:
                    st.caption(f"**{s['file']}** · page {s['page']}")
                    st.write(s["text"])

question = st.chat_input("Ask something about your PDFs…")
if question:
    history = to_lc_messages(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(question)

    with st.chat_message("assistant", avatar="🤖"):
        try:
            llm = ChatGroq(api_key=api_key, model=model, temperature=temperature)

            # 1) make the question standalone using chat history
            standalone = question
            if history:
                condense = ChatPromptTemplate.from_messages(
                    [("system", CONDENSE_PROMPT), MessagesPlaceholder("chat_history"), ("human", "{input}")]
                )
                standalone = (condense | llm | StrOutputParser()).invoke(
                    {"chat_history": history, "input": question}
                ).strip() or question

            # 2) retrieve
            hits = st.session_state.index.similarity_search(standalone, k=top_k)
            context = "\n\n".join(d.page_content for d in hits)

            # 3) answer (streamed)
            qa = ChatPromptTemplate.from_messages(
                [("system", QA_PROMPT), MessagesPlaceholder("chat_history"), ("human", "{input}")]
            )
            answer = st.write_stream(
                (qa | llm | StrOutputParser()).stream(
                    {"context": context, "chat_history": history, "input": question}
                )
            )

            sources = [
                {
                    "file": d.metadata.get("source", "pdf"),
                    "page": int(d.metadata.get("page", 0)) + 1,
                    "text": d.page_content[:400] + ("…" if len(d.page_content) > 400 else ""),
                }
                for d in hits
            ]
            with st.expander("Sources"):
                for s in sources:
                    st.caption(f"**{s['file']}** · page {s['page']}")
                    st.write(s["text"])

            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )
        except Exception as e:
            st.session_state.messages.pop()  # drop the unanswered question
            msg = str(e)
            if "401" in msg or "invalid_api_key" in msg.lower():
                st.error("Invalid Groq API key.")
            elif "model" in msg.lower() and ("decommissioned" in msg.lower() or "not found" in msg.lower()):
                st.error(f"Model `{model}` isn't available any more. Pick another one in the sidebar.")
            else:
                st.error(f"Something went wrong: {msg}")
