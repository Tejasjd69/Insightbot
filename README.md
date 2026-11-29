# 🤖 InsightBot

Chat with your PDFs. Upload one or more documents, ask questions in plain English, and get answers grounded in the document text, with page-level sources.

**Live demo:** https://insightbot-3x71.onrender.com

## Overview

InsightBot is a Retrieval-Augmented Generation (RAG) chatbot built with LangChain, Groq and Streamlit. It splits your PDFs into chunks, converts them to embeddings, finds the passages most relevant to each question, and passes only those passages to an LLM. The model is told to answer from that context only and to say so when the answer isn't in the document.

## Features

- **Multi-PDF upload and chat:** ask questions across one or several PDFs at once.
- **Grounded answers with sources:** every answer has a *Sources* expander showing the file name, page number and the matching passage.
- **Follow-up questions:** the bot remembers the conversation and rewrites follow-ups such as "what about the second one?" into standalone questions before searching.
- **Streaming responses:** answers appear word by word in a chat interface.
- **Model picker:** the sidebar lists the chat models currently available to your Groq key, so a retired model never breaks the app.
- **Tunable retrieval:** adjust temperature and the number of passages retrieved from the sidebar.
- **Friendly errors:** clear messages for an invalid key, an unavailable model, or a scanned (image-only) PDF.

## Architecture

```mermaid
flowchart LR
    U["User (browser)"] --> UI["Streamlit UI<br/>sidebar + chat"]

    subgraph Indexing ["Indexing (once per upload)"]
        direction TB
        P["PDF files"] --> R["pypdf<br/>extract text per page"]
        R --> S["RecursiveCharacterTextSplitter<br/>1000 chars, 200 overlap"]
        S --> E["HuggingFace embeddings<br/>all-MiniLM-L6-v2"]
        E --> V[("In-memory<br/>vector store")]
    end

    subgraph Answering ["Answering (every question)"]
        direction TB
        Q["Question + chat history"] --> C["Condense to<br/>standalone question"]
        C --> RT["Similarity search<br/>top-k chunks"]
        RT --> PR["Prompt:<br/>context + history + question"]
        PR --> L["Groq LLM<br/>openai/gpt-oss-120b"]
        L --> A["Streamed answer<br/>+ sources"]
    end

    UI -->|"upload"| P
    UI -->|"ask"| Q
    V --> RT
    A --> UI
```

### Request flow

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit
    participant VS as Vector store
    participant LLM as Groq LLM

    User->>UI: Enter API key, upload PDFs
    UI->>UI: Extract text, split, embed
    UI->>VS: Store chunk embeddings
    User->>UI: Ask a question
    UI->>LLM: Rewrite as standalone question (if there is history)
    LLM-->>UI: Standalone question
    UI->>VS: Similarity search (top-k)
    VS-->>UI: Relevant chunks + page numbers
    UI->>LLM: Context + history + question
    LLM-->>UI: Streamed answer
    UI-->>User: Answer + Sources
```

### Components

| Layer | Technology | Role |
|---|---|---|
| Interface | Streamlit | Sidebar setup, file upload, chat UI, streaming |
| PDF parsing | pypdf | Extracts text page by page |
| Chunking | LangChain `RecursiveCharacterTextSplitter` | 1000-character chunks, 200 overlap |
| Embeddings | Hugging Face `all-MiniLM-L6-v2` | Turns chunks and questions into vectors |
| Vector store | LangChain `InMemoryVectorStore` | Fast similarity search, no database to run |
| LLM | Groq API (default `openai/gpt-oss-120b`) | Writes the final answer from retrieved context |
| Orchestration | `langchain-core` | Prompts, message history, output parsing |

## Project structure

```
Insightbot/
├── app.py                  # Streamlit app (UI + RAG pipeline)
├── eval_bot.py             # Optional script to test accuracy and groundedness
├── requirements.txt
├── README.md
├── .gitignore
└── .streamlit/
    ├── config.toml         # Theme and upload limit
    └── secrets.toml.example
```

## Usage

1. **Add your Groq API key** in the sidebar. You can get a free key at [console.groq.com](https://console.groq.com).
2. **Upload one or more PDFs.** The app shows how many pages and chunks were indexed.
3. **Ask questions** in the chat box and open *Sources* to check where each answer came from.
4. **Ask follow-ups** freely. Use **Clear chat** to start over; uploading different PDFs also starts a fresh conversation.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

To avoid typing the key each time, copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and add your key, or set the `GROQ_API_KEY` environment variable.

## Deploy on Streamlit Community Cloud

1. Push the project to a GitHub repository (do not commit `secrets.toml` or `__pycache__`).
2. Go to [share.streamlit.io](https://share.streamlit.io), click **New app**, and select your repo, branch and `app.py`.
3. Under **Advanced settings → Secrets**, add:
   ```toml
   GROQ_API_KEY = "gsk_your_key_here"
   ```
4. Click **Deploy**. The first build takes a few minutes because it installs PyTorch.

> **Memory tip:** the free tier has about 1 GB of RAM. If the app runs out of memory, add `--extra-index-url https://download.pytorch.org/whl/cpu` as the first line of `requirements.txt` to install the smaller CPU-only PyTorch.

## Configuration

| Setting | Where | Default |
|---|---|---|
| `GROQ_API_KEY` | Sidebar, env var, or Streamlit secrets | none |
| `GROQ_MODEL` | Env var or Streamlit secrets | `openai/gpt-oss-120b` |
| Temperature | Sidebar | 0.2 |
| Passages retrieved (top-k) | Sidebar | 4 |

Groq retires models from time to time, so choose a model from the sidebar or set `GROQ_MODEL` instead of editing the code.

## Evaluating answer quality

`eval_bot.py` measures retrieval hit rate, answer accuracy, groundedness and correct refusals on your own PDF:

```bash
export GROQ_API_KEY=gsk_...
python eval_bot.py my.pdf cases.json
```

See the docstring at the top of the script for the `cases.json` format.

## Limitations

- Scanned PDFs (images without text) need OCR first.
- Tables and multi-column layouts may be extracted poorly.
- Broad questions such as "summarize the whole document" only see the top-k retrieved chunks.
- The vector store lives in memory, so documents must be re-uploaded after the app restarts.
