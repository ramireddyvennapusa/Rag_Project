# 🤖 RAG AI Agent — PostgreSQL + pgvector + Gemini

A modular, beginner-friendly **Retrieval-Augmented Generation (RAG)** project built with:

| Component | Technology |
|---|---|
| **Embeddings** | HuggingFace `sentence-transformers/all-MiniLM-L6-v2` (local, free) |
| **Vector Store** | PostgreSQL + pgvector |
| **Answer Generation** | Google Gemini API (`gemini-1.5-flash`) |
| **Configuration** | `python-dotenv` + `.env` file |

---

## 📁 Project Structure

```
Rag_Project/
├── data/
│   └── sample.txt              ← Your documents go here
│
├── config/
│   └── settings.py             ← All settings loaded from .env
│
├── db/
│   ├── connection.py           ← psycopg2 connection factory
│   ├── schema.py               ← pgvector setup + table creation
│   └── operations.py           ← insert & cosine similarity search
│
├── embeddings/
│   └── embedding_model.py      ← Local HuggingFace embeddings (no API!)
│
├── ingestion/
│   ├── loader.py               ← Load TXT / PDF / DOCX files
│   ├── splitter.py             ← Chunk text with overlap
│   └── ingest_pipeline.py      ← Orchestrates the full ingestion flow
│
├── retrieval/
│   └── retriever.py            ← Embed query → similarity search → context
│
├── generation/
│   ├── prompt_builder.py       ← Build structured context + question prompt
│   └── generator.py            ← Gemini API call (ONLY external API call)
│
├── utils/
│   └── logger.py               ← Reusable logging utility
│
├── main.py                     ← Interactive CLI query loop
├── add_data.py                 ← Offline ingestion script
├── requirements.txt
└── .env                        ← Your credentials (never commit this!)
```

---

## 🚀 Quick Start

### 1️⃣ Prerequisites

- **Python 3.9+**
- **PostgreSQL 14+** with the **pgvector** extension installed
- A **Google Gemini API key** (free at [aistudio.google.com](https://aistudio.google.com))

#### Install pgvector (if not already installed)

Follow the [official pgvector instructions](https://github.com/pgvector/pgvector#installation) for your platform.

On Windows with the PostgreSQL installer, you can use Stack Builder.

#### Create the database

```sql
-- Run in psql or pgAdmin
CREATE DATABASE rag_db;
```

---

### 2️⃣ Configure your `.env` file

Edit the `.env` file in the project root:

```env
GEMINI_API_KEY=your_actual_gemini_api_key_here
DB_NAME=rag_db
DB_USER=postgres
DB_PASSWORD=your_postgres_password
DB_HOST=localhost
DB_PORT=5432

# Optional overrides
CHUNK_SIZE=500
CHUNK_OVERLAP=50
TOP_K=5
```

---

### 3️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

> The first run will download the `all-MiniLM-L6-v2` model (~90 MB). Subsequent runs use the cached model.

---

### 4️⃣ Ingest documents (OFFLINE step)

```bash
# Ingest all files in data/
python add_data.py

# Or ingest a specific file
python add_data.py data/my_document.pdf
```

This will:
1. Set up the PostgreSQL schema (pgvector + documents table)
2. Load your documents (TXT, PDF, DOCX supported)
3. Split them into overlapping chunks
4. Generate embeddings locally (HuggingFace)
5. Store everything in PostgreSQL

---

### 5️⃣ Ask questions (ONLINE step)

```bash
# Interactive mode (recommended)
python main.py

# Single question mode
python main.py --once "What is Retrieval-Augmented Generation?"
```

---

## 💬 Interactive CLI Commands

| Command | Description |
|---|---|
| *(any question)* | Ask a question from your documents |
| `top <n>` | Change retrieval to top-n chunks (e.g. `top 3`) |
| `clear` | Clear the terminal screen |
| `help` | Show available commands |
| `exit` / `quit` | Exit the application |

---

## 🔄 How It Works

### Offline (Ingestion)
```
Document Files
    ↓ loader.py        (load TXT/PDF/DOCX)
    ↓ splitter.py      (chunk with overlap)
    ↓ embedding_model  (HuggingFace, LOCAL)
    ↓ db/operations.py (INSERT into PostgreSQL)
```

### Online (Query)
```
User Question
    ↓ embedding_model  (embed query, LOCAL)
    ↓ similarity_search (cosine distance in pgvector)
    ↓ prompt_builder   (context + question → prompt)
    ↓ generator.py     (Gemini API → answer)
    ↓ Print answer
```

---

## ⚙️ Configuration Reference

| Variable | Default | Description |
|---|---|---|
| `GEMINI_API_KEY` | *(required)* | Google Gemini API key |
| `DB_NAME` | `rag_db` | PostgreSQL database name |
| `DB_USER` | `postgres` | PostgreSQL username |
| `DB_PASSWORD` | *(required)* | PostgreSQL password |
| `DB_HOST` | `localhost` | PostgreSQL host |
| `DB_PORT` | `5432` | PostgreSQL port |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | HuggingFace model |
| `CHUNK_SIZE` | `500` | Characters per chunk |
| `CHUNK_OVERLAP` | `50` | Overlap between chunks |
| `TOP_K` | `5` | Chunks retrieved per query |

---

## 🎁 Bonus Features

- ✅ **Multi-format support**: TXT, PDF, DOCX
- ✅ **Configurable chunking**: via `.env` or CLI
- ✅ **Top-k parameter**: change at runtime with `top <n>`
- ✅ **CLI loop**: interactive multi-turn Q&A
- ✅ **Single-query mode**: `python main.py --once "..."`

---

## 🛠️ Troubleshooting

**`could not connect to server`**
→ Make sure PostgreSQL is running and credentials in `.env` are correct.

**`extension "vector" is not available`**
→ pgvector is not installed. See [pgvector installation](https://github.com/pgvector/pgvector).

**`No relevant documents found`**
→ Run `python add_data.py` first to populate the database.

**`RESOURCE_EXHAUSTED` from Gemini**
→ You've hit the free tier rate limit. Wait a minute and try again.

**Model download is slow**
→ The ~90 MB HuggingFace model only downloads once; it's cached after that.
