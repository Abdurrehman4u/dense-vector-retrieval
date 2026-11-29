# Dense Vector FastAPI RAG

An independent RAG application for the supplied ISO 27001 PDF. It extracts and chunks the PDF, embeds the passages locally with Sentence Transformers, ranks them by cosine similarity, then uses Groq to write an answer from the selected excerpts.

## API and retrieval

Generation calls Groq's Chat Completions API using the model in `.env` (`GROQ_MODEL`). Retrieval uses the local `sentence-transformers/all-MiniLM-L6-v2` embedding model from `.env`; it does not call an embedding API or use a hosted vector database.

## Setup and run

Use Python 3.10 or newer:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m app.ingest
uvicorn app.main:app --reload --port 8001
```

Before running, put your permitted copy of the PDF at `data/iso27001.pdf`; the PDF is excluded from Git, so each clone must provide its own copy. The embedding model downloads on first use if it is not already cached. Open `http://127.0.0.1:8001/docs`. The index is stored in `data/index.json`; the PDF, index, and copied `.env` stay local and are excluded from Git.

`GET /health` reports the loaded chunk count. `POST /query` accepts `{"query":"What is required for information security risk assessment?","top_k":4}` and returns a grounded answer with page excerpts.

## Test

```powershell
python -m unittest discover -s tests -v
```

The tests check vector ranking and Groq request construction without making a network call. The ingestion command builds the index from the supplied PDF.
