# minimal-rag

A minimal Retrieval-Augmented Generation (RAG) exploration project for indexing and querying Apple's FY 2026 Form 10-K PDF using LangChain, OpenAI embeddings, `pypdf`, and ChromaDB.

## Stack

- **Python:** `>=3.14` (managed with `uv`)
- **PDF Parsing & Splitting:** `pypdf`, `langchain-text-splitters` (`RecursiveCharacterTextSplitter`)
- **Embeddings:** `langchain-openai` (`text-embedding-3-small`)
- **Vector Store:** `langchain-chroma` / ChromaDB (`hnsw:space: cosine`)

## Project Structure

- `ingest.py` — Loads the PDF, splits pages into `1000`-character chunks (`200` overlap), prepends an entity/document context header (`Apple Inc.(also referred as The Company) FY 2026 Form 10-K | PDF Page: ...`), and upserts embeddings into a persistent Chroma collection in batches of `50`.
- `query.py` — Runs similarity search (`k=3`) against the Chroma collection on four golden test queries (exact fact, percentage, semantic, and negative/out-of-scope).
- `debug_chroma.py` — Inspects collection count, distance metric (`hnsw:space`), document substring hits, and sample query results.
- `load_inspect.py` — Checks PDF page extraction stats (character counts, empty pages, sample page content).
- `split_verify.py` — Verifies chunk overlap and boundary integrity for key facts.
- `test_setup.py` — Smoke-tests `OpenAIEmbeddings` connectivity and vector dimensions.

## Configuration

Set the following variables in `.env`:

```env
OPENAI_API_KEY=...
PDF_PATH=data/apple-10K-Q4-2026-as-filed.pdf
CHROMA_DIR=./chroma_db
COLLECTION_NAME=apple-10K-Q4-2026
EMBEDDING_MODEL=text-embedding-3-small
```

## Usage

1. Index the PDF into Chroma (run this first on a fresh `./chroma_db` so the collection is initialized with `cosine` distance):

   ```bash
   uv run python ingest.py
   ```

2. Run the golden query suite:

   ```bash
   uv run python query.py
   ```

3. Optional debugging / inspection:

   ```bash
   uv run python debug_chroma.py
   ```
