

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

load_dotenv()
PDF_PATH = Path(os.getenv("PDF_PATH"))
CHROMA_DIR = os.getenv("CHROMA_DIR")
COLLECTION_NAME = os.getenv("COLLECTION_NAME")
BATCH_SIZE = 50


def load_and_split(path: Path) -> list[Document]:

    reader = PdfReader(str(path))
    page_number_offset = 2

    docs = [
        Document(
            page_content=page.extract_text(extraction_mode="plain") or "",
            metadata = {
                "source": str(path),
                "page": page_idx,
                "page_label": page_idx - page_number_offset
            }
        ) for page_idx, page in enumerate(reader.pages)
    ]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 1000,
        chunk_overlap = 200,
        add_start_index = True
    )

    chunks = splitter.split_documents(docs)

    # Prepend document context so every chunk carries the entity name to prevent Entity Dilution (Apple vs The Company)
    for c in chunks:
        header = f"Document: Apple Inc.(also referred as The Company) FY 2026 Form 10-K | PDF Page: {c.metadata['page_label']}\n"
        c.page_content = header + c.page_content

    return chunks

chunks = load_and_split(PDF_PATH)
print(f"Prepared {len(chunks)} chunks for indexing.")

embeddings = OpenAIEmbeddings(model=os.getenv("EMBEDDING_MODEL"))

# Initialize persistent Chroma collection using cosine distance
vector_store = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=CHROMA_DIR,
    collection_metadata={"hnsw:space": "cosine"}
)

# Deterministic IDs prevent duplicates if you re-run this script
ids = [f"p{c.metadata['page']}_idx{c.metadata['start_index']}" for c in chunks]

for i in range(0, len(chunks), BATCH_SIZE):
    batch_docs = chunks[i:i+BATCH_SIZE]
    batch_ids = ids[i:i+BATCH_SIZE]

    vector_store.add_documents(documents=batch_docs, ids=batch_ids)
    print(f"Indexed {min(i + BATCH_SIZE, len(chunks))}/{len(chunks)} chunks...")

print(f"\nDone! Persisted to '{CHROMA_DIR}'. Total stored vectors: {vector_store._collection.count()}")