from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vector_store = Chroma(
    collection_name="apple-10K-Q4-2026",
    embedding_function=embeddings,
    persist_directory="./chroma_db",
)

# 1. Check total chunks & distance metric
col = vector_store._collection
print("Total vectors in Chroma:", col.count())
print("Collection metadata (check hnsw:space):", col.metadata)

# 2. Check if the employee chunk actually exists in Chroma
hits = col.get(where_document={"$contains": "full-time equivalent"})
print(f"\nChunks containing 'full-time equivalent': {len(hits['ids'])}")
for doc_id, meta, text in zip(hits["ids"], hits["metadatas"], hits["documents"]):
    print(f"  ID: {doc_id} | Page: {meta.get('page_label')} | Snippet: {text[:180].replace(chr(10), ' ')}...")

# 3. Search using ONLY the concept (no date) to test date-dominance
print("\n--- Query without date: 'How many full-time equivalent employees does Apple have?' ---")
for doc, dist in vector_store.similarity_search_with_score(
    "How many full-time equivalent employees does Apple have?", k=3
):
    print(f"  Dist: {dist:.4f} | Page: {doc.metadata['page_label']} | {doc.page_content[:160].replace(chr(10), ' ')}...")