import os
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings



load_dotenv()

CHROMA_DIR=os.getenv("CHROMA_DIR")
COLLECTION_NAME=os.getenv("COLLECTION_NAME")

embeddings = OpenAIEmbeddings(model=os.getenv("EMBEDDING_MODEL"))

vector_store = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=CHROMA_DIR
)

golden_queries = [
    ("1. Exact Fact", "How many full-time equivalent employees did Apple have as of September 26, 2026?"),
    ("2. Percentage", "What percentage of Apple's 2026 net sales came through indirect distribution channels?"),
    ("3. Semantic", "How does Apple handle the compute and storage needs for its AI features?"),
    ("4. Negative", "What is Apple's projected iPhone unit sales forecast for 2028?"),
]

col = vector_store._collection
print("Collection metadata (check hnsw:space):", col.metadata)

for label, query in golden_queries:
    print("=" * 80)
    print(f"{label}: {query}\n")

    result = vector_store.similarity_search_with_score(query, k=3)

    for rank, (doc, distance) in enumerate(result, start=1):
        similarity = 1 - distance  # Convert cosine distance to intuitive 0..1 similarity
        snippet = doc.page_content[:300].replace("\n", " ")
        print(f"  Rank {rank} | Distance: {distance:.4f} (Sim: {similarity:.4f}) | PDF Page: {doc.metadata['page_label']}")
        print(f"  Snippet: {snippet}...\n")
