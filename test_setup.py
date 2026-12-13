from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

load_dotenv()

# embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vector = embeddings.embed_query("Apple fiscal year 2026 revenue")

print(f"Embeddings vector dimensions: {len(vector)}")
print(f"Vector embeddings: {vector}")