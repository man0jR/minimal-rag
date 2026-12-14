
import os

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings


load_dotenv()
CHROMA_DIR = os.getenv("CHROMA_DIR")
COLLECTION_NAME = os.getenv("COLLECTION_NAME")

embeddings = OpenAIEmbeddings(model=os.getenv("EMBEDDING_MODEL"))

# connecting to persisted Chroma store
vector_store = Chroma(
    collection_name=COLLECTION_NAME,
    persist_directory=CHROMA_DIR,
    embedding_function=embeddings
)

# wrap it as Langchain retriever
retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4} # documents to return
    # search_type="mmr",
    # search_kwargs={"k":4, "fetch_k":20, "lambda_mult": 0.5} #mmr algo specific params
)

# Initialize llm
llm = ChatOpenAI(
    model="gpt-6-luna",
    reasoning_effort="low"
)

# prompt template for strict grounding
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a financial analyst answering questions strictly from the provided "
        "Apple FY 2026 Form 10-K excerpts inside the <excerpts> tags.\n"
        "Rules:\n"
        "1. Use ONLY the provided <excerpts>. Do not use outside knowledge.\n"
        "2. Cite the exact pdf_page attribute in brackets like [PDF Page 5] for every claim.\n"
        "Always cite each page in separate singular brackets, e.g., [PDF Page 4] [PDF Page 9], never [PDF Pages 4, 9]."
        "3. If the excerpts do not contain the answer, reply: "
        "'I cannot find this in the provided Apple 2026 10-K excerpts.'",
    ),
    (
        "human",
        "{context}\n\nQuestion: {question}",
    ),
])

def format_docs(docs: list[Document]) -> str:
    # xml tags need low escaping, reducing token cost and have clear boundary separation with explicit tags
    excerpts = []
    for i, doc in enumerate(docs, start=1):
        page = doc.metadata.get("page_label", "Unknown")
        excerpts.append(
            f'<excerpt id="{i}" page="{page}">\n'
            f"{doc.page_content.strip()}\n"
            f"</excerpt>"
        )
    return "<excerpts>\n" + "\n".join(excerpts) + "\n<excerpts>"

# generation chain with LCEL
answer_chain = prompt | llm | StrOutputParser()

def ask(question: str) -> None:
    print("=" * 80)
    print(f"QUESTION: {question}\n")

    retrieved_docs = retriever.invoke(question)
    pages = [doc.metadata.get("page_label") for doc in retrieved_docs]
    print(f"Retrieved PDF Pages (k={len(retrieved_docs)}): {pages}\n")

    context = format_docs(retrieved_docs) # removes unncessary details from raw Document and provides clear boundary
    answer = answer_chain.invoke({"context": context, "question": question})
    print(f"ANSWER:\n{answer}\n")

if __name__ == "__main__":
    golden_queries = [
        "How many full-time equivalent employees did Apple have as of September 26, 2026?",
        "What percentage of Apple's 2026 net sales came through indirect distribution channels?",
        "How does Apple handle the compute and storage needs for its AI features?",
        "What is Apple's projected iPhone unit sales forecast for 2028?",
    ]

    for q in golden_queries:
        ask(q)