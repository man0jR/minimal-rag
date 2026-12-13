from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

PDF_PATH = Path("data/apple-10K-Q4-2026-as-filed.pdf")

def load_pdf_as_document(path: Path, extraction_mode: str = "plain") -> list[Document]:

    reader = PdfReader(str(PDF_PATH))
    total_pages = len(reader.pages)
    page_number_offset = 2

    return [
        Document(
            page_content = page.extract_text(extraction_mode=extraction_mode) or "",
            metadata={
                "source": str(path),
                "page": page_idx,
                "page_label": page_idx - page_number_offset, # matching page numbers from the document, removing initial pages
                "total_pages": total_pages
            }
        ) for page_idx, page in enumerate(reader.pages)
    ]

docs = load_pdf_as_document(PDF_PATH, "plain")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200, # 20% overlap
    add_start_index = True # Tracks exact character offset within the page
)

chunks = text_splitter.split_documents(docs)

lengths = [len(c.page_content) for c in chunks]
print(f"Pages loaded: {len(docs)} -> Total chunks: {len(chunks)}")
print(f"Chunk length -> min: {min(lengths)}, max: {max(lengths)}, avg: {sum(lengths) // len(lengths)}\n")

# 3. Inspect overlap between two consecutive chunks on the same page
for i in range(len(chunks) - 1):
    if chunks[i].metadata["page"] == chunks[i + 1].metadata["page"] == 7:
        print("=== OVERLAP CHECK (Page 8, Consecutive Chunks) ===")
        print(f"Chunk {i} END   (start_index={chunks[i].metadata['start_index']}):\n...{chunks[i].page_content[-220:]}\n")
        print(f"Chunk {i+1} START (start_index={chunks[i+1].metadata['start_index']}):\n{chunks[i+1].page_content[:220]}...\n")
        break

# 4. Golden Set Fact Verification: check that key facts aren't cut in half
golden_keywords = [
    "full-time equivalent",
    "indirect distribution",
    "cloud service",
]

print("=== GOLDEN SET BOUNDARY CHECK ===")
for kw in golden_keywords:
    matches = [c for c in chunks if kw.lower() in c.page_content.lower()]
    print(f"\nKeyword: '{kw}' -> found in {len(matches)} chunk(s)")
    if matches:
        # print(matches[0]) # contains the full chunk
        sample = matches[0]
        print(f"  Page {sample.metadata['page_label']} | start_index={sample.metadata['start_index']} | len={len(sample.page_content)}")
        print(f"  Snippet: {sample.page_content[:350].replace(chr(10), ' ')}...")