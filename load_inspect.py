import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from pypdf import PdfReader
load_dotenv()
PDF_PATH = Path(os.getenv("PDF_PATH"))

def load_pdf_as_document(path: Path, extraction_mode:str = "plain") -> list[Document]:

    reader = PdfReader(str(path))
    total_pages = len(reader.pages)
    docs: list[Document] = []
    page_number_offset = 2
    for page_idx, page in enumerate(reader.pages):
        text = page.extract_text(extraction_mode=extraction_mode) or ""

        docs.append( 
            Document(
            page_content=text,
            metadata={
                "source": str(path),
                "page": page_idx,
                "page_label": page_idx - page_number_offset, # matching page numbers from the document, removing initial pages
                "total_pages": total_pages
            }
        ) )

    return docs

docs = load_pdf_as_document(PDF_PATH, extraction_mode="plain")

# 1. High-level stats
lengths = [len(d.page_content) for d in docs]
empty_pages = [d.metadata["page_label"] for d in docs if len(d.page_content.strip()) < 50]

print(f"Total Documents (pages): {len(docs)}")
print(f"Characters per page -> min: {min(lengths)}, max: {max(lengths)}, avg: {sum(lengths) // len(lengths)}")
print(f"Nearly empty pages (<50 chars): {empty_pages}\n")

# 2. Inspect a specific page (e.g., index 7 = PDF page 8, where Business/Employees usually sits)
sample = docs[24]
print("--- SAMPLE METADATA ---")
print(sample.metadata)
print("\n--- SAMPLE CONTENT ---")
print(sample.page_content)


