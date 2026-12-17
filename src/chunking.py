
from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import pymupdf


# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# PDF folder path
PDF_DIR = BASE_DIR / "dataset" / "pdfs"

# Get all PDF files
pdf_files = list(PDF_DIR.glob("*.pdf"))

# Store extracted documents
documents = []

# Extract text from PDFs
for pdf_path in pdf_files:
    doc = pymupdf.open(pdf_path)

    for page_number, page in enumerate(doc, start=1):
        text = page.get_text()

        document = Document(
            page_content=text,
            metadata={
                "source": pdf_path.name,
                "page": page_number
            }
        )

        documents.append(document)

    doc.close()


# Create text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

# Split documents into chunks
chunks = text_splitter.split_documents(documents)


# Generate unique IDs for chunks
for index, chunk in enumerate(chunks, start=1):
    chunk.metadata["chunk_id"] = f"chunk_{index:03d}"


# Final summary
# print("Total PDF files:", len(pdf_files))
# print("Total extracted documents:", len(documents))
# print("Total chunks:", len(chunks))

# print("\nFirst chunk metadata:")
# print(chunks[0].metadata)

# print("\nLast chunk metadata:")
# print(chunks[-1].metadata)
