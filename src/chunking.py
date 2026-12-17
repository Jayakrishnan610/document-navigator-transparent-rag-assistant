
from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import pymupdf


BASE_DIR = Path(__file__).resolve().parent.parent
PDF_DIR = BASE_DIR / "dataset" / "pdfs"

pdf_files = list(PDF_DIR.glob("*.pdf"))

documents = []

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


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)


for index, chunk in enumerate(chunks, start=1):
    chunk.metadata["chunk_id"] = f"chunk_{index:03d}"


print(f"PDF files: {len(pdf_files)}")
print(f"Pages processed: {len(documents)}")
print(f"Chunks created: {len(chunks)}")

if chunks:
    print("\nFirst chunk metadata:")
    print(chunks[0].metadata)
