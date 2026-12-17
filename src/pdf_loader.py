
from pathlib import Path
from langchain_core.documents import Document
import pymupdf


BASE_DIR = Path(__file__).resolve().parent.parent
PDF_DIR = BASE_DIR / "dataset" / "pdfs"

pdf_files = list(PDF_DIR.glob("*.pdf"))

documents = []

print(f"Found {len(pdf_files)} PDF files.")

for pdf_path in pdf_files:
    doc = pymupdf.open(pdf_path)

    print(f"\nReading: {pdf_path.name}")
    print(f"Pages: {len(doc)}")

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

print(f"\nTotal pages extracted: {len(documents)}")
