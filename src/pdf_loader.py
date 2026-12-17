
from pathlib import Path
from langchain_core.documents import Document
import pymupdf

# project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# PDF folder path
PDF_DIR = BASE_DIR / "dataset" / "pdfs"

pdf_files = list(PDF_DIR.glob("*.pdf"))

documents = []
# open PDF
print("Total pdf files :",len(pdf_files))

for pdf_path in pdf_files:
    doc = pymupdf.open(pdf_path)

    print("PDF Name:", pdf_path.name)
    print("Total Pages:", len(doc))

    for page_number, page in enumerate(doc, start=1):
        
        text = page.get_text()

        document = Document(
                page_content= text,
                metadata = {
                    "source" : pdf_path.name,
                    "page" : page_number
                }
            )

        documents.append(document)
        print(f"\n----- Page {page_number} -----")
        print(text)


    doc.close()

print("Total documents:", len(documents))

print(documents[0].page_content)
print(documents[0].metadata)