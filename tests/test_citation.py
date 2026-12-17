
from retrieval import retrieve_documents

question = "What is the purpose of chunk overlap?"

results = retrieve_documents(question, k=3)

print("\nANSWER SOURCES\n")

for index, (document, score) in enumerate(results, start=1):

    source = document.metadata.get("source")
    page = document.metadata.get("page")
    chunk_id = document.metadata.get("chunk_id")

    print(f"[{index}] {source}")
    print(f"    Page: {page}")
    print(f"    Chunk ID: {chunk_id}")

    print()
