
from pathlib import Path
from langchain_community.vectorstores import FAISS
from embedding import chunks, embedded_list, embedding_model


text_embeddings = [
    (chunk.page_content, embedding)
    for chunk, embedding in zip(chunks, embedded_list)
]

metadatas = [chunk.metadata for chunk in chunks]


vector_store = FAISS.from_embeddings(
    text_embeddings=text_embeddings,
    embedding=embedding_model,
    metadatas=metadatas
)


print("FAISS index created successfully.")
print(f"Total vectors stored: {vector_store.index.ntotal}")


BASE_DIR = Path(__file__).resolve().parent.parent
vector_store_path = BASE_DIR / "vector_db"

vector_store_path.mkdir(exist_ok=True)

vector_store.save_local(str(vector_store_path))

print("FAISS index saved successfully.")
print(f"Location: {vector_store_path}")
