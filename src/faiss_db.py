
from langchain_community.vectorstores import FAISS
from embedding import chunks, embedded_list, embedding_model
from pathlib import Path
# Prepare text and embedding pairs
text_embeddings = [
    (chunk.page_content, embedding)
    for chunk, embedding in zip(chunks, embedded_list)
]

# print("Total text-embedding pairs:", len(text_embeddings))

# print("First text:\n", text_embeddings[0][0])
# print("First embedding dimensions:", len(text_embeddings[0][1]))

# Extract metadata
metadatas = [chunk.metadata for chunk in chunks]

# Create FAISS vector store
vector_store = FAISS.from_embeddings(
    text_embeddings=text_embeddings,
    embedding=embedding_model,
    metadatas=metadatas
)

print("\nFAISS vector store created successfully!")
print("Total vectors stored:", vector_store.index.ntotal)

stored_documents = vector_store.docstore._dict


print("\nTotal documents stored :",len(stored_documents))

first_document = list(stored_documents.values())[0]

print("\nfirst document content :",first_document.page_content)
print("\nfirst document metadata :",first_document.metadata)



# Get project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Use existing vector_db folder
vector_store_path = BASE_DIR / "vector_db"

# Create folder if it doesn't exist
vector_store_path.mkdir(exist_ok=True)

# Save FAISS index
vector_store.save_local(str(vector_store_path))

print("\nFAISS index saved successfully!")
print("Saved location:", vector_store_path)