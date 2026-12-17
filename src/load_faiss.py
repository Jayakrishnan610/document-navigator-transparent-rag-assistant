
from pathlib import Path
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()


embedding_model = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

BASE_DIR = Path(__file__).resolve().parent.parent
vector_store_path = BASE_DIR / "vector_db"


vector_store = FAISS.load_local(
    str(vector_store_path),
    embedding_model,
    allow_dangerous_deserialization=True
)


print(f"FAISS index loaded successfully.")
print(f"Total vectors: {vector_store.index.ntotal}")


question = "What is the purpose of chunk overlap?"

query_embedding = embedding_model.embed_query(question)

print(f"\nQuery embedding dimensions: {len(query_embedding)}")


results_with_scores = vector_store.similarity_search_with_score(
    question,
    k=3
)

print("\nRetrieved chunks:")

for document, score in results_with_scores:
    print(f"\nChunk ID: {document.metadata['chunk_id']}")
    print(f"Source: {document.metadata['source']}")
    print(f"Distance score: {score:.4f}")


# Compare retrieval results for different K values
for k in [1, 3, 5]:

    results = vector_store.similarity_search_with_score(
        question,
        k=k
    )

    print(f"\nTop {k} results:")

    for document, score in results:
        print(
            f"{document.metadata['chunk_id']} | "
            f"Distance: {score:.4f}"
        )
