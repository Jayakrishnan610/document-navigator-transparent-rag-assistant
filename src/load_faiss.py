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

print("Total vectors:", vector_store.index.ntotal)

stored_documents = vector_store.docstore._dict

print("Total documents:", len(stored_documents))

first_document = list(stored_documents.values())[0]

print("\nFirst document metadata:")
print(first_document.metadata)

question = "What is the purpose of chunk overlap?"

query_embedding = embedding_model.embed_query(question)

print("\nQuery embedding generated successfully!")

print("Embedding dimensions:", len(query_embedding))

# Perform similarity search

# results = vector_store.similarity_search(
#     question,
#     k=3
# )

# print("\nRetrieved Documents:")

# for document in results:
#     print("\nContent:", document.page_content)
#     print("Metadata:", document.metadata)


results_with_scores = vector_store.similarity_search_with_score(
    question,
    k=3
)

print("\nRetrieved Documents with Scores:")

for document, score in results_with_scores:
    print("\nChunk ID:", document.metadata["chunk_id"])
    print("Distance Score:", score)



# Top-K Retrieval Experiment

for k in [1, 3, 5]:

    results = vector_store.similarity_search_with_score(
        question,
        k=k
    )

    print(f"\nTop-{k} Retrieval Results:")

    for document, score in results:

        print(
            document.metadata["chunk_id"],
            "| Distance:",
            round(score, 4)
        )