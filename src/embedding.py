from chunking import chunks
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding_model = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

texts = [chunk.page_content for chunk in chunks]

embedded_list = embedding_model.embed_documents(texts)

# print("\nTotal embeddings:", len(embedded_list))
# print("Dimensions:", len(embedded_list[0]))

# # Inspect first embedding
# print("\nFirst embedding:")
# print(embedded_list[0][:5])

# # Check its data type
# print("\nEmbedding data type:")
# print(type(embedded_list[0]))

# # Check total values in first embedding
# print("\nValues in first embedding:")
# print(len(embedded_list[0]))

# # Verify chunk and embedding mapping
# print("\nFirst chunk ID:", chunks[0].metadata["chunk_id"])

# print("Source PDF:", chunks[0].metadata["source"])

# print("Embedding dimensions:", len(embedded_list[0]))