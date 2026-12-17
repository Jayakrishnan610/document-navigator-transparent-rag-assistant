
from chunking import chunks
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()


embedding_model = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

texts = [chunk.page_content for chunk in chunks]

embedded_list = embedding_model.embed_documents(texts)


print(f"Total embeddings: {len(embedded_list)}")

if embedded_list:
    print(f"Embedding dimensions: {len(embedded_list[0])}")
    print(f"First chunk ID: {chunks[0].metadata['chunk_id']}")
    print(f"Source PDF: {chunks[0].metadata['source']}")
