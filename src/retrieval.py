from pathlib import Path
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

# Initialize embedding model

embedding_model = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

# Load existing FAISS database

BASE_DIR = Path(__file__).resolve().parent.parent

vector_store_path = BASE_DIR / "vector_db"

vector_store = FAISS.load_local(
    str(vector_store_path),
    embedding_model,
    allow_dangerous_deserialization=True
)

def retrieve_documents(question, k=3):

    results = vector_store.similarity_search_with_score(
        question,
        k=k
    )

    return results