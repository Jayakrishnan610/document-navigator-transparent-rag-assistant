from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

load_dotenv()
embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

text = "Python is a programming language."
vector = embedding_model.embed_query(text)

print("Data type:", type(vector))
print("Number of dimensions:", len(vector))
print("First five values:", vector[:5])