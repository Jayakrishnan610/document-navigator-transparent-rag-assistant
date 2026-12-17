
from langchain_text_splitters import RecursiveCharacterTextSplitter


text = (
    "Artificial Intelligence is transforming the world through automation and intelligent systems. "
    "Machine Learning enables computers to learn patterns from data without being explicitly programmed. "
    "Deep Learning uses artificial neural networks to solve complex problems. "
    "Natural Language Processing helps computers understand and process human language. "
    "Computer Vision allows machines to analyze and understand images and videos."
)


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 150,
    chunk_overlap =30
)

chunks = text_splitter.split_text(text)

print("total chunk :",len(chunks))

for i , chunk in enumerate(chunks):
    print(f" \n chunk {i+1} :")
    print(chunk)
    print("Chareters :",len(chunk))