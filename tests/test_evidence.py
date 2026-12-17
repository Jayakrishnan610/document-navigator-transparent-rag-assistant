
from prompt import evidence_prompt
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

context = """
Chunk overlap is a technique used
during text splitting.
"""

question = "What is the purpose of chunk overlap?"

formatted_prompt = evidence_prompt.invoke({
    "context": context,
    "question": question
})

response = llm.invoke(formatted_prompt)

print("\n========== EVIDENCE VALIDATION ==========\n")
print(response.content)
