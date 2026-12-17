from retrieval import retrieve_documents

question = "What is the purpose of chunk overlap?"

results = retrieve_documents(question,k=3)

context = "\n\n".join(
    document.page_content
    for document, score in results
)

print(context)

print("\nTotal retrieved chunks:", len(results))

print("\nContext length:", len(context))