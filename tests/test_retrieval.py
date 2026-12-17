from retrieval import retrieve_documents

question = "What is the capital of Japan?"

results = retrieve_documents(question,k=3)

print("\n========== RETRIEVAL RESULTS ==========\n")

for index, (document, score) in enumerate(results, start=1):

    print(f"Result: {index}")
    print(f"Source: {document.metadata.get('source')}")
    print(f"Page: {document.metadata.get('page')}")
    print(f"Chunk ID: {document.metadata.get('chunk_id')}")
    print(f"Distance Score: {score:.4f}")

    print("\nRetrieved Text:")
    print(document.page_content)

    print("-" * 60)


# Preliminary retrieval threshold
threshold = 1.5241

# Get the distance of the first retrieved result
best_score = results[0][1]

print("\n========== CONFIDENCE CHECK ==========\n")

print(f"Best Distance Score: {best_score:.4f}")
print(f"Threshold: {threshold}")

if best_score <= threshold:
    print("Retrieval Status: Potentially Sufficient")
else:
    print("Retrieval Status: Potentially Insufficient")
