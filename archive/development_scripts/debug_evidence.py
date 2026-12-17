
from rag_pipeline import answer_question


questions = [
    "When is Cash on Delivery available?",
    "What is a system prompt used for?"
]


for question in questions:

    result = answer_question(question)

    print("\n" + "=" * 70)
    print("QUESTION:", question)

    print("\nRAG STATUS:", result["status"])

    print("\nBEST DISTANCE SCORE:", result.get("best_score"))
    print("THRESHOLD:", result.get("threshold"))

    print("\nEVIDENCE STATUS:", result.get("evidence_status"))

    print("\n========== RETRIEVED CONTEXT ==========\n")

    for source in result.get("sources", []):

        print("Source:", source["source"])
        print("Page:", source["page"])
        print("Chunk ID:", source["chunk_id"])
        print("Distance:", source["distance_score"])

        print("\nContent:")
        print(source["content"])

        print("-" * 70)
