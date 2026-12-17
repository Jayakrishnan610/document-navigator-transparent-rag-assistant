
import csv
from pathlib import Path

from retrieval import retrieve_documents


BASE_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = BASE_DIR / "dataset" / "eval_set.csv"


# Load the evaluation questions
with open(CSV_PATH, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)
    evaluation_data = list(reader)
    


print(f"Evaluation questions: {len(evaluation_data)}")

hits_at_3 = 0
hits_at_5 = 0


for item in evaluation_data:

    question_id = item["id"]
    question = item["question"]
    gold_citation = item["gold_citation"]

    # Get the expected PDF filename
    gold_filename = gold_citation.split(":")[0]

    results = retrieve_documents(question, k=5)

    print("\n" + "=" * 70)
    print(f"Question ID: {question_id}")
    print(f"Question: {question}")
    print(f"Expected source: {gold_citation}")

    print("\nRetrieved documents:")

    gold_rank = None

    for rank, (document, score) in enumerate(results, start=1):

        source = document.metadata.get("source", "")
        source_filename = str(source).replace("\\", "/").split("/")[-1]

        if source_filename == gold_filename and gold_rank is None:
            gold_rank = rank

        print(f"\nRank: {rank}")
        print(f"Source: {source_filename}")
        print(f"Page: {document.metadata.get('page')}")
        print(f"Chunk ID: {document.metadata.get('chunk_id')}")
        print(f"Distance score: {float(score):.4f}")

    if gold_rank is not None:

        if gold_rank <= 3:
            hits_at_3 += 1

        if gold_rank <= 5:
            hits_at_5 += 1

    print(f"Expected source rank: {gold_rank}")
    print(f"Found in top 5: {'Yes' if gold_rank is not None else 'No'}")


total_questions = len(evaluation_data)

hit_rate_at_3 = (hits_at_3 / total_questions) * 100
hit_rate_at_5 = (hits_at_5 / total_questions) * 100


print("\n========== RETRIEVAL EVALUATION ==========")
print(f"Total questions: {total_questions}")
print(f"Hit Rate@3: {hit_rate_at_3:.2f}%")
print(f"Hit Rate@5: {hit_rate_at_5:.2f}%")
print("\nRetrieval evaluation completed.")
