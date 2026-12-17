
import csv
from pathlib import Path

from retrieval import retrieve_documents


# Locate the project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Evaluation dataset path
CSV_PATH = BASE_DIR / "dataset" / "eval_set.csv"


# Load evaluation questions
with open(CSV_PATH, "r", encoding="utf-8", newline="") as file:

    reader = csv.DictReader(file)
    evaluation_data = list(reader)


print("Total evaluation questions:", len(evaluation_data))

hits_at_3 = 0
hits_at_5 = 0
# Retrieve top 5 chunks for every question
for item in evaluation_data:

    question_id = item["id"]
    question = item["question"]
    gold_citation = item["gold_citation"]

    # Extract expected PDF filename
    gold_filename = gold_citation.split(":")[0]

    # Retrieve top 5 documents
    results = retrieve_documents(question, k=5)

    print("\n" + "=" * 70)
    print("Question ID:", question_id)
    print("Question:", question)
    print("Expected Source:", gold_citation)

    print("\nRetrieved Documents:")

    gold_found = False
    gold_rank = None

    for rank, (document, score) in enumerate(results, start=1):

        source = document.metadata.get("source", "")
        source_filename = str(source).replace("\\", "/").split("/")[-1]

        if source_filename == gold_filename and gold_rank is None:
            gold_rank = rank

        print(f"\nRank: {rank}")
        print("Source:", source_filename)
        print("Page:", document.metadata.get("page"))
        print("Chunk ID:", document.metadata.get("chunk_id"))
        print("Distance Score:", f"{float(score):.4f}")

    gold_found = gold_rank is not None

    if gold_rank is not None:

        if gold_rank <= 3:
            hits_at_3 += 1

        if gold_rank <= 5:
            hits_at_5 += 1

    print("Gold Source Rank:", gold_rank)
    print("Gold Source Found in Top 5:", gold_found)

total_questions = len(evaluation_data)

precision_at_3 = (hits_at_3 / total_questions) * 100
precision_at_5 = (hits_at_5 / total_questions) * 100

print("\n========== RETRIEVAL EVALUATION ==========")

print(f"Total Questions: {total_questions}")
print(f"Precision@3: {precision_at_3:.2f}%")
print(f"Precision@5: {precision_at_5:.2f}%")
print("\nEvaluation retrieval completed.")
