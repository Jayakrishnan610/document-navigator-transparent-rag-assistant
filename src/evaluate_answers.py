
import csv
from pathlib import Path

from rag_pipeline import answer_question


# Locate project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Evaluation dataset
CSV_PATH = BASE_DIR / "dataset" / "eval_set.csv"


# Load evaluation questions
with open(CSV_PATH, "r", encoding="utf-8-sig", newline="") as file:

    reader = csv.DictReader(file)
    evaluation_data = list(reader)


print("Total evaluation questions:", len(evaluation_data))


# Evaluation counters
total_questions = 0
matched_answers = 0


# Test one question first
for item in evaluation_data:

    question_id = item["id"]
    question = item["question"]
    expected_phrase = item["gold_key_phrase"]

    # Generate answer using existing RAG pipeline
    result = answer_question(question)

    print("\n" + "=" * 70)
    print("Question ID:", question_id)
    print("Question:", question)

    print("\nExpected Key Phrase:")
    print(expected_phrase)

    total_questions += 1

    # Check whether answer was successfully generated
    if result["status"] == "success":

        generated_answer = result["answer"]

        print("\nGenerated Answer:")
        print(generated_answer)

        # Basic case-insensitive string matching

        expected_phrase = (expected_phrase.replace("–", "-").replace("—", "-"))

        generated_answer = (generated_answer.replace("–", "-").replace("—", "-"))
        if expected_phrase.lower() in generated_answer.lower():

            print("\nEvaluation: MATCH")
            matched_answers += 1

        else:

            print("\nEvaluation: NO MATCH")

    else:

        print("\nGenerated Answer: Not available")
        print("RAG Status:", result["status"])

        if "best_score" in result:
            print("Best Distance Score:", result["best_score"])

        if "threshold" in result:
            print("Threshold:", result["threshold"])

        if "evidence_status" in result:
            print("Evidence Status:", result["evidence_status"])

        print("Evaluation: NO MATCH")


# Calculate answer match percentage
if total_questions > 0:

    match_percentage = (matched_answers / total_questions) * 100

    print("\n========== ANSWER EVALUATION ==========")

    print("Total Questions:", total_questions)
    print("Matched Answers:", matched_answers)
    print("Unmatched Answers:", total_questions - matched_answers)

    print(f"Answer Match Percentage: {match_percentage:.2f}%")
