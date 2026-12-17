
import csv
from pathlib import Path

from rag_pipeline import answer_question


BASE_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = BASE_DIR / "dataset" / "eval_set.csv"


# Load the evaluation questions
with open(CSV_PATH, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)
    evaluation_data = list(reader)


print(f"Evaluation questions: {len(evaluation_data)}")


total_questions = 0
matched_answers = 0


for item in evaluation_data:

    question_id = item["id"]
    question = item["question"]
    expected_phrase = item["gold_key_phrase"]

    result = answer_question(question)

    print("\n" + "=" * 70)
    print(f"Question ID: {question_id}")
    print(f"Question: {question}")

    print("\nExpected key phrase:")
    print(expected_phrase)

    total_questions += 1

    if result["status"] == "success":

        generated_answer = result["answer"]

        print("\nGenerated answer:")
        print(generated_answer)

        # Normalize dash characters before comparing
        expected_phrase = expected_phrase.replace("–", "-").replace("—", "-")
        generated_answer = generated_answer.replace("–", "-").replace("—", "-")

        if expected_phrase.lower() in generated_answer.lower():

            print("\nResult: Match")
            matched_answers += 1

        else:

            print("\nResult: No match")

    else:

        print("\nGenerated answer: Not available")
        print(f"RAG status: {result['status']}")

        if "best_score" in result:
            print(f"Best distance score: {result['best_score']}")

        if "threshold" in result:
            print(f"Threshold: {result['threshold']}")

        if "evidence_status" in result:
            print(f"Evidence status: {result['evidence_status']}")

        print("Result: No match")


if total_questions > 0:

    match_percentage = (matched_answers / total_questions) * 100

    print("\n========== ANSWER EVALUATION ==========")
    print(f"Total questions: {total_questions}")
    print(f"Matched answers: {matched_answers}")
    print(f"Unmatched answers: {total_questions - matched_answers}")
    print(f"Answer match percentage: {match_percentage:.2f}%")
