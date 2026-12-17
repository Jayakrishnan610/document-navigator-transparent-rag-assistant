
import json
from pathlib import Path

import pandas as pd

from rag_pipeline import answer_question


BASE_DIR = Path(__file__).resolve().parent.parent

eval_path = BASE_DIR / "dataset" / "eval_set.csv"
reference_path = BASE_DIR / "evaluation" / "reference_answers.csv"
output_path = BASE_DIR / "evaluation" / "ragas_dataset.csv"


# Load and match the evaluation questions with their reference answers
eval_df = pd.read_csv(eval_path, encoding="utf-8-sig")
reference_df = pd.read_csv(reference_path, encoding="utf-8-sig")

merged_df = pd.merge(
    eval_df,
    reference_df[["id", "reference"]],
    on="id",
    how="inner",
    validate="one_to_one"
)

if len(merged_df) != len(eval_df):
    raise ValueError("Some evaluation questions are missing reference answers.")

print(f"Evaluation questions: {len(merged_df)}")


ragas_data = []

MAX_QUESTIONS = None  # Set to a number to process only a few questions

if MAX_QUESTIONS is not None:
    merged_df = merged_df.head(MAX_QUESTIONS)


for _, row in merged_df.iterrows():

    question = row["question"]

    print(f"\nProcessing question: {row['id']}")
    print(f"Question: {question}")

    result = answer_question(question)

    answer = result.get("answer", result.get("message", ""))

    contexts = [
        source["content"]
        for source in result.get("sources", [])
        if source.get("content")
    ]

    ragas_data.append({
        "id": row["id"],
        "question": question,
        "answer": answer,
        "contexts": json.dumps(contexts, ensure_ascii=False),
        "reference": row["reference"],
        "status": result["status"],
        "gold_citation": row["gold_citation"]
    })

    print(f"Status: {result['status']}")
    print(f"Retrieved contexts: {len(contexts)}")


ragas_df = pd.DataFrame(ragas_data)


ragas_df.to_csv(output_path, index=False, encoding="utf-8-sig")


print("\n========== RAGAS DATA PREPARATION ==========")
print(f"Processed questions: {len(ragas_df)}")
print(f"Successful answers: {(ragas_df['status'] == 'success').sum()}")
print(f"Saved to: {output_path}")
