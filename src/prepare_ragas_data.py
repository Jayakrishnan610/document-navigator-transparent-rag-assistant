
import pandas as pd
import json
from pathlib import Path

from rag_pipeline import answer_question


# Get project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Input file paths
eval_path = BASE_DIR / "dataset" / "eval_set.csv"
reference_path = BASE_DIR / "evaluation" / "reference_answers.csv"

# Output file path
output_path = BASE_DIR / "evaluation" / "ragas_dataset.csv"


# Step 1: Load evaluation datasets
eval_df = pd.read_csv(eval_path)
reference_df = pd.read_csv(reference_path)

# Match questions and reference answers using ID
merged_df = pd.merge(
    eval_df,
    reference_df[["id", "reference"]],
    on="id",
    how="inner",
    validate="one_to_one"
)

if len(merged_df) != len(eval_df):
    raise ValueError("Some evaluation questions are missing reference answers.")

print("Total evaluation questions:", len(merged_df))


# Step 2: Generate answers and collect contexts

ragas_data = []

# Start with one question to test the pipeline.
# Change to None after the test succeeds to process all questions.
MAX_QUESTIONS = None  # Set to None to process all questions

if MAX_QUESTIONS is not None:
    merged_df = merged_df.head(MAX_QUESTIONS)

for _, row in merged_df.iterrows():

    question = row["question"]

    print("\nProcessing:", row["id"])
    print("Question:", question)

    # Run the existing RAG pipeline
    result = answer_question(question)

    # Get generated answer or fallback message
    answer = result.get("answer", result.get("message", ""))

    # Extract retrieved document contents
    contexts = [
        source["content"]
        for source in result.get("sources", [])
        if source.get("content")
    ]

    # Store evaluation data
    ragas_data.append({
        "id": row["id"],
        "question": question,
        "answer": answer,
        "contexts": json.dumps(contexts, ensure_ascii=False),
        "reference": row["reference"],
        "status": result["status"],
        "gold_citation": row["gold_citation"]
    })

    print("Status:", result["status"])
    print("Number of contexts:", len(contexts))


# Step 3: Convert collected data into DataFrame
ragas_df = pd.DataFrame(ragas_data)


# Step 4: Save evaluation dataset
ragas_df.to_csv(output_path, index=False, encoding="utf-8-sig")

print("\n========== RAGAS DATA PREPARATION ==========")
print("Total processed questions:", len(ragas_df))
print("Successful answers:", (ragas_df["status"] == "success").sum())
print("Output saved to:", output_path)
