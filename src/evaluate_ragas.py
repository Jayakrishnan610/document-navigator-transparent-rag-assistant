
from pathlib import Path
import pandas as pd
import json

from dotenv import load_dotenv
from openai import AsyncOpenAI

from ragas.llms import llm_factory
from ragas.embeddings.base import embedding_factory

from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    AnswerCorrectness
)

# Load environment variables
load_dotenv()

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "evaluation" / "ragas_dataset.csv"

# Load RAGAS dataset
df = pd.read_csv(DATA_PATH)

# Configure OpenAI client
client = AsyncOpenAI()

# Configure evaluation LLM
llm = llm_factory(
    "gpt-4o-mini",
    client=client
)

# Configure evaluation embeddings
embeddings = embedding_factory(
    "openai",
    model="text-embedding-3-small",
    client=client
)


# Initialise RAGAS metrics

faithfulness = Faithfulness(llm=llm)

answer_relevancy = AnswerRelevancy(
    llm=llm,
    embeddings=embeddings
)

context_precision = ContextPrecision(llm=llm)

context_recall = ContextRecall(llm=llm)

answer_correctness = AnswerCorrectness(
    llm=llm,
    embeddings=embeddings
)

metrics = [
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
    answer_correctness
]

print("\n========== METRIC INITIALISATION ==========")

for metric in metrics:
    print(f"{metric.name}: Initialised successfully")



import asyncio

async def evaluate_dataset():

    results = []

    print("\n========== FULL RAGAS EVALUATION ==========")
    print("Total questions:", len(df))

    for index, row in df.iterrows():

        question_id = row["id"]
        question = row["question"]
        answer = row["answer"]
        contexts = json.loads(row["contexts"])
        reference = row["reference"]

        print(f"\nProcessing {question_id} ({index + 1}/{len(df)})")

        # 1. Faithfulness
        faithfulness_result = await faithfulness.ascore(
            user_input=question,
            response=answer,
            retrieved_contexts=contexts
        )

        # 2. Answer Relevancy
        relevancy_result = await answer_relevancy.ascore(
            user_input=question,
            response=answer
        )

        # 3. Context Precision
        precision_result = await context_precision.ascore(
            user_input=question,
            reference=reference,
            retrieved_contexts=contexts
        )

        # 4. Context Recall
        recall_result = await context_recall.ascore(
            user_input=question,
            reference=reference,
            retrieved_contexts=contexts
        )

        # 5. Answer Correctness
        correctness_result = await answer_correctness.ascore(
            user_input=question,
            response=answer,
            reference=reference
        )

        # Store results
        question_result = {
            "id": question_id,
            "faithfulness": faithfulness_result.value,
            "answer_relevancy": relevancy_result.value,
            "context_precision": precision_result.value,
            "context_recall": recall_result.value,
            "answer_correctness": correctness_result.value
        }

        results.append(question_result)

        print("Faithfulness:", faithfulness_result.value)
        print("Answer Relevancy:", relevancy_result.value)
        print("Context Precision:", precision_result.value)
        print("Context Recall:", recall_result.value)
        print("Answer Correctness:", correctness_result.value)

    # Convert results into DataFrame
    results_df = pd.DataFrame(results)

    # Save individual scores
    output_path = BASE_DIR / "evaluation" / "ragas_results.csv"

    results_df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    # Calculate average scores
    print("\n========== FINAL RAGAS RESULTS ==========")

    average_scores = results_df[
        [
            "faithfulness",
            "answer_relevancy",
            "context_precision",
            "context_recall",
            "answer_correctness"
        ]
    ].mean()

    print("\nAverage Scores:")
    print(average_scores.round(4))

    print("\nTotal questions evaluated:", len(results_df))
    print("Results saved to:", output_path)


if __name__ == "__main__":
    asyncio.run(evaluate_dataset())




