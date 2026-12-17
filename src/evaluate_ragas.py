
import asyncio
import json
from pathlib import Path

import pandas as pd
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


load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "evaluation" / "ragas_dataset.csv"

df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")


client = AsyncOpenAI()

llm = llm_factory(
    "gpt-4o-mini",
    client=client
)

embeddings = embedding_factory(
    "openai",
    model="text-embedding-3-small",
    client=client
)


# Set up the evaluation metrics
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


print("\n========== RAGAS METRICS ==========")

for metric in metrics:
    print(f"{metric.name}: Ready")


async def evaluate_dataset():

    results = []

    print("\n========== RAGAS EVALUATION ==========")
    print(f"Total questions: {len(df)}")

    for index, row in df.iterrows():

        question_id = row["id"]
        question = row["question"]
        answer = row["answer"]
        contexts = json.loads(row["contexts"])
        reference = row["reference"]

        print(f"\nProcessing {question_id} ({index + 1}/{len(df)})")

        faithfulness_result = await faithfulness.ascore(
            user_input=question,
            response=answer,
            retrieved_contexts=contexts
        )

        relevancy_result = await answer_relevancy.ascore(
            user_input=question,
            response=answer
        )

        precision_result = await context_precision.ascore(
            user_input=question,
            reference=reference,
            retrieved_contexts=contexts
        )

        recall_result = await context_recall.ascore(
            user_input=question,
            reference=reference,
            retrieved_contexts=contexts
        )

        correctness_result = await answer_correctness.ascore(
            user_input=question,
            response=answer,
            reference=reference
        )

        question_result = {
            "id": question_id,
            "faithfulness": faithfulness_result.value,
            "answer_relevancy": relevancy_result.value,
            "context_precision": precision_result.value,
            "context_recall": recall_result.value,
            "answer_correctness": correctness_result.value
        }

        results.append(question_result)

        print(f"Faithfulness: {faithfulness_result.value}")
        print(f"Answer relevancy: {relevancy_result.value}")
        print(f"Context precision: {precision_result.value}")
        print(f"Context recall: {recall_result.value}")
        print(f"Answer correctness: {correctness_result.value}")


    results_df = pd.DataFrame(results)

    output_path = BASE_DIR / "evaluation" / "ragas_results.csv"

    results_df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )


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

    print("\nAverage scores:")
    print(average_scores.round(4))

    print(f"\nQuestions evaluated: {len(results_df)}")
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    asyncio.run(evaluate_dataset())
