
import json
import sys
from pathlib import Path

import pandas as pd
from datasets import Dataset
from dotenv import load_dotenv


# PATHS
BASE_DIR = Path(__file__).resolve().parent.parent
EVALUATION_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(BASE_DIR))

load_dotenv(BASE_DIR / ".env")

DATASET_FILE = EVALUATION_DIR / "test_dataset.json"


# IMPORT YOUR EXISTING RAG PIPELINE
from rag_hybrid_pipeline import rag, llm, embeddings


# RAGAS IMPORTS
from ragas import evaluate

from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

from ragas.metrics import (
    Faithfulness,
    AnswerRelevancy,
    AnswerCorrectness,
    LLMContextPrecisionWithReference,
    LLMContextRecall
)


# LOAD TEST DATASET
print("Loading test dataset...")

if not DATASET_FILE.exists():
    raise FileNotFoundError(
        "test_dataset.json not found. Run generate_tests.py first."
    )

with open(DATASET_FILE, "r", encoding="utf-8") as file:
    test_cases = json.load(file)

if not test_cases:
    raise ValueError("Test dataset is empty.")

print(f"Loaded {len(test_cases)} test cases.")


# RUN RAG PIPELINE
questions = []
answers = []
contexts = []
ground_truths = []

for index, test in enumerate(test_cases, start=1):

    question = test["question"]
    ground_truth = test["ground_truth"]

    print(f"\nRunning test {index}/{len(test_cases)}")
    print(f"Question: {question}")

    try:
        docs, context, answer = rag(question)

        retrieved_contexts = [
            doc.page_content
            for doc in docs
            if doc.page_content.strip()
        ]

        if not retrieved_contexts:
            retrieved_contexts = [context] if context.strip() else [""]

        questions.append(question)
        answers.append(answer)
        contexts.append(retrieved_contexts)
        ground_truths.append(ground_truth)

        print(f"Answer: {answer}")

    except Exception as error:
        print(f"Test failed: {error}")


if not questions:
    raise RuntimeError("No RAG tests completed successfully.")


# CREATE RAGAS DATASET
dataset = Dataset.from_dict({
    "question": questions,
    "answer": answers,
    "contexts": contexts,
    "ground_truth": ground_truths
})


# REUSE EXISTING LLM AND EMBEDDINGS
evaluator_llm = LangchainLLMWrapper(llm)

evaluator_embeddings = LangchainEmbeddingsWrapper(
    embeddings
)


# FIVE RAGAS METRICS
metrics = [
    Faithfulness(),
    AnswerRelevancy(),
    AnswerCorrectness(),
    LLMContextPrecisionWithReference(),
    LLMContextRecall()
]


# RUN EVALUATION
print("\nStarting RAGAS evaluation...")

results = evaluate(
    dataset=dataset,
    metrics=metrics,
    llm=evaluator_llm,
    embeddings=evaluator_embeddings,
    raise_exceptions=False
)


# CONVERT RESULTS
results_df = results.to_pandas()

# SAVE CSV
csv_path = EVALUATION_DIR / "evaluation_results.csv"

results_df.to_csv(
    csv_path,
    index=False,
    encoding="utf-8-sig"
)


# CALCULATE AVERAGE SCORES
metric_columns = results_df.select_dtypes(
    include="number"
).columns

average_scores = results_df[metric_columns].mean()

print("\n" + "=" * 55)
print("RAGAS EVALUATION RESULTS")
print("=" * 55)

for metric, score in average_scores.items():
    print(f"{metric}: {score:.4f}")


# SAVE JSON
json_path = EVALUATION_DIR / "evaluation_results.json"

report = {
    "total_tests": len(questions),
    "average_scores": {
        metric: float(score)
        for metric, score in average_scores.items()
    }
}

with open(json_path, "w", encoding="utf-8") as file:
    json.dump(report, file, indent=4)


print("\nEVALUATION COMPLETED SUCCESSFULLY")
print(f"CSV: {csv_path}")
print(f"JSON: {json_path}")
