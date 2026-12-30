
import os
import json
import re
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate


# PATHS
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_FILE = Path(__file__).resolve().parent / "test_dataset.json"

load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("GROQ_API_KEY")

if not API_KEY:
    raise ValueError("GROQ_API_KEY is missing from .env")


# LOAD PDFS
print("Loading PDF documents...")

loader = DirectoryLoader(
    str(DATA_DIR),
    glob="**/*.pdf",
    loader_cls=PyMuPDFLoader
)

docs = loader.load()

if not docs:
    raise ValueError("No PDF documents found in data folder.")

print(f"Loaded {len(docs)} PDF pages.")


# TEXT SPLITTING
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=270
)

chunks = splitter.split_documents(docs)

print(f"Created {len(chunks)} chunks.")


# GROQ MODEL
llm = ChatGroq(
    model="qwen/qwen3.8-27b",
    api_key=API_KEY,
    temperature=0
)


# PROMPT
prompt = ChatPromptTemplate.from_template("""
You are an expert test-question generator.

Use ONLY the provided PDF context.

Generate ONE clear question and its correct reference answer.

Rules:
1. The answer must be explicitly present in the context.
2. Do not use external knowledge.
3. Do not invent information.
4. Return valid JSON only.

Required format:
{{
    "question": "Write question here",
    "ground_truth": "Write correct answer here"
}}

PDF CONTEXT:
{context}
""")


# GENERATE TEST CASES
MAX_TESTS = 10

test_cases = []
seen_questions = set()

for chunk in chunks:

    if len(test_cases) >= MAX_TESTS:
        break

    if len(chunk.page_content.strip()) < 100:
        continue

    print(f"Generating test {len(test_cases) + 1}...")

    try:
        response = (prompt | llm).invoke({
            "context": chunk.page_content
        })

        output = str(response.content).strip()

        match = re.search(r"\{.*\}", output, re.DOTALL)

        if not match:
            print("Invalid JSON. Skipping chunk.")
            continue

        data = json.loads(match.group())

        question = str(data.get("question", "")).strip()
        ground_truth = str(data.get("ground_truth", "")).strip()

        if not question or not ground_truth:
            continue

        if question.lower() in seen_questions:
            continue

        seen_questions.add(question.lower())

        test_cases.append({
            "question": question,
            "ground_truth": ground_truth
        })

    except Exception as error:
        print(f"Generation failed for this chunk: {error}")


# SAVE DATASET
if not test_cases:
    raise RuntimeError("No test cases were generated.")

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    json.dump(test_cases, file, indent=4, ensure_ascii=False)

print("\nTEST GENERATION COMPLETED")
print(f"Total test cases: {len(test_cases)}")
print(f"Saved to: {OUTPUT_FILE}")
