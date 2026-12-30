# Hybrid RAG PDF Question-Answering System

A PDF-based question-answering system built using Python, LangChain, ChromaDB, Hugging Face embeddings, BM25, Multi-Query Retrieval, and FlashRank reranking.

I built this project to understand how different retrieval techniques can work together to improve the quality and relevance of answers generated from PDF documents.

The system retrieves relevant information from PDF files and uses an LLM to generate answers based on the retrieved context. It also includes a FastAPI backend, a Streamlit frontend, and a RAGAS evaluation pipeline.

## Project Overview

Traditional vector search mainly relies on semantic similarity. However, it does not always retrieve the most relevant information, especially when questions contain exact keywords, technical terms, or specific phrases.

To improve retrieval quality, I implemented a hybrid retrieval approach that combines multiple techniques:

- **Vector Search:** Finds semantically similar document chunks.
- **BM25:** Retrieves documents based on keyword relevance.
- **Ensemble Retrieval:** Combines vector and keyword search results.
- **Multi-Query Retrieval:** Generates alternative versions of a question to improve retrieval coverage.
- **FlashRank Reranking:** Reranks retrieved documents and selects the most relevant context.

The retrieved context is then passed to the language model, which generates an answer using the information available in the provided PDFs.

## System Architecture

```text
                 PDF Documents
                       |
                       v
                 PDF Loading
                       |
                       v
                Text Chunking
                       |
                       v
              Hugging Face Embeddings
                       |
                       v
                  ChromaDB
                       |
            -----------------------
            |                     |
            v                     v
        Vector Search          BM25 Search
            |                     |
            -----------+-----------
                       |
                       v
                Ensemble Retriever
                       |
                       v
               Multi-Query Retrieval
                       |
                       v
                FlashRank Reranking
                       |
                       v
                Relevant Context
                       |
                       v
                     LLM
                       |
                       v
                 Final Answer
                       |
                       v
              FastAPI + Streamlit
```

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| LangChain | RAG pipeline development |
| PyMuPDF | PDF document loading |
| Hugging Face | Text embeddings |
| BAAI/bge-small-en-v1.5 | Embedding model |
| ChromaDB | Vector database |
| BM25 | Keyword-based retrieval |
| EnsembleRetriever | Hybrid retrieval |
| MultiQueryRetriever | Query expansion |
| FlashRank | Document reranking |
| Groq | LLM inference |
| RAGAS | RAG evaluation |
| FastAPI | Backend API |
| Streamlit | Frontend and chatbot interface |
| Pydantic | API request and response validation |
| Python-dotenv | Environment variable management |

## Key Features

- Loads PDF documents from a data directory.
- Splits documents into smaller overlapping chunks.
- Generates embeddings using a Hugging Face embedding model.
- Stores document embeddings in ChromaDB.
- Combines semantic and keyword-based retrieval.
- Uses Multi-Query Retrieval to improve search coverage.
- Applies FlashRank to rerank retrieved documents.
- Generates answers using an LLM through Groq.
- Uses a custom prompt to restrict answers to the provided PDF context.
- Provides a REST API through FastAPI.
- Provides an interactive chatbot interface using Streamlit.
- Displays retrieved context alongside generated answers.
- Maintains conversation history during a session.
- Supports exporting conversations in JSON and TXT formats.
- Evaluates retrieval and answer quality using RAGAS.

## Retrieval Configuration

The following configurations are used in the current implementation:

| Component | Configuration |
|---|---|
| Chunk size | 1000 |
| Chunk overlap | 270 |
| Embedding model | BAAI/bge-small-en-v1.5 |
| Vector retriever | Top 4 |
| BM25 retriever | Top 4 |
| Ensemble weights | 0.5 / 0.5 |
| FlashRank model | ms-marco-MiniLM-L-12-v2 |
| Reranking output | Top 3 |

## RAG Evaluation

I evaluated the system using **RAGAS** to measure answer quality, relevance, correctness, and retrieval performance.

The evaluation pipeline uses a test dataset containing questions and reference answers generated from the PDF documents.

### Evaluation Results

| Evaluation Metric | Score |
|---|---:|
| Faithfulness | 100% |
| Answer Relevancy | 92.03% |
| Answer Correctness | 96.30% |
| LLM Context Precision with Reference | 100% |
| Context Recall | 100% |
| **Overall Average** | **97.27%** |

### Understanding the Results

- **Faithfulness – 100%:** The generated answers were fully supported by the retrieved context according to the evaluation.
- **Answer Relevancy – 92.03%:** The generated answers were highly relevant to the questions.
- **Answer Correctness – 96.30%:** The answers closely matched the reference answers.
- **Context Precision – 100%:** The retrieved context was relevant according to the evaluation.
- **Context Recall – 100%:** The retrieved context covered the information required by the reference answers.

**Overall average: 97.27%**

The overall average is the simple arithmetic mean of the five metric scores. These results represent the evaluated test dataset and do not guarantee the same performance on unseen questions or documents.

## Project Structure

```text
hybrid-rag-project/
│
├── data/
│   └── your_documents.pdf
│
├── evaluation/
│   ├── generate_tests.py
│   ├── evaluation.py
│   ├── test_dataset.json
│   ├── evaluation_results.csv
│   └── evaluation_results.json
│
├── rag_hybrid_pipeline.py
├── api.py
├── app.py
├── requirements.txt
├── .env
├── .env.example
├── .gitignore
└── README.md
```

The evaluation result files and test dataset are generated by the evaluation scripts. Their exact availability depends on whether you have run the evaluation pipeline.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/ai-by-mishkat/rag_pipeline_hybrid_search.git


```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Add your actual API key locally. Never upload your `.env` file to GitHub.

### 5. Add PDF Documents

Place your PDF documents inside the `data/` directory.

The RAG pipeline loads PDF files from this directory.

## Running the Project

The application uses FastAPI as the backend and Streamlit as the frontend. Both run separately and communicate through HTTP requests.

### 1. Run the FastAPI Backend

Open the first terminal and execute:

```bash
uvicorn api:app --reload
```

Backend:

```text
http://127.0.0.1:8000
```

FastAPI Swagger documentation:

```text
http://127.0.0.1:8000/docs
```

### 2. Run the Streamlit Frontend

Open another terminal in the project directory and execute:

```bash
streamlit run app.py
```

Frontend:

```text
http://localhost:8501
```

The Streamlit application communicates with the FastAPI backend to send questions and receive generated answers.

You can now interact with the chatbot and ask questions about your PDF documents.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API welcome endpoint |
| GET | `/health` | Health-check endpoint |
| POST | `/ask` | Ask a question about PDF documents |

### Example Request

**POST `/ask`**

```json
{
  "question": "What information is available in the documents?"
}
```

The API returns the question, generated answer, and retrieved context.

## RAG Evaluation Pipeline

The project includes two evaluation-related scripts.

### 1. Generate Test Dataset

```bash
python evaluation/generate_tests.py
```

This script:

- Loads PDF documents.
- Splits documents into chunks.
- Generates questions and reference answers.
- Creates a test dataset.
- Saves the generated dataset as `test_dataset.json`.

### 2. Evaluate the RAG Pipeline

```bash
python evaluation/evaluation.py
```

This script:

- Loads the generated test dataset.
- Runs questions through the RAG pipeline.
- Collects generated answers and retrieved contexts.
- Evaluates the results using RAGAS.
- Saves evaluation results in CSV and JSON formats.

## What I Learned

While developing this project, I gained practical experience with:

- Building an end-to-end Retrieval-Augmented Generation pipeline.
- Processing PDF documents and splitting text into chunks.
- Implementing semantic search and vector databases.
- Using BM25 for keyword-based retrieval.
- Combining multiple retrievers using ensemble retrieval.
- Improving retrieval coverage through Multi-Query Retrieval.
- Reranking documents using FlashRank.
- Connecting LLMs through Groq.
- Writing context-aware prompts for PDF question answering.
- Evaluating RAG applications using RAGAS.
- Building REST APIs using FastAPI.
- Developing interactive applications using Streamlit.
- Connecting a frontend to a backend API.
- Organizing Python projects into separate modules.

## Future Improvements

Some improvements I would like to explore:

- Persistent ChromaDB storage.
- Docker-based deployment.
- Better logging and error handling.
- Authentication for API endpoints.
- More comprehensive evaluation datasets.
- Retrieval latency and response-time evaluation.
- Deployment to a cloud platform.

## Author

**Mishkat**

GitHub: https://github.com/ai-by-mishkat

---

I developed this project as part of my practical work in Generative AI, LLM applications, and Retrieval-Augmented Generation. It helped me understand how different retrieval strategies can be combined to build more useful and reliable document question-answering applications.