
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from rag_hybrid_pipeline import rag

app = FastAPI(
    title="Hybrid RAG API",
    description="PDF Question Answering using Hybrid RAG",
    version="1.0.0"
)


class QuestionRequest(BaseModel):
    question: str


class AnswerResponse(BaseModel):
    question: str
    answer: str
    context: str


@app.get("/")
def home():
    return {
        "message": "Hybrid RAG API is running successfully!"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


@app.post("/ask", response_model=AnswerResponse)
def ask_question(request: QuestionRequest):

    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    try:
        docs, context, answer = rag(request.question)

        return AnswerResponse(
            question=request.question,
            answer=answer,
            context=context
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
