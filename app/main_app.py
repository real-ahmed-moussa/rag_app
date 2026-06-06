from fastapi import FastAPI
from pydantic import BaseModel

from generation.generate_answer import generate_answer


app = FastAPI(
    title="PDF RAG API",
    description="Question-answering over ingested PDF documents via hybrid BM25 + FAISS retrieval.",
    version="1.0.0",
)


class QueryRequest(BaseModel):
    question: str


@app.get("/")
def root():
    return {"message": "PDF RAG API is running. POST a question to /ask."}


@app.post("/ask")
def ask_question(request: QueryRequest):
    """Return an AI-generated answer grounded in the indexed PDF documents."""
    answer = generate_answer(request.question)
    return {"question": request.question, "answer": answer}
