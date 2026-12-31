import os

from dotenv import load_dotenv
from openai import OpenAI

from retriever.query_retriever import retrieve_docs

load_dotenv()

VECTORSTORE_DIR = "vectorstores/faiss_topic"


def _build_prompt(query: str, retrieved_docs: list) -> str:
    context = "\n\n".join(
        f"Source: {doc.metadata['source']}\nContent: {doc.page_content}"
        for doc in retrieved_docs
    )
    return (
        "You are a knowledgeable assistant specialized in scientific research.\n"
        "Answer questions based solely on the provided context from internal documents.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\n\n"
        "Answer concisely and accurately based ONLY on the context above. "
        "If the answer is not in the context, say "
        '"I don\'t have that information from the provided documents."'
    )


def generate_answer(
    query: str,
    persist_path: str = VECTORSTORE_DIR,
    k: int = 5,
    model: str = "gpt-6-luna",
) -> str:
    """Retrieve relevant passages and generate a grounded answer via OpenAI.

    Returns the model's answer string, or a fallback message if no documents
    were retrieved.
    """
    retrieved_docs = retrieve_docs(query, persist_path, k=k)
    if not retrieved_docs:
        return "No relevant documents found."

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "You are a helpful assistant for scientific domain experts.",
            },
            {"role": "user", "content": _build_prompt(query, retrieved_docs)},
        ],
        reasoning_effort="none",
        temperature=0.2,
        max_completion_tokens=500,
    )
    return response.choices[0].message.content


if __name__ == "__main__":
    user_query = "When was Galileo born and when did he die?"
    answer = generate_answer(user_query)
    print("\nAnswer:", answer)
