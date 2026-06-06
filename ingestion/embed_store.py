import os

from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings


def embed_and_store(
    documents,
    persist_path: str = "faiss_index",
    api_key: str = None,
) -> FAISS:
    """Embed documents with OpenAI and persist a FAISS index to disk.

    Returns the FAISS vectorstore object.
    """
    if not api_key:
        raise ValueError("OpenAI API key must be provided to embed_and_store")

    embedding_model = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=api_key,
    )
    vectorstore = FAISS.from_documents(documents, embedding_model)
    os.makedirs(persist_path, exist_ok=True)
    vectorstore.save_local(persist_path)
    print(f"FAISS index saved at: {persist_path}")
    return vectorstore
