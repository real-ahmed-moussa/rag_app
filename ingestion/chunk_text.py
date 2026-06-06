from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_with_metadata(
    text: str,
    source: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list[Document]:
    """Split text into overlapping chunks, tagging each with source and index.

    Returns a list of LangChain Document objects.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    return [
        Document(page_content=chunk, metadata={"source": source, "chunk_id": i})
        for i, chunk in enumerate(splitter.split_text(text))
    ]


def split_parent_child(
    pages: list[dict],
    source: str,
    child_tokens: int = 220,
    overlap_tokens: int = 40,
) -> list[Document]:
    """Split page-level text into child chunks with hierarchical metadata.

    Each chunk carries:
    - doc_id:    unique chunk id  (source::pN::cM)
    - parent_id: page-level id   (source::pN)
    - page:      page number (1-based)
    - source:    original filename
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=child_tokens,
        chunk_overlap=overlap_tokens,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    docs: list[Document] = []
    for p in pages:
        page_no = p["page_number"]
        parent_id = f"{source}::p{page_no}"
        for i, chunk in enumerate(splitter.split_text(p["text"] or "")):
            docs.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "doc_id": f"{parent_id}::c{i}",
                        "parent_id": parent_id,
                        "source": source,
                        "page": page_no,
                    },
                )
            )
    return docs
