import os

from PyPDF2 import PdfReader


def extract_text_from_pdfs(pdf_folder: str) -> dict[str, str]:
    """Extract full text from every PDF in pdf_folder.

    Returns:
        {"file_1.pdf": "text_1", "file_2.pdf": "text_2"}
    """
    text_data = {}
    for file in os.listdir(pdf_folder):
        if file.endswith(".pdf"):
            path = os.path.join(pdf_folder, file)
            reader = PdfReader(path)
            full_text = "\n".join(
                page.extract_text() for page in reader.pages if page.extract_text()
            )
            text_data[file] = full_text
    return text_data


def extract_text_with_pages(pdf_folder: str) -> dict[str, list[dict]]:
    """Extract text page-by-page from every PDF in pdf_folder.

    Returns:
        {"file.pdf": [{"page_number": 1, "text": "..."}, ...]}
    """
    data = {}
    for file in os.listdir(pdf_folder):
        if not file.endswith(".pdf"):
            continue
        path = os.path.join(pdf_folder, file)
        reader = PdfReader(path)
        pages = []
        for i, page in enumerate(reader.pages, start=1):
            txt = page.extract_text() or ""
            if txt.strip():
                pages.append({"page_number": i, "text": txt})
        if pages:
            data[file] = pages
    return data
