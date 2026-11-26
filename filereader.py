from pathlib import Path
from collections.abc import Sequence
from langchain_core.documents import Document
from pypdf import PdfReader


def read_pdf(file_path: str | Path) -> str:
    """
    Reads a PDF file and returns its text content.

    Args:
        file_path (str): The path to the PDF file.

    Returns:
        str: The text content of the PDF file.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"The file {file_path} does not exist.")

    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return "\n".join(text.splitlines())  # Normalize line breaks


def read_multiple_pdfs(file_paths: Sequence[str | Path]) -> list[Document]:
    """
    Reads multiple PDF files and returns their text content as a list of Document objects.

    Args:
        file_paths (List[str]): A list of paths to the PDF files.

    Returns:
        List[Document]: A list of Document objects containing the text content of each PDF file.
    """
    documents = []
    for file_path in file_paths:
        path_obj = Path(file_path)
        text = read_pdf(path_obj)
        documents.append(Document(page_content=text, metadata={"source": str(path_obj)}))
    return documents
