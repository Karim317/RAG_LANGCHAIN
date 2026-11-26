from collections.abc import Sequence

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


def build_vector_store(
    documents: Sequence[Document],
    *,
    embedding_model: str = "text-embedding-3-large",
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> tuple[InMemoryVectorStore, int]:
    """Split documents, embed the chunks, and return the populated index."""
    if not documents:
        raise ValueError("At least one document is required to build the index.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(list(documents))
    if not chunks:
        raise ValueError("The supplied documents did not contain any text to index.")

    vector_store = InMemoryVectorStore(
        embedding=OpenAIEmbeddings(model=embedding_model)
    )
    vector_store.add_documents(chunks)
    return vector_store, len(chunks)