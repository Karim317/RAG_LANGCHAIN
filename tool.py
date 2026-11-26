import uuid
from collections.abc import Callable

from deepagents.backends import StateBackend
from langchain_core.tools import tool
from langchain_core.vectorstores import VectorStore


def create_search_tool(
    vector_store: VectorStore,
    backend: StateBackend,
    *,
    top_k: int = 4,
) -> Callable:
    """Create a tool that retrieves relevant chunks and stores them for agents."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    @tool(parse_docstring=True)
    def search_documentation(query: str) -> str:
        """Search indexed documents and save matching chunks for agent analysis.

        Args:
            query: Natural-language question or search terms.

        Returns:
            Paths to the retrieved chunks stored under /retrieved/.
        """
        results = vector_store.similarity_search(query, k=top_k)
        batch_id = uuid.uuid4().hex[:8]
        uploads: list[tuple[str, bytes]] = []
        saved_paths: list[str] = []

        for index, document in enumerate(results, start=1):
            path = f"/retrieved/{batch_id}/chunk_{index}.md"
            source = document.metadata.get("source", "unknown")
            content = f"# Source: {source}\n\n{document.page_content}\n"
            uploads.append((path, content.encode("utf-8")))
            saved_paths.append(path)

        if uploads:
            backend.upload_files(uploads)
        return f"Saved {len(saved_paths)} document chunks:\n" + "\n".join(saved_paths)

    return search_documentation




