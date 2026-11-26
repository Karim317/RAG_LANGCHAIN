import argparse
from pathlib import Path

from deepagents import create_deep_agent
from deepagents.backends import StateBackend
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage

from filereader import read_multiple_pdfs
from indexing import build_vector_store
from prompts import (
    CHUNK_ANALYST_INSTRUCTIONS,
    RAG_WORKFLOW_INSTRUCTIONS,
    SUBAGENT_DELEGATION_INSTRUCTIONS,
)
from tool import create_search_tool


def build_agent():
    """Build an agent over the PDFs stored in this project's pdfs directory."""
    load_dotenv()
    project_dir = Path(__file__).resolve().parent
    pdf_paths = sorted((project_dir / "pdfs").glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"No PDF documents found in {project_dir / 'pdfs'}.")

    documents = read_multiple_pdfs(pdf_paths)
    vector_store, _ = build_vector_store(documents)
    backend = StateBackend()
    search_documentation = create_search_tool(vector_store, backend)
    instructions = (
        RAG_WORKFLOW_INSTRUCTIONS
        + "\n\n"
        + SUBAGENT_DELEGATION_INSTRUCTIONS.format(max_concurrent_analysts=3)
    )
    analyst = {
        "name": "chunk-analyst",
        "description": "Analyze one retrieved document chunk for the user's question.",
        "system_prompt": CHUNK_ANALYST_INSTRUCTIONS,
    }
    return create_deep_agent(
        model=init_chat_model(model="openai:gpt-5.5"),
        tools=[search_documentation],
        backend=backend,
        system_prompt=instructions,
        subagents=[analyst],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question about project PDFs.")
    parser.add_argument("question", help="Question to ask about the indexed PDFs")
    args = parser.parse_args()

    agent = build_agent()
    result = agent.invoke({"messages": [HumanMessage(content=args.question)]})
    last_message = result["messages"][-1]
    print(getattr(last_message, "text", last_message.content))


if __name__ == "__main__":
    main()
