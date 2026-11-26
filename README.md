# RAG LangChain

Ask questions about uploaded documents or the PDFs in `pdfs/` using a LangChain
retrieval-augmented agent.

## Setup

Use Python 3.11 or newer and install the project dependencies:

```sh
uv sync
```

Set `OPENAI_API_KEY` in a local `.env` file. The app uses OpenAI chat and
embedding models, so a valid API key with access to those models is required.

## Run the web app

```sh
uv run streamlit run main.py
```

Upload PDF, TXT, or Markdown files, select **Process documents**, and then ask
questions in the chat. The `rag-langchain` command launches the same app from a
project checkout.

## Run against the project PDFs

```sh
uv run python agent.py "What are the main findings?"
```

`indexing.py` provides reusable vector-index construction, and `filereader.py`
loads local PDFs as LangChain `Document` objects. These modules do not execute
indexing work merely by being imported.
