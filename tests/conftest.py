import os
import pytest

# Set generic environment variables before any modules (like config.py) are imported during test collection
os.environ["LLM_PROVIDER"] = "openai"
os.environ["OPENAI_API_KEY"] = "test_openai_key"
os.environ["GROQ_API_KEY"] = "test_groq_key"
os.environ["GEMINI_API_KEY"] = "test_gemini_key"
os.environ["CHROMA_DB_PATH"] = "/tmp/test_chroma_db"
os.environ["UPLOAD_DIR"] = "/tmp/test_upload_dir"

@pytest.fixture
def mock_document():
    from langchain_core.documents import Document
    return Document(page_content="Test content", metadata={"source": "test.pdf", "page": 1})
