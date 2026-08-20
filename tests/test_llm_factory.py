import pytest
from unittest.mock import patch
from src.rag.llm_factory import LLMFactory

@patch("src.rag.llm_factory.ChatOpenAI")
def test_openai_initialization(mock_chat_openai):
    """Test OpenAI LLM initialization."""
    LLMFactory.get_llm(provider="openai")
    mock_chat_openai.assert_called_once()

@patch("src.rag.llm_factory.ChatGroq")
def test_groq_initialization(mock_chat_groq):
    """Test Groq LLM initialization."""
    LLMFactory.get_llm(provider="groq")
    mock_chat_groq.assert_called_once()

@patch("src.rag.llm_factory.ChatGoogleGenerativeAI")
def test_gemini_initialization(mock_chat_gemini):
    """Test Gemini LLM initialization."""
    LLMFactory.get_llm(provider="gemini")
    mock_chat_gemini.assert_called_once()

def test_invalid_provider():
    """Test that an invalid provider raises a ValueError."""
    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        LLMFactory.get_llm(provider="invalid")

def test_missing_api_key(monkeypatch):
    """Test that a missing API key for a selected provider raises a ValueError."""
    monkeypatch.setenv("OPENAI_API_KEY", "")
    with pytest.raises(ValueError, match="OPENAI_API_KEY is not set"):
        LLMFactory.get_llm(provider="openai")
