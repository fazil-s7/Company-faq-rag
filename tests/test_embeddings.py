import pytest
from unittest.mock import patch
from src.rag.embeddings import EmbeddingsFactory
from src.utils.config import Config

@patch("src.rag.embeddings.OpenAIEmbeddings")
def test_openai_embeddings_initialization(mock_openai):
    """Test that OpenAI embeddings initialize correctly."""
    EmbeddingsFactory.get_embeddings(provider="openai")
    mock_openai.assert_called_once()

@patch("src.rag.embeddings.GoogleGenerativeAIEmbeddings")
def test_gemini_embeddings_initialization(mock_gemini):
    """Test that Gemini embeddings initialize correctly."""
    EmbeddingsFactory.get_embeddings(provider="gemini")
    mock_gemini.assert_called_once()

def test_invalid_provider_fallback():
    """Test that an invalid provider falls back to HuggingFace."""
    with patch("src.rag.embeddings.HuggingFaceEmbeddings") as mock_hf:
        EmbeddingsFactory.get_embeddings(provider="invalid_provider")
        mock_hf.assert_called_once()

def test_missing_api_key(monkeypatch):
    """Test that missing API keys for external providers raise exceptions during Langchain init."""
    # Since Langchain handles the exact validation, we just verify it surfaces
    # For this test, we can mock Langchain to raise ValidationError
    with patch("src.rag.embeddings.OpenAIEmbeddings", side_effect=Exception("Did not find openai_api_key")):
        with pytest.raises(Exception, match="openai_api_key"):
            EmbeddingsFactory.get_embeddings(provider="openai")
