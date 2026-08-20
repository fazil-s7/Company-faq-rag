import pytest
from unittest.mock import patch, MagicMock
from src.rag.chain import RAGPipeline

@pytest.fixture
def mock_dependencies():
    with patch("src.rag.chain.LLMFactory.get_llm") as mock_llm, \
         patch("src.rag.chain.VectorStoreManager") as mock_vsm, \
         patch("src.rag.chain.create_retrieval_chain") as mock_chain:
        
        # Setup mock retriever
        mock_retriever = MagicMock()
        mock_vsm_instance = MagicMock()
        mock_vsm_instance.get_retriever.return_value = mock_retriever
        mock_vsm.return_value = mock_vsm_instance
        
        yield mock_llm, mock_vsm_instance, mock_chain, mock_retriever

def test_successful_retrieval(mock_dependencies, mock_document):
    """Test the RAG chain successfully retrieves an answer and source documents."""
    _, _, mock_chain, mock_retriever = mock_dependencies
    
    # Mock retriever finding documents
    mock_retriever.invoke.return_value = [mock_document]
    
    # Mock chain returning an answer
    mock_chain_instance = MagicMock()
    mock_chain_instance.invoke.return_value = {
        "answer": "This is the answer.",
        "context": [mock_document]
    }
    mock_chain.return_value = mock_chain_instance
    
    pipeline = RAGPipeline()
    result = pipeline.query("What is the test?")
    
    assert result["answer"] == "This is the answer."
    assert len(result["source_documents"]) == 1
    assert result["source_documents"][0]["metadata"]["source"] == "test.pdf"

def test_no_matching_context(mock_dependencies):
    """Test that exact fallback response is given when no context is retrieved."""
    _, _, mock_chain, mock_retriever = mock_dependencies
    
    # Mock retriever finding NOTHING
    mock_retriever.invoke.return_value = []
    
    pipeline = RAGPipeline()
    result = pipeline.query("What is the test?")
    
    assert result["answer"] == "I couldn't find this information in the company documents."
    assert len(result["source_documents"]) == 0
