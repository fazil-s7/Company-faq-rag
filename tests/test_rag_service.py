import pytest
from unittest.mock import patch, MagicMock
from src.backend.rag_service import RAGService

@pytest.fixture
def mock_service_deps():
    with patch("src.backend.rag_service.VectorStoreManager") as mock_vsm, \
         patch("src.backend.rag_service.RAGPipeline") as mock_pipeline, \
         patch("src.backend.rag_service.load_pdfs") as mock_load, \
         patch("src.backend.rag_service.split_documents") as mock_split:
        
        pipeline_instance = MagicMock()
        mock_pipeline.return_value = pipeline_instance
        yield mock_vsm, pipeline_instance, mock_load, mock_split

def test_document_ingestion(mock_service_deps):
    """Test that document ingestion correctly calls loaders, splitters, and vector store."""
    mock_vsm, _, mock_load, mock_split = mock_service_deps
    
    # Mock uploaded file interface
    uploaded_file = MagicMock()
    uploaded_file.name = "test.pdf"
    uploaded_file.getbuffer.return_value = b"test content"
    
    mock_load.return_value = ["doc1", "doc2"]
    mock_split.return_value = ["chunk1", "chunk2", "chunk3"]
    
    service = RAGService()
    result = service.ingest_documents([uploaded_file])
    
    assert result["num_files"] == 1
    assert result["num_pages"] == 2
    assert result["num_chunks"] == 3
    mock_vsm.return_value.add_documents.assert_called_once_with(["chunk1", "chunk2", "chunk3"])

def test_ask_question(mock_service_deps):
    """Test asking a question through the service formats output correctly."""
    _, pipeline_instance, _, _ = mock_service_deps
    
    pipeline_instance.query.return_value = {
        "answer": "Test answer",
        "source_documents": [{"content": "snippet", "metadata": {"source": "f.pdf", "page": 1}}]
    }
    
    service = RAGService()
    result = service.ask_question("Test question")
    
    assert result["answer"] == "Test answer"
    assert result["source_documents"][0]["filename"] == "f.pdf"
    assert result["source_documents"][0]["snippet"] == "snippet"

@patch("src.backend.rag_service.shutil.rmtree")
def test_reset_vector_database(mock_rmtree, mock_service_deps):
    """Test resetting the vector database clears the directory."""
    service = RAGService()
    result = service.reset_vector_database()
    assert "reset successfully" in result["message"]
    # Verify new instances were created
    assert mock_service_deps[0].call_count >= 2 # Once in init, once in reset
