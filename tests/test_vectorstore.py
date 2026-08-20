import pytest
from unittest.mock import patch, MagicMock
from src.rag.vectorstore import VectorStoreManager

@pytest.fixture
def mock_chroma():
    with patch("src.rag.vectorstore.Chroma") as mock:
        yield mock

@pytest.fixture
def mock_embeddings():
    with patch("src.rag.vectorstore.EmbeddingsFactory.get_embeddings") as mock:
        mock.return_value = MagicMock()
        yield mock

def test_create_and_load_database(mock_chroma, mock_embeddings):
    """Test that the vector store initializes and connects to ChromaDB."""
    manager = VectorStoreManager()
    mock_chroma.assert_called_once()
    assert manager.vector_store is not None

def test_add_documents(mock_chroma, mock_embeddings, mock_document):
    """Test adding documents to the vector store."""
    manager = VectorStoreManager()
    manager.add_documents([mock_document])
    manager.vector_store.add_documents.assert_called_once()

def test_similarity_search_retriever(mock_chroma, mock_embeddings):
    """Test that a retriever is returned correctly configured."""
    manager = VectorStoreManager()
    retriever = manager.get_retriever(search_type="similarity", k=2)
    manager.vector_store.as_retriever.assert_called_once_with(
        search_type="similarity", search_kwargs={"k": 2}
    )

def test_duplicate_document_handling(mock_chroma, mock_embeddings):
    """Test that explicit IDs are provided to Chroma if chunks have them."""
    manager = VectorStoreManager()
    from langchain_core.documents import Document
    doc_with_id = Document(page_content="Text", metadata={"chunk_id": "doc1_chunk1"})
    
    manager.add_documents([doc_with_id])
    manager.vector_store.add_documents.assert_called_once_with(
        documents=[doc_with_id], ids=["doc1_chunk1"]
    )
