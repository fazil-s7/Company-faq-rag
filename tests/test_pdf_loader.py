import pytest
from unittest.mock import patch, MagicMock
from src.rag.pdf_loader import load_pdfs

@pytest.fixture
def mock_document():
    from langchain_core.documents import Document
    return Document(page_content="Test content", metadata={"source": "test.pdf", "page": 1})

@patch("src.rag.pdf_loader.os.path.exists", return_value=True)
@patch("src.rag.pdf_loader.PyPDFLoader")
def test_load_valid_pdf(mock_pypdfloader_class, mock_exists, mock_document):
    """Test loading a valid PDF file returns documents with enriched metadata."""
    mock_instance = MagicMock()
    mock_instance.load.return_value = [mock_document]
    mock_pypdfloader_class.return_value = mock_instance
    
    result = load_pdfs(["valid.pdf"])
    
    assert len(result) == 1
    assert result[0].page_content == "Test content"
    assert result[0].metadata["source"] == "valid.pdf"

@patch("src.rag.pdf_loader.os.path.exists", return_value=False)
def test_missing_pdf(mock_exists):
    """Test that a missing PDF is skipped cleanly without crashing."""
    result = load_pdfs(["missing.pdf"])
    assert len(result) == 0

@patch("src.rag.pdf_loader.os.path.exists", return_value=True)
@patch("src.rag.pdf_loader.PyPDFLoader")
def test_corrupted_pdf(mock_pypdfloader_class, mock_exists):
    """Test that loading a corrupted PDF raises an explicit exception."""
    mock_instance = MagicMock()
    mock_instance.load.side_effect = Exception("Internal PyPDF Error")
    mock_pypdfloader_class.return_value = mock_instance
    
    with pytest.raises(Exception, match="Corrupted or unreadable PDF"):
        load_pdfs(["corrupted.pdf"])
