import pytest
from src.rag.text_splitter import split_documents
from langchain_core.documents import Document

def test_split_documents(monkeypatch):
    """Test that a document is split into chunks and receives unique metadata chunk_ids."""
    monkeypatch.setattr("src.rag.text_splitter.Config.CHUNK_SIZE", 50)
    monkeypatch.setattr("src.rag.text_splitter.Config.CHUNK_OVERLAP", 10)
    
    doc = Document(
        page_content="This is a very long string that should be split into multiple chunks because it exceeds fifty characters.", 
        metadata={"source": "test.pdf", "page": 1}
    )
    
    result = split_documents([doc])
    
    # Check that it actually split
    assert len(result) > 1
    
    # Check that metadata was preserved and enriched
    assert result[0].metadata["source"] == "test.pdf"
    assert result[0].metadata["page"] == 1
    
    # Check the unique chunk_id enrichment
    assert result[0].metadata["chunk_id"] == "test.pdf_p1_c0"
    assert result[1].metadata["chunk_id"] == "test.pdf_p1_c1"

def test_empty_documents():
    """Test that empty document list returns safely."""
    result = split_documents([])
    assert len(result) == 0
