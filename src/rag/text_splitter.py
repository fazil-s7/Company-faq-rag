"""
text_splitter.py

Handles breaking down large documents into smaller, overlapping chunks
for optimal embedding generation and retrieval.
"""
from typing import List
from langchain_core.documents import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from src.utils.logger import get_logger
from src.utils.config import Config

logger = get_logger(__name__)

def split_documents(documents: List[Document]) -> List[Document]:
    """
    Splits a list of Documents into smaller chunks.
    
    Args:
        documents (List[Document]): The extracted pages/documents.
        
    Returns:
        List[Document]: Chunked documents with preserved and enriched metadata.
    """
    if not documents:
        logger.warning("No documents provided to text splitter.")
        return []
        
    try:
        chunk_size = Config.CHUNK_SIZE
        chunk_overlap = Config.CHUNK_OVERLAP
        
        logger.info(f"Splitting documents (chunk_size={chunk_size}, chunk_overlap={chunk_overlap})...")
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""]
        )
        
        chunks = text_splitter.split_documents(documents)
        
        # Enrich metadata with unique IDs to prevent duplicate embedding ingestion
        for idx, chunk in enumerate(chunks):
            source = chunk.metadata.get("source", "unknown")
            page = chunk.metadata.get("page", 0)
            # Create a semi-unique chunk ID
            chunk.metadata["chunk_id"] = f"{source}_p{page}_c{idx}"
            
        logger.info(f"Successfully generated {len(chunks)} chunks.")
        return chunks
        
    except Exception as e:
        logger.error(f"Failed to split documents: {e}")
        raise
