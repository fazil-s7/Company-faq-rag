"""
pdf_loader.py

Handles the ingestion and extraction of text from PDF files using LangChain.
"""
from typing import List
import os
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from src.utils.logger import get_logger

logger = get_logger(__name__)

def load_pdfs(file_paths: List[str]) -> List[Document]:
    """
    Loads text from a list of PDF file paths.
    
    Args:
        file_paths (List[str]): List of absolute or relative paths to PDF files.
        
    Returns:
        List[Document]: A list of LangChain Document objects where each document
                        represents a page from the PDFs, including metadata.
                        
    Raises:
        Exception: If a PDF cannot be loaded or is corrupted.
    """
    documents = []
    
    for file_path in file_paths:
        if not os.path.exists(file_path):
            logger.warning(f"File not found: {file_path}. Skipping.")
            continue
            
        try:
            logger.info(f"Loading PDF: {file_path}")
            loader = PyPDFLoader(file_path)
            # PyPDFLoader returns one Document per page
            pages = loader.load()
            
            # Enrich metadata if needed (e.g., standardizing the filename source)
            for page in pages:
                page.metadata['source'] = os.path.basename(file_path)
                
            documents.extend(pages)
            logger.info(f"Successfully extracted {len(pages)} pages from {file_path}")
            
        except Exception as e:
            logger.error(f"Failed to load PDF {file_path}: {e}")
            raise Exception(f"Corrupted or unreadable PDF: {file_path}") from e
            
    return documents
