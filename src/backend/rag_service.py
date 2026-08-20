"""
rag_service.py

Service layer bridging the frontend and the core RAG components.
It orchestrates document ingestion, questioning, and vector database resets.
"""
import os
import shutil
from typing import List, Dict, Any
from src.utils.logger import get_logger
from src.utils.config import Config
from src.rag.vectorstore import VectorStoreManager
from src.rag.chain import RAGPipeline

# These modules will be implemented in the Document Processor step
from src.rag.pdf_loader import load_pdfs
from src.rag.text_splitter import split_documents

logger = get_logger(__name__)

class RAGService:
    """
    A production-ready service class coordinating RAG operations.
    Frontend components interact exclusively with this service layer, 
    shielding them from the underlying LangChain and vector store logic.
    """
    def __init__(self):
        """
        Initializes the RAG service, pulling in the required components via composition.
        """
        try:
            logger.info("Initializing RAGService...")
            # 1. Initialize the Vector Store (which inside initializes embeddings)
            self.vector_store_manager = VectorStoreManager()
            
            # 2. Initialize the RAG Pipeline (which initializes the LLM and the QA chain)
            self.rag_pipeline = RAGPipeline(vector_store_manager=self.vector_store_manager)
            
            logger.info("RAGService initialized successfully.")
        except Exception as e:
            logger.error(f"Failed to initialize RAGService: {e}")
            raise

    def ingest_documents(self, uploaded_files: List[Any]) -> Dict[str, Any]:
        """
        Processes uploaded PDF files, splits them into chunks, and stores them in ChromaDB.
        
        Args:
            uploaded_files: A list of uploaded file-like objects (e.g., from Streamlit).
            
        Returns:
            Dict[str, Any]: A success message containing stats:
                - num_files (int): Number of uploaded files
                - num_pages (int): Number of processed pages
                - num_chunks (int): Number of generated chunks
                - message (str): Status message
        """
        logger.info(f"Starting ingestion for {len(uploaded_files)} file(s).")
        
        if not uploaded_files:
            return {"message": "No files provided.", "num_files": 0, "num_pages": 0, "num_chunks": 0}
            
        saved_file_paths = []
        try:
            # Step 1: Save uploaded files to the upload directory persistently
            for uploaded_file in uploaded_files:
                file_path = os.path.join(Config.UPLOAD_DIR, uploaded_file.name)
                
                # Handle file-like objects safely depending on the frontend framework (Streamlit uses getbuffer)
                with open(file_path, "wb") as f:
                    f.write(uploaded_file.getbuffer() if hasattr(uploaded_file, 'getbuffer') else uploaded_file.read())
                saved_file_paths.append(file_path)
                logger.debug(f"Saved file temporarily to {file_path}")
                
            # Step 2: Load PDFs (Delegating to pdf_loader.py)
            documents = load_pdfs(saved_file_paths)
            num_pages = len(documents)
            
            # Step 3: Split documents (Delegating to text_splitter.py)
            chunks = split_documents(documents)
            num_chunks = len(chunks)
            
            # Step 4: Generate embeddings and store in ChromaDB
            self.vector_store_manager.add_documents(chunks)
            
            success_msg = f"Successfully ingested {len(uploaded_files)} file(s)."
            logger.info(success_msg)
            
            return {
                "message": success_msg,
                "num_files": len(uploaded_files),
                "num_pages": num_pages,
                "num_chunks": num_chunks
            }
            
        except Exception as e:
            logger.error(f"Error during document ingestion: {e}")
            # Clean up uploaded files to prevent orphaned files in case of a crash
            for file_path in saved_file_paths:
                if os.path.exists(file_path):
                    try:
                        os.remove(file_path)
                    except Exception:
                        pass
            raise
            
    def ask_question(self, question: str) -> Dict[str, Any]:
        """
        Accepts a user question, queries the RAG chain, and formats the output.
        
        Args:
            question (str): The user's question.
            
        Returns:
            Dict[str, Any]: Contains:
                - answer (str): The LLM response.
                - source_documents (List[Dict]): Extracted snippets, filenames, and page numbers.
        """
        logger.info(f"Asking question: {question}")
        
        try:
            # Query the RAG Pipeline (from chain.py)
            result = self.rag_pipeline.query(question)
            
            # Map the raw chain output into the strictly required frontend format
            formatted_sources = []
            for doc in result.get("source_documents", []):
                meta = doc.get("metadata", {})
                formatted_sources.append({
                    "filename": meta.get("source", "Unknown"),
                    "page_number": meta.get("page", "Unknown"),
                    "snippet": doc.get("content", "")
                })
                
            return {
                "answer": result.get("answer", ""),
                "source_documents": formatted_sources
            }
        except Exception as e:
            logger.error(f"Error while answering question: {e}")
            raise

    def reset_vector_database(self) -> Dict[str, str]:
        """
        Clears the existing ChromaDB database and reinitializes the vector store.
        
        Returns:
            Dict[str, str]: Status message.
        """
        logger.info("Resetting vector database...")
        try:
            # Hard delete the persist directory completely to clear ChromaDB state
            db_path = Config.CHROMA_DB_PATH
            if os.path.exists(db_path):
                shutil.rmtree(db_path)
                logger.info(f"Deleted vector database directory: {db_path}")
            
            # Recreate the empty directory
            os.makedirs(db_path, exist_ok=True)
            
            # Reinitialize the VectorStoreManager and RAGPipeline to refresh DB connections
            self.vector_store_manager = VectorStoreManager()
            self.rag_pipeline = RAGPipeline(vector_store_manager=self.vector_store_manager)
            
            return {"message": "Vector database reset successfully."}
        except Exception as e:
            logger.error(f"Error resetting vector database: {e}")
            raise
