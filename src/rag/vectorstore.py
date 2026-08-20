"""
vectorstore.py

Manages interactions with the ChromaDB vector database.
"""
import os
from typing import List
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from src.utils.logger import get_logger
from src.utils.config import Config
from src.rag.embeddings import EmbeddingsFactory

logger = get_logger(__name__)

class VectorStoreManager:
    """
    Manages the ChromaDB vector store, including initializing, adding documents,
    and fetching the retriever for Q&A.
    """
    def __init__(self, collection_name: str = "company_faq"):
        """
        Initializes the VectorStoreManager.
        
        Args:
            collection_name (str): The name of the collection in ChromaDB.
        """
        self.collection_name = collection_name
        # Instantiate the embedding model dynamically via the factory
        self.embedding_function = EmbeddingsFactory.get_embeddings()
        self.persist_directory = Config.CHROMA_DB_PATH
        # Automatically load or create the vector store upon initialization
        self.vector_store = self._initialize_vector_store()
        
    def _initialize_vector_store(self) -> Chroma:
        """
        Initializes and returns the Chroma vector store. 
        LangChain's Chroma wrapper handles creating a new DB or loading an existing one 
        from the persist_directory.
        
        Returns:
            Chroma: The Chroma vector store instance.
        """
        try:
            os.makedirs(self.persist_directory, exist_ok=True)
            logger.info(f"Connecting to ChromaDB at '{self.persist_directory}' for collection '{self.collection_name}'")
            
            vector_store = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embedding_function,
                persist_directory=self.persist_directory
            )
            return vector_store
        except Exception as e:
            logger.error(f"Failed to initialize Chroma vector store: {e}")
            raise
            
    def add_documents(self, documents: List[Document]):
        """
        Adds a list of document chunks to the vector store.
        Uses document metadata to avoid duplicate indexing if unique IDs are provided.
        
        Args:
            documents (List[Document]): The chunks to embed and store.
        """
        if not documents:
            logger.warning("No documents provided to add to vector store.")
            return
            
        try:
            logger.info(f"Adding {len(documents)} document chunk(s) to vector store...")
            
            # To avoid duplicate indexing, we extract unique IDs if the Document Processor provided them.
            # e.g. doc.metadata["chunk_id"] = "filename_chunk0"
            ids = [doc.metadata.get("chunk_id") for doc in documents if doc.metadata.get("chunk_id")]
            
            if len(ids) == len(documents):
                # Only add with IDs if every document has one
                self.vector_store.add_documents(documents=documents, ids=ids)
            else:
                # Fallback: Let Chroma generate UUIDs. 
                logger.info("Explicit chunk IDs not fully provided in metadata. Chroma will generate unique IDs. (Duplicates possible if re-ingesting).")
                self.vector_store.add_documents(documents=documents)
                
            logger.info("Successfully added documents to the vector store.")
        except Exception as e:
            logger.error(f"Error while adding documents to vector store: {e}")
            raise
            
    def get_retriever(self, search_type: str = "similarity", k: int = 4):
        """
        Returns a retriever interface for the vector store.
        
        Args:
            search_type (str): Type of search (e.g., 'similarity', 'mmr').
            k (int): Number of documents to return for a query.
            
        Returns:
            VectorStoreRetriever: LangChain retriever instance.
        """
        logger.info(f"Creating retriever (search_type={search_type}, k={k})")
        return self.vector_store.as_retriever(
            search_type=search_type,
            search_kwargs={"k": k}
        )
