"""
chain.py

Builds and manages the Retrieval-Augmented Generation (RAG) pipeline.
"""
from typing import Dict, Any, List
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from src.utils.logger import get_logger
from src.utils.config import Config
from src.rag.llm_factory import LLMFactory
from src.rag.vectorstore import VectorStoreManager
from src.prompts.templates import get_qa_prompt

logger = get_logger(__name__)

class RAGPipeline:
    """
    Manages the RAG pipeline, bringing together the vector store (retriever),
    the LLM, and the prompt template to answer questions.
    """
    def __init__(self, vector_store_manager: VectorStoreManager = None):
        """
        Initializes the RAG Pipeline.
        
        Args:
            vector_store_manager (VectorStoreManager, optional): Instance of the vector store.
                                                                If None, initializes a new one.
        """
        try:
            # 1. Initialize LLM
            self.llm = LLMFactory.get_llm()
            
            # 2. Initialize Vector Store and Retriever
            self.vector_store_manager = vector_store_manager or VectorStoreManager()
            self.top_k = getattr(Config, "RETRIEVER_TOP_K", 4)
            self.retriever = self.vector_store_manager.get_retriever(k=self.top_k)
            
            # 3. Load Prompt Template
            self.prompt = get_qa_prompt()
            
            # 4. Construct the LangChain RetrievalQA Chain
            # create_stuff_documents_chain stuffs all retrieved chunks into the prompt's {context} variable
            self.document_chain = create_stuff_documents_chain(self.llm, self.prompt)
            # create_retrieval_chain orchestrates fetching from the retriever and passing to the document chain
            self.retrieval_chain = create_retrieval_chain(self.retriever, self.document_chain)
            
            logger.info("RAG Pipeline initialized successfully.")
        except Exception as e:
            logger.error(f"Failed to initialize RAG Pipeline: {e}")
            raise

    def query(self, question: str) -> Dict[str, Any]:
        """
        Queries the RAG pipeline with a user question.
        
        Args:
            question (str): The user's question.
            
        Returns:
            Dict[str, Any]: A dictionary containing:
                - answer (str): The final answer from the LLM.
                - source_documents (List[dict]): List of retrieved documents with page_content and metadata (e.g. filename, page number).
        """
        logger.info(f"Received query: '{question}'")
        
        try:
            # Short-circuit logic: Check if the retriever actually finds relevant context
            # (Optional step to guarantee the exact fallback message if context is totally empty)
            docs = self.retriever.invoke(question)
            if not docs:
                logger.info("No relevant context found by retriever. Returning fallback message.")
                return {
                    "answer": "I couldn't find this information in the company documents.",
                    "source_documents": []
                }
            
            # Execute the LangChain retrieval chain
            response = self.retrieval_chain.invoke({"input": question})
            
            answer = response.get("answer", "")
            source_docs_raw = response.get("context", [])
            
            # Format the source documents for easy consumption by the frontend/API
            formatted_sources = []
            for doc in source_docs_raw:
                formatted_sources.append({
                    "content": doc.page_content,
                    "metadata": doc.metadata  # Contains filename, page number, chunk id, etc.
                })
            
            # Fallback safety check in case the LLM ignored the system prompt or returned empty
            if not answer or answer.strip() == "":
                answer = "I couldn't find this information in the company documents."
                
            return {
                "answer": answer,
                "source_documents": formatted_sources
            }
            
        except Exception as e:
            logger.error(f"Error during RAG query execution: {e}")
            raise
