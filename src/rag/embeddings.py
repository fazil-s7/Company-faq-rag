"""
embeddings.py

Provides a factory for creating embedding models based on configuration.
"""
from src.utils.logger import get_logger
from src.utils.config import Config

logger = get_logger(__name__)

class EmbeddingsFactory:
    """Factory class to instantiate the appropriate embedding model based on provider."""
    
    @staticmethod
    def get_embeddings(provider: str = None):
        """
        Returns the embedding model instance based on the provider.
        
        Args:
            provider (str): The provider to use ('openai', 'gemini', 'huggingface').
                            Defaults to the LLM_PROVIDER in Config if not specified.
        
        Returns:
            Embeddings: An instance of a LangChain Embeddings class.
        """
        provider = provider or Config.LLM_PROVIDER
        
        try:
            if provider == "openai":
                logger.info(f"Initializing OpenAI Embeddings with model: {Config.EMBEDDING_MODEL}")
                from langchain_openai import OpenAIEmbeddings
                return OpenAIEmbeddings(
                    openai_api_key=Config.OPENAI_API_KEY, 
                    model=Config.EMBEDDING_MODEL
                )
            
            elif provider == "gemini":
                logger.info("Initializing Google Gemini Embeddings")
                from langchain_google_genai import GoogleGenerativeAIEmbeddings
                
                # Gemini embedding models typically use a specific naming convention (e.g., models/embedding-001)
                # We default to it if the provided EMBEDDING_MODEL doesn't look like a standard Gemini model.
                model_name = Config.EMBEDDING_MODEL if "embedding" in Config.EMBEDDING_MODEL else "models/embedding-001"
                return GoogleGenerativeAIEmbeddings(
                    google_api_key=Config.GEMINI_API_KEY,
                    model=model_name
                )
                
            elif provider == "huggingface":
                logger.info("Initializing HuggingFace Embeddings (local fallback)")
                from langchain_community.embeddings import HuggingFaceEmbeddings
                # Default lightweight local model for fast local embeddings
                return HuggingFaceEmbeddings(
                    model_name="all-MiniLM-L6-v2"
                )
                
            else:
                logger.warning(f"Unknown provider '{provider}'. Falling back to HuggingFace (local).")
                from langchain_community.embeddings import HuggingFaceEmbeddings
                return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
                
        except ImportError as e:
            logger.error(f"Missing dependency for provider '{provider}': {e}")
            raise
        except Exception as e:
            logger.error(f"Failed to initialize embeddings for provider '{provider}': {e}")
            raise
