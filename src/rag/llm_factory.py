"""
llm_factory.py

Provides a factory to initialize Language Models based on configuration.
Supports OpenAI, Groq, and Google Gemini using LangChain integrations.
"""
from typing import Any
from src.utils.logger import get_logger
from src.utils.config import Config

logger = get_logger(__name__)

class LLMFactory:
    """
    Factory class to instantiate the correct LangChain LLM instance
    based on the configured provider in Config.
    """
    
    @staticmethod
    def get_llm(provider: str = None) -> Any:
        """
        Initializes and returns the language model.
        
        Args:
            provider (str, optional): The provider to use ('openai', 'groq', 'gemini'). 
                                      Defaults to Config.LLM_PROVIDER.
                                      
        Returns:
            Any: A LangChain BaseChatModel instance (ChatOpenAI, ChatGroq, or ChatGoogleGenerativeAI).
            
        Raises:
            ValueError: If the provider is invalid or the API key is missing.
        """
        provider = provider or Config.LLM_PROVIDER
        logger.info(f"Initializing LLM for provider: {provider}")
        
        # Read common configurations
        model_name = Config.LLM_MODEL
        temperature = Config.LLM_TEMPERATURE
        max_tokens = Config.LLM_MAX_TOKENS
        timeout = Config.LLM_TIMEOUT

        try:
            if provider == "openai":
                if not Config.OPENAI_API_KEY:
                    raise ValueError("OPENAI_API_KEY is not set but 'openai' provider was selected.")
                    
                from langchain_openai import ChatOpenAI
                logger.info(f"OpenAI Model: {model_name}, Temp: {temperature}")
                return ChatOpenAI(
                    openai_api_key=Config.OPENAI_API_KEY,
                    model_name=model_name,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    request_timeout=timeout
                )
                
            elif provider == "groq":
                if not Config.GROQ_API_KEY:
                    raise ValueError("GROQ_API_KEY is not set but 'groq' provider was selected.")
                    
                from langchain_groq import ChatGroq
                logger.info(f"Groq Model: {model_name}, Temp: {temperature}")
                return ChatGroq(
                    groq_api_key=Config.GROQ_API_KEY,
                    model_name=model_name,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=timeout
                )
                
            elif provider == "gemini":
                if not Config.GEMINI_API_KEY:
                    raise ValueError("GEMINI_API_KEY is not set but 'gemini' provider was selected.")
                    
                from langchain_google_genai import ChatGoogleGenerativeAI
                
                # Gemini defaults to gemini-pro if the generic model name isn't recognized
                gemini_model = model_name if "gemini" in model_name else "gemini-pro"
                logger.info(f"Gemini Model: {gemini_model}, Temp: {temperature}")
                
                return ChatGoogleGenerativeAI(
                    google_api_key=Config.GEMINI_API_KEY,
                    model=gemini_model,
                    temperature=temperature,
                    max_output_tokens=max_tokens,
                    timeout=timeout
                )
                
            else:
                error_msg = f"Unsupported LLM provider: '{provider}'. Supported providers are: openai, groq, gemini."
                logger.error(error_msg)
                raise ValueError(error_msg)
                
        except ImportError as e:
            logger.error(f"Missing dependency for LLM provider '{provider}': {e}")
            raise
        except Exception as e:
            logger.error(f"Failed to initialize LLM for provider '{provider}': {e}")
            raise
