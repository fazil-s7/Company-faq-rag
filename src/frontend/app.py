"""
app.py

The main Streamlit frontend application for the AI Company FAQ Chatbot.
It communicates exclusively with the backend RAGService.
"""
import time
import streamlit as st
import sys
import os

# Ensure the src directory is accessible for imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.backend.rag_service import RAGService
from src.utils.config import Config
from src.utils.logger import get_logger

logger = get_logger(__name__)

def initialize_session_state():
    """
    Initializes Streamlit session state variables if they don't exist yet.
    This ensures chat history and backend services persist across UI reruns.
    """
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    if "rag_service" not in st.session_state:
        try:
            # Create a singleton instance of the RAGService for the user session
            st.session_state.rag_service = RAGService()
            st.session_state.service_ready = True
        except Exception as e:
            st.session_state.rag_service = None
            st.session_state.service_ready = False
            st.session_state.init_error = str(e)
            logger.error(f"Failed to init RAGService in Streamlit: {e}")

    if "documents_indexed" not in st.session_state:
        # Best-effort check if the vector DB folder exists to enable chat
        st.session_state.documents_indexed = os.path.exists(Config.CHROMA_DB_PATH)

def render_sidebar():
    """
    Renders the sidebar containing the document upload and database management controls.
    """
    with st.sidebar:
        st.title("📚 FAQ Config")
        st.write("Upload company documents to build the knowledge base.")
        
        # Display current LLM provider
        st.info(f"**LLM Provider:** {Config.LLM_PROVIDER.upper()}")
        
        # Validate API Keys before allowing uploads
        api_key_valid = True
        if Config.LLM_PROVIDER == "openai" and not Config.OPENAI_API_KEY:
            st.error("Missing OPENAI_API_KEY. Please check your .env file.")
            api_key_valid = False
        elif Config.LLM_PROVIDER == "groq" and not Config.GROQ_API_KEY:
            st.error("Missing GROQ_API_KEY. Please check your .env file.")
            api_key_valid = False
        elif Config.LLM_PROVIDER == "gemini" and not Config.GEMINI_API_KEY:
            st.error("Missing GEMINI_API_KEY. Please check your .env file.")
            api_key_valid = False

        st.divider()

        # PDF Uploader
        uploaded_files = st.file_uploader(
            "Upload PDFs", 
            type=["pdf"], 
            accept_multiple_files=True,
            disabled=not api_key_valid
        )
        
        # Ingestion Button
        if st.button("Process Documents", type="primary", disabled=not uploaded_files or not api_key_valid):
            with st.spinner("Processing documents... This may take a moment."):
                try:
                    rag_service: RAGService = st.session_state.rag_service
                    # Delegate strictly to the backend
                    result = rag_service.ingest_documents(uploaded_files)
                    
                    st.success(result["message"])
                    st.write(f"📄 Pages Processed: {result['num_pages']}")
                    st.write(f"🧩 Chunks Indexed: {result['num_chunks']}")
                    st.session_state.documents_indexed = True
                except Exception as e:
                    st.error(f"Error during ingestion: {e}")
                    logger.error(f"Streamlit ingestion error: {e}")

        st.divider()
        
        # Danger Zone: Reset Database
        st.write("### Danger Zone")
        if st.button("Reset Vector Database"):
            with st.spinner("Clearing database..."):
                try:
                    rag_service: RAGService = st.session_state.rag_service
                    rag_service.reset_vector_database()
                    st.session_state.documents_indexed = False
                    st.session_state.messages = []  # Clear chat history as well
                    st.success("Database reset successfully.")
                except Exception as e:
                    st.error(f"Error resetting database: {e}")

def render_chat_interface():
    """
    Renders the main chatbot interface, displaying chat history and handling user input.
    """
    st.title("🤖 AI Company FAQ Chatbot")
    
    if not st.session_state.service_ready:
        st.error(f"Application failed to initialize: {st.session_state.get('init_error', 'Unknown Error')}")
        return

    if not st.session_state.documents_indexed:
        st.warning("No documents have been indexed yet. Please upload documents in the sidebar before asking questions.")
    
    # Display Welcome Message if no history exists
    if len(st.session_state.messages) == 0:
        st.info("👋 Welcome! Ask me anything about the company based on the uploaded documents.")

    # 1. Render entire Chat History
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            
            # Display source viewer if this is a previous assistant message with sources
            if msg["role"] == "assistant" and "sources" in msg and msg["sources"]:
                with st.expander("🔍 View Sources"):
                    for idx, source in enumerate(msg["sources"]):
                        st.markdown(f"**Source {idx + 1}:** `{source['filename']}` (Page {source['page_number']})")
                        st.text(source["snippet"])

    # 2. Chat Input Box (Disabled if no documents exist to prevent blind queries)
    prompt = st.chat_input("Ask a question about the company...", disabled=not st.session_state.documents_indexed)
    
    if prompt:
        # Add User Message to UI and memory immediately
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        # Process Assistant Response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                start_time = time.time()
                try:
                    rag_service: RAGService = st.session_state.rag_service
                    # Delegate strictly to the backend
                    result = rag_service.ask_question(prompt)
                    
                    answer = result["answer"]
                    sources = result.get("source_documents", [])
                    generation_time = round(time.time() - start_time, 2)
                    
                    # Output Answer and metadata
                    st.markdown(answer)
                    st.caption(f"⏱️ Generated in {generation_time} seconds.")
                    
                    # Output Sources in an Expandable section
                    if sources:
                        with st.expander("🔍 View Sources"):
                            for idx, source in enumerate(sources):
                                st.markdown(f"**Source {idx + 1}:** `{source['filename']}` (Page {source['page_number']})")
                                st.text(source["snippet"])
                    
                    # Save Assistant Message and Sources to memory
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": answer,
                        "sources": sources
                    })
                    
                except Exception as e:
                    st.error(f"Error fetching answer: {e}")
                    logger.error(f"Streamlit QA error: {e}")

def main():
    """
    The main entry point for the Streamlit application.
    """
    st.set_page_config(page_title="AI Company FAQ", page_icon="🤖", layout="wide")
    
    # Setup session state
    initialize_session_state()
    
    # Render layout components
    render_sidebar()
    render_chat_interface()

if __name__ == "__main__":
    main()
