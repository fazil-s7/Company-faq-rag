"""
templates.py

Defines the prompt templates for the language model.
"""
from langchain_core.prompts import ChatPromptTemplate

# System prompt forcing the assistant to only use context and reply with a specific fallback message
QA_SYSTEM_PROMPT = """You are a helpful and professional AI assistant for a company.
Your task is to answer user questions based STRICTLY and ONLY on the provided company documents.

Context documents:
{context}

Instructions:
1. Carefully read the context documents provided above.
2. Answer the user's question using ONLY the information found in the context.
3. If the answer cannot be found in the context, or if you do not have enough information, you MUST respond exactly with:
"I couldn't find this information in the company documents."
4. Do not guess, do not hallucinate, and do not use outside knowledge.
5. Provide clear, concise, and professional answers.
"""

def get_qa_prompt() -> ChatPromptTemplate:
    """
    Returns the configured LangChain ChatPromptTemplate for Q&A.
    
    Returns:
        ChatPromptTemplate: The prompt template ready for the RAG chain.
    """
    return ChatPromptTemplate.from_messages([
        ("system", QA_SYSTEM_PROMPT),
        ("human", "{input}")
    ])
