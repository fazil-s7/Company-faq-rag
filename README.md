# 📚 AI Company FAQ Chatbot

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.31+-FF4B4B?logo=streamlit&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-0.1+-1C3C3C)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_Store-orange)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)

## 📖 Project Overview
The **AI Company FAQ Chatbot** is a production-ready Retrieval-Augmented Generation (RAG) application. It allows users to upload company documents (PDFs) and ask questions in natural language. The chatbot guarantees factual accuracy by answering **only** based on the provided documents, eliminating LLM hallucinations. If the answer does not exist in the documents, it safely falls back to a predefined message.

## ✨ Features
- **Multi-LLM Support**: Seamlessly switch between OpenAI, Groq, and Google Gemini via `.env` configuration.
- **RAG Architecture**: Highly accurate responses grounded entirely in your custom PDFs.
- **Source Citations**: Every answer includes an expandable section showing the exact filename, page number, and text snippet used.
- **Strict Hallucination Prevention**: Prompts are strictly engineered to say *"I couldn't find this information in the company documents."* if context is missing.
- **Duplicate Protection**: Vector database utilizes unique IDs to prevent duplicate chunk ingestion.
- **Modern UI**: Clean, responsive frontend built with Streamlit featuring chat history and progress spinners.
- **Production Ready**: Fully Dockerized for 1-click deployments.

---

## 🛠 Tech Stack
- **Frontend**: Streamlit
- **Backend Orchestration**: LangChain
- **Vector Database**: ChromaDB
- **Language Models**: OpenAI / Groq / Google Gemini / HuggingFace (Local Embeddings)
- **Deployment**: Docker & Docker Compose

---

## 🏗 Project Architecture

```mermaid
graph TD
    User([User]) -->|Uploads PDF / Asks Question| UI[Streamlit Frontend app.py]
    UI -->|API Call| RAGService[Backend RAG Service]
    
    subgraph Ingestion Pipeline
    RAGService -->|1. Load| PDF[PDF Loader]
    PDF -->|2. Split| Splitter[Text Splitter]
    Splitter -->|3. Embed| Embedder[Embeddings Factory]
    Embedder -->|4. Store| Chroma[(ChromaDB)]
    end
    
    subgraph Retrieval Pipeline
    RAGService -->|1. Query| Chroma
    Chroma -->|2. Return Top-K| Chain[RAG Chain]
    Chain -->|3. Inject Context| LLM[LLM Factory]
    LLM -->|4. Format Response| RAGService
    end
```

---

## 📂 Folder Structure

```text
Company-faq-/
├── data/                    # Persistent storage for uploaded raw PDFs
├── chroma_db/               # Persistent local ChromaDB vector storage
├── src/
│   ├── frontend/
│   │   └── app.py           # Streamlit user interface
│   ├── backend/
│   │   └── rag_service.py   # Façade orchestrating frontend-backend communication
│   ├── rag/
│   │   ├── pdf_loader.py    # PDF extraction logic
│   │   ├── text_splitter.py # Document chunking logic
│   │   ├── embeddings.py    # Embeddings model factory
│   │   ├── vectorstore.py   # ChromaDB manager
│   │   ├── llm_factory.py   # LLM instantiation factory
│   │   └── chain.py         # RetrievalQA chain logic
│   ├── prompts/
│   │   └── templates.py     # System instructions and fallback rules
│   └── utils/
│       ├── config.py        # Environment variables and configurations
│       └── logger.py        # Reusable logging utility
├── tests/                   # Pytest suite with 100% mocked integrations
├── .env.example             # Template for API keys
├── Dockerfile               # Docker image blueprint
├── docker-compose.yml       # Docker Compose service definition
└── requirements.txt         # Python dependencies
```

---

## 🧠 How RAG Works In This Project
1. **Ingestion**: Uploaded PDFs are parsed and chopped into overlapping 1000-character chunks. These chunks are converted into numerical arrays (embeddings) and saved to ChromaDB.
2. **Retrieval**: When a user asks a question, the question is also converted to an embedding. ChromaDB performs a "similarity search" to find the 4 chunks of text most mathematically similar to the question.
3. **Generation**: These 4 chunks are secretly stuffed into a hidden prompt alongside the user's question. The LLM is instructed: *"Read these 4 chunks. Answer the user's question using ONLY these chunks."*

---

## 🚀 Installation & Setup

### Environment Variables
Copy the template file to create your local `.env`:
```bash
cp .env.example .env
```
Open `.env` and fill in your desired API key (OpenAI, Groq, or Gemini) and set the `LLM_PROVIDER` accordingly.

### Running Locally (Without Docker)
1. Create a virtual environment and install dependencies:
```bash
python -m venv venv
source venv/bin/activate  # On Windows use `venv\Scripts\activate`
pip install -r requirements.txt
```
2. Start the Streamlit server:
```bash
streamlit run src/frontend/app.py
```

### Running with Docker Compose (Recommended)
Simply run:
```bash
docker-compose up -d --build
```
Access the application at `http://localhost:8501`.

---

## 📸 Screenshots
*(Placeholder for UI screenshots)*
- **Chat Interface**: `![Chat UI](docs/chat_ui.png)`
- **Source Viewer**: `![Source Viewer](docs/source_viewer.png)`

---

## 💬 Example Questions to Ask
*Assuming you uploaded an Employee Handbook:*
- *"What is the remote work policy?"*
- *"How many vacation days do I get in my first year?"*
- *"What is the process for submitting a travel expense?"*
- *(To test fallback)*: *"What is the capital of France?"* -> Should return *"I couldn't find this information in the company documents."*

---

## 🔮 Future Enhancements
- **Multi-tenant Support**: Allow different departments to have isolated databases.
- **Authentication**: Add Okta or Azure AD login for corporate security.
- **Conversational Memory**: Allow follow-up questions referencing previous answers.
- **More File Types**: Support `.docx`, `.txt`, and `.csv` uploads.

---

## 🛠 Troubleshooting
- **Missing API Key Error**: Ensure your `.env` file is in the root directory and you restarted the app after updating it.
- **ChromaDB SQLite Error**: If you face SQLite version issues on older OSs, use the Docker implementation, as it ships with the correct SQLite binary.
- **Docker Volume Errors**: If the vector DB corrupts, click "Reset Vector Database" in the UI, or run `docker-compose down -v` to wipe local volumes.

---

# 🎤 Interview Explanation

If you are reviewing this project as part of an interview, here are the architectural decisions and trade-offs made during development:

### Why LangChain was used
LangChain was selected because it provides standard, interchangeable abstractions for Models, Retrievers, and Document Loaders. By using LangChain, we implemented the Factory Pattern for LLMs (`llm_factory.py`) and Embeddings (`embeddings.py`), allowing the app to hot-swap between OpenAI, Groq, and Gemini with zero logic changes.

### Why ChromaDB was selected
ChromaDB is a lightweight, open-source vector database that runs entirely in-memory or persisted to a local file system. It was chosen over heavier solutions (like Pinecone or pgvector) because it requires zero external infrastructure setup, making it perfect for rapid deployment, local testing, and Docker containerization.

### Why Streamlit was selected
Streamlit is the fastest way to build robust data applications in Python. It allowed us to rapidly build a reactive Chat UI with file upload capabilities without needing a separate React frontend or writing complex API endpoints using FastAPI. 

### Why Docker Compose was used
Docker Compose guarantees that "it works on my machine" translates to "it works on the server." By mounting persistent volumes (`/app/data` and `/app/chroma_db`), we ensured that database states survive container restarts, a strict requirement for production environments.

### Complete End-to-End Request Flow
1. **User Action**: Types "What is our WFH policy?" and hits Send in Streamlit.
2. **Controller**: `app.py` passes the string to `RAGService.ask_question()`.
3. **Retrieval**: `VectorStoreManager` embeds the question and queries ChromaDB. ChromaDB returns the top 4 most relevant PDF chunks.
4. **Safety Check**: If 0 chunks are returned, `RAGPipeline` short-circuits and returns the fallback string immediately.
5. **Generation**: `RAGPipeline` injects the 4 chunks into the `QA_SYSTEM_PROMPT` alongside the question.
6. **LLM Execution**: The `LLMFactory` sends the strict prompt to OpenAI/Groq/Gemini.
7. **Response Formatting**: `RAGService` isolates the `answer` string and extracts the `metadata` (filename/page numbers) from the source chunks.
8. **UI Render**: `app.py` renders the chat bubble and the expandable source citation accordion.

### Challenges Faced & Possible Improvements
- **Challenge**: LLMs naturally want to be helpful and often hallucinate answers if the context doesn't contain the answer (e.g., answering general trivia).
- **Solution**: Engineered a highly restrictive system prompt explicitly forbidding outside knowledge and enforcing a hardcoded fallback string.
- **Improvement**: Currently, the chunking strategy uses a basic character splitter. Implementing **Semantic Chunking** or **Markdown Header Chunking** would improve retrieval accuracy for highly structured corporate documents. Additionally, implementing **Hybrid Search** (BM25 Keyword search + Vector search) would yield better results for domain-specific acronyms.

---

## 📄 License
This project is licensed under the MIT License.

## 👨‍💻 Author
Built with ❤️ for production.
