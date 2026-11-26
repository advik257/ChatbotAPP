import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    # --- API Keys ---
    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
    COHERE_API_KEY = os.getenv("COHERE_API_KEY", "")

    # --- Postgres - Short + Long Term Memory ---
    # Format: postgresql://user:password@host:port/db
    # Your values: agent_user / agent_pass123 / agent_db
    POSTGRES_URI = os.getenv(
        "POSTGRES_URI",
        "postgresql://agent_user:agent_pass123@localhost:5432/agent_db"
    )

    # --- RAG - Chroma + Cohere ---
    CHROMA_DIR = "./chroma_db"
    COLLECTION_NAME = "rag_docs"
    EMBEDDING_MODEL = "embed-english-v3.0"
    CHUNK_SIZE = 800
    CHUNK_OVERLAP = 100
    TOP_K = 4

    # --- Groq LLM ---
    LLM_MODEL = "qwen/qwen3.8-27b"
    TEMPERATURE = 0.1
    MAX_TOKENS = 1024

    # --- Agent Loop Protection ---
    MAX_TOOL_STEPS = 5
    RECURSION_LIMIT = 15
    MAX_RETRIES = 2
    TIMEOUT_SECONDS = 60

    # --- Human in the Loop ---
    REQUIRE_APPROVAL_FOR_MEMORY = False