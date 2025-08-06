from langchain_groq import ChatGroq
from config.config import GROQ_API_KEY

def get_groq_llm():
    """Initializes and returns the Groq language model."""
    if not GROQ_API_KEY:
        raise ValueError("Groq API Key not found. Please set it in the .env file.")

    return ChatGroq(
        temperature=0, 
        groq_api_key=GROQ_API_KEY, 
        model_name="llama3-8b-8192"
    )