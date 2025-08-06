from langchain_google_genai import GoogleGenerativeAIEmbeddings
from config.config import GOOGLE_API_KEY

def get_embeddings():
    """Initializes and returns Google Generative AI embeddings."""
    if not GOOGLE_API_KEY:
        raise ValueError("Google API Key not found. Please set it in the .env file.")
    
    return GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=GOOGLE_API_KEY)