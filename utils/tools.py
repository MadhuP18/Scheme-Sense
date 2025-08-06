from langchain_community.tools.tavily_search import TavilySearchResults
from config.config import TAVILY_API_KEY

def get_web_search_tool():
    """Initializes and returns the Tavily search tool."""
    if not TAVILY_API_KEY:
        raise ValueError("Tavily API Key not found. Please set it in the .env file.")
    
    return TavilySearchResults(api_key=TAVILY_API_KEY)