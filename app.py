import streamlit as st
import os
import asyncio
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory

# Import from your project structure
# These imports will be wrapped in a try...except block later to handle errors
try:
    from config.config import GOOGLE_API_KEY, GROQ_API_KEY, TAVILY_API_KEY
    from models.llm import get_groq_llm
    from models.embeddings import get_embeddings
    from utils.rag_utils import load_vector_store
    from utils.tools import get_web_search_tool
except ImportError as e:
    st.error(f"Failed to import necessary modules. Please ensure all files are in place. Error: {e}")
    st.stop()


# --- ASYNCIO EVENT LOOP FIX for Windows ---
try:
    asyncio.get_running_loop()
except RuntimeError:
    asyncio.set_event_loop(asyncio.new_event_loop())

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="SchemeSense", page_icon="💡", layout="wide")

# --- CUSTOM CSS FOR BUTTON STYLE ---
st.markdown("""
<style>
    div[data-testid="stRadio"] label {
        font-size: 1.1rem !important;
        padding: 5px 0;
    }
    div[data-testid="stRadio"] input:checked + div:before {
        background-color: #FF4B4B !important;
    }
</style>
""", unsafe_allow_html=True)

# --- TITLE AND DESCRIPTION ---
st.title("SchemeSense 💡")
st.write("Smart Discovery of Government Schemes for Startups & Small Businesses (MSME or Startup schemes) and Unlock the support you deserve.")

# --- INITIALIZATION & CACHING ---
@st.cache_resource
def initialize_components():
    """
    Loads all necessary components.
    Wrapped in try...except to handle potential errors during startup.
    """
    try:
        if not os.path.exists("faiss_store"):
            st.error("Knowledge Base not found. Please run 'create_knowledge_base.py' locally first and push the 'faiss_store' folder to GitHub.")
            return None, None, None

        embeddings = get_embeddings()
        vector_store = load_vector_store(embeddings)
        
        if vector_store is None:
            st.error("Failed to load the Knowledge Base. Please check the 'faiss_store' folder and try again.")
            return None, None, None

        llm = get_groq_llm()
        memory = ConversationBufferMemory(memory_key='chat_history', return_messages=True, output_key='answer')
        
        conversation_chain = ConversationalRetrievalChain.from_llm(
            llm=llm,
            retriever=vector_store.as_retriever(),
            memory=memory,
            return_source_documents=True
        )
        
        web_search_tool = get_web_search_tool()
        
        return conversation_chain, web_search_tool, llm
    except Exception as e:
        st.error(f"An error occurred during initialization: {e}")
        st.error("Please check your API keys in the .env file and ensure all libraries are installed correctly.")
        return None, None, None

# Initialize components and chat history
conversation_chain, web_search_tool, llm = initialize_components()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# --- SIDEBAR ---
with st.sidebar:
    st.header("Settings")
    
    if st.button("New Chat"):
        st.session_state.chat_history = []
        if conversation_chain:
            conversation_chain.memory.clear()
        st.rerun()

    st.subheader("Response Mode")
    response_mode = st.radio("Choose a response style:", ("Detailed", "Concise"), label_visibility="collapsed")

# --- CHAT INTERFACE ---
if conversation_chain:
    # Display previous messages from session state
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if user_question := st.chat_input("Ask about any MSME or Startup scheme..."):
        if response_mode == "Concise":
            full_question = user_question + " (Please keep your answer concise)"
        else:
            full_question = user_question + " (Please provide a detailed answer)"

        st.session_state.chat_history.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            final_answer = ""
            with st.spinner("Searching..."):
                result = conversation_chain.invoke({'question': full_question})
                answer = result['answer']
                
                evaluation_prompt = f"""
                Does the following answer directly address the user's question, or does it say it cannot find the information? 
                Answer only with "YES" if it is a direct and relevant answer, or "NO" if it says it cannot answer or the information is not in the context.
                User Question: "{user_question}"
                Answer From Documents: "{answer}"
                """
                evaluation_result = llm.invoke(evaluation_prompt).content
                
                if "NO" in evaluation_result.upper():
                    with st.spinner("Documents didn't have a direct answer. Searching the web..."):
                        web_results = web_search_tool.invoke({"query": full_question})
                        
                        summary_prompt = f"""
                        Based on the following web search results, please provide a clear and helpful answer to the user's original question.
                        User Question: "{user_question}"
                        Web Search Results: "{web_results}"
                        Answer:
                        """
                        final_answer = llm.invoke(summary_prompt).content
                        st.markdown(final_answer)
                else:
                    final_answer = answer
                    st.markdown(final_answer)
                    with st.expander("📚 View Sources"):
                        for doc in result['source_documents']:
                            source_name = os.path.basename(doc.metadata.get('source', 'Unknown'))
                            page_num = doc.metadata.get('page', 'N/A')
                            st.write(f"**Source:** {source_name}, **Page:** {page_num + 1}")
                            st.info(f"{doc.page_content[:250]}...")
            
            st.session_state.chat_history.append({"role": "assistant", "content": final_answer})
else:
    # This message will only show if initialization fails
    st.warning("Chatbot is not ready. Please check the error messages above.")