import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

def load_and_split_documents(folder_path="data/"):
    """Loads PDFs from a folder and splits them into chunks."""
    all_docs = []
    if not os.path.exists(folder_path):
        print(f"Error: Data folder '{folder_path}' not found.")
        return None
        
    pdf_files = [f for f in os.listdir(folder_path) if f.endswith('.pdf')]
    for pdf_file in pdf_files:
        loader = PyPDFLoader(os.path.join(folder_path, pdf_file))
        all_docs.extend(loader.load())
    
    if not all_docs:
        return None

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return text_splitter.split_documents(all_docs)

def create_vector_store(chunks, embeddings, store_path="faiss_store"):
    """Creates a FAISS vector store from document chunks and saves it."""
    if not chunks:
        print("Warning: No document chunks to process.")
        return None
    
    vectorstore = FAISS.from_documents(documents=chunks, embedding=embeddings)
    vectorstore.save_local(store_path)
    return vectorstore

def load_vector_store(embeddings, store_path="faiss_store"):
    """Loads an existing FAISS vector store."""
    if not os.path.exists(store_path):
        return None
    return FAISS.load_local(store_path, embeddings, allow_dangerous_deserialization=True)