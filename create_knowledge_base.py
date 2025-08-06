import os
from models.embeddings import get_embeddings
from utils.rag_utils import load_and_split_documents, create_vector_store

def main():
    """
    This script processes documents in the 'data' folder and creates a FAISS vector store.
    Run this script once locally before deploying the Streamlit app.
    """
    print("Starting the knowledge base creation process...")

    # Load and split the documents from the 'data' folder
    print("Loading and splitting documents...")
    chunks = load_and_split_documents()
    
    if not chunks:
        print("No documents found or processed. Please check the 'data' folder.")
        return

    # Initialize the embedding model from models/embeddings.py
    print("Initializing embedding model...")
    embeddings = get_embeddings()

    # Create and save the vector store in the 'faiss_store' folder
    print("Creating and saving the vector store...")
    create_vector_store(chunks, embeddings)
    
    print("\n✅ Knowledge base created successfully in the 'faiss_store' folder!")
    print("You can now upload this folder to GitHub and run the main Streamlit app.")

if __name__ == "__main__":
    main()