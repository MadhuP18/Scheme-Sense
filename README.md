# SchemeSense

An intelligent chatbot.This app helps users discover and understand government schemes for startups and small businesses in India.

## Description

SchemeSense is a smart Streamlit-based assistant designed to simplify access to Indian government schemes for entrepreneurs, startups, and micro-enterprises. Using document-based retrieval and the Groq API for natural responses, it provides clear answers from real policy documents like MUDRA, PMEGP, and Startup India.

## Features

* **Conversational Q&A:** Ask questions in natural language about various MSME and Startup India schemes.
* **Retrieval-Augmented Generation (RAG):** The chatbot's core knowledge comes from official government policy documents.
* **Live Web Search:** For questions that cannot be answered by the local documents, the chatbot performs a real-time web search to find the latest information.
* **Adjustable Response Modes:** Users can switch between **Concise** and **Detailed** answers to fit their needs.

## How to Run Locally

1. **Clone the repository:**
    ```bash
    git clone <your-repo-url>
    cd <your-repo-name>
    ```

2. **Create and activate a virtual environment:**
    ```bash
    python -m venv venv
    .\venv\Scripts\activate   # On Windows
    # OR
    source venv/bin/activate  # On Mac/Linux
    ```

3. **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

4. **Add API Keys:**  
   Create a `.env` file in the root directory and add your API keys:
    ```
    GROQ_API_KEY="YOUR_GROQ_KEY"
    GOOGLE_API_KEY="YOUR_GOOGLE_KEY"
    TAVILY_API_KEY="YOUR_TAVILY_KEY"
    ```

5. **Build the Knowledge Base (Run Once):**
    ```bash
    python models/embeddings.py
    ```

6. **Run the Streamlit app:**
    ```bash
    streamlit run app.py
    ```

---

## 📄 Documents Used

- MUDRA Scheme Guidelines
- PMEGP Guidelines
- Startup India Seed Fund Guidelines

---

