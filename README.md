Simple RAG Chatbot (Retrieval-Augmented Generation Core)

🎯 Project Overview

This project implements a basic Retrieval-Augmented Generation (RAG) system core using local, open-source libraries. It demonstrates the ability to convert a static knowledge base (hardcoded documents in this version) into a searchable vector space and retrieve the most relevant context to answer a user's question.

This architecture is fundamental to modern Q&A applications and showcase skills in vector embeddings, similarity search, and information retrieval.

🚀 Key Technologies Used

faiss-cpu: For high-performance vector storage and similarity search.

sentence-transformers: To generate dense vector embeddings from text (using the all-MiniLM-L6-v2 model).

numpy: For efficient numerical operations required by FAISS.

Python: The core language for the application logic.

🛠️ Setup and Installation

1. Prerequisites

Ensure you have Python (3.8+) installed.

2. Virtual Environment Setup

It is highly recommended to use a virtual environment to manage dependencies for this project.

# Create the environment (if you don't have one)
python -m venv .venv

# Activate the environment (Windows)
.venv\Scripts\activate

# Activate the environment (macOS/Linux)
source .venv/bin/activate


3. Install Dependencies

Install all required Python libraries using pip:

pip install faiss-cpu sentence-transformers numpy


🧠 How It Works

The chatbot pipeline follows three main steps:

Initialization (initialize_index): The fixed DOCUMENTS list is passed to the SentenceTransformer model, which converts each document into a high-dimensional numerical vector (embedding). These embeddings are then stored in the FAISS index for rapid searching.

Retrieval (search_documents): When a user asks a question, that question is also converted into an embedding. FAISS efficiently compares the query embedding against all document embeddings to find the one with the smallest L2 distance (highest similarity).

Response (generate_response): The best-matched document is retrieved, and the bot uses its content to construct a simple, grounded answer, along with the calculated L2 distance (relevance score).

▶️ Usage

To run the chatbot, execute the main Python file:

python chatbox.py


Example Session:

--- 🚀 Initializing Chatbot Knowledge Base ---
✅ SentenceTransformer model loaded.
✅ FAISS Index built with 6 documents (Dim: 384).

--- 💬 Chatbot Ready! ---
Ask me about Python, machine learning, or embeddings.

🧑 You: What is embedding?
Based on the most relevant information (L2 Distance: 0.1234):
Context: 'The process of converting text into numerical vectors is called embedding.'
🤖 Bot: The process of converting text into numerical vectors is called embedding.

🧑 You: quit
👋 Goodbye!
