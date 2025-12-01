import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import time

# ---  Knowledge Base ---
DOCUMENTS = [
    "Python is a high-level programming language, widely used in web development, data science, and artificial intelligence.",
    "Machine learning is a subset of AI that enables systems to learn from data, identify patterns, and make decisions with minimal human intervention.",
    "The process of converting text into numerical vectors is called embedding.",
    "FAISS is a library for efficient similarity search and clustering of dense vectors, developed by Facebook AI.",
    "A neural network consists of layers of nodes, or neurons, loosely inspired by the human brain.",
    "For this project, we are using the 'all-MiniLM-L6-v2' Sentence-Transformer model."
]




model = None
index = None
dimension = None


def initialize_index(documents):
    """Initializes the model and builds the FAISS index."""
    global model, index, dimension
    print("--- 🚀 Initializing Chatbot Knowledge Base ---")


    try:
        model = SentenceTransformer('all-MiniLM-L6-v2')
        print("✅ SentenceTransformer model loaded.")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return False


    document_embeddings = model.encode(documents, convert_to_tensor=False)


    dimension = document_embeddings.shape[1]


    index = faiss.IndexFlatL2(dimension)
    index.add(document_embeddings.astype('float32'))  # FAISS requires float32

    print(f"✅ FAISS Index built with {index.ntotal} documents (Dim: {dimension}).")
    return True




def search_documents(question, top_k=1):
    """Converts question to embedding and retrieves relevant document(s)."""
    global model, index

    if model is None or index is None:
        raise Exception("Chatbot index not initialized.")

    question_embedding = model.encode([question], convert_to_tensor=False).astype('float32')


    distances, indices = index.search(question_embedding, top_k)

    relevant_docs = [DOCUMENTS[i] for i in indices[0]]

    return relevant_docs, distances




def generate_response(question):
    """Generates a template-based response using the most relevant document."""
    try:
        relevant_docs, distances = search_documents(question, top_k=1)

        # The best match is the first document in the list (top_k=1)
        best_match = relevant_docs[0]
        distance = distances[0][0]

        response = (
            f"Based on the most relevant information (L2 Distance: {distance:.4f}):\n"
            f"Context: '{best_match}'\n"
            f"🤖 Bot: {best_match.split('.')[0].strip()}."
        )
        return response

    except Exception as e:
        return f"An error occurred during search or response generation: {e}"



if __name__ == "__main__":
    if initialize_index(DOCUMENTS):
        print("\n--- 💬 Chatbot Ready! ---")
        print("Ask me about Python, machine learning, or embeddings.")

        while True:
            try:
                user_question = input("\n🧑 You: ")

                if user_question.lower() in ['quit', 'exit']:
                    print("👋 Goodbye!")
                    break

                if not user_question.strip():
                    continue

                response = generate_response(user_question)
                print(response)

            except KeyboardInterrupt:
                print("\n👋 Goodbye!")
                break