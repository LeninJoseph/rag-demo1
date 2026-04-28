import lmstudio as lms
import numpy as np
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

# Sample knowledge base (documents)
documents = [
    "Python is a high-level programming language.",
    "RAG stands for Retrieval-Augmented Generation.",
    "LM Studio is a tool for running local language models.",
    "Embeddings help in semantic search."
]

# Get the embedding model
embedding_model = lms.embedding_model("text-embedding-nomic-embed-text-v1.5")

# Simple in-memory vector store


class SimpleVectorStore:
    def __init__(self, embedding_model):
        self.embedding_model = embedding_model
        self.documents = []
        self.embeddings = []

    def add_document(self, doc):
        self.documents.append(doc)
        # Get embedding for the document
        embedding = self.embedding_model.embed([doc])[0]
        self.embeddings.append(np.array(embedding))

    def search(self, query, top_k=2):
        query_embedding = np.array(self.embedding_model.embed([query])[0])
        similarities = []
        for emb in self.embeddings:
            # Cosine similarity
            dot_product = np.dot(query_embedding, emb)
            norm_q = np.linalg.norm(query_embedding)
            norm_emb = np.linalg.norm(emb)
            similarity = dot_product / \
                (norm_q * norm_emb) if norm_q * norm_emb != 0 else 0
            similarities.append(similarity)
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        return [self.documents[i] for i in top_indices]


# Create a vector store and add documents
vector_store = SimpleVectorStore(embedding_model)

for doc in documents:
    vector_store.add_document(doc)

# Get the LLM
llm = ChatOpenAI(base_url="http://127.0.0.1:1234/v1", api_key="not-needed")

# Example query
query = "What is RAG?"

# Retrieve relevant documents
relevant_docs = vector_store.search(query)
context = "\n".join(relevant_docs)

# Create prompt for RAG
prompt = f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"

# Generate answer
response = llm.invoke(prompt)
print("Query:", query)
print("Answer:", response)
