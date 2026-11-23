from pathlib import Path

from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma


# Project path
BASE_DIR = Path(__file__).resolve().parent
DB_DIR = BASE_DIR / "db"


# Load embedding model
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)


# Connect to ChromaDB
vectorstore = Chroma(
    collection_name="resume_collection",
    embedding_function=embeddings,
    persist_directory=str(DB_DIR)
)


# Test question
question = "What programming languages are mentioned in the resume?"


# Retrieve relevant chunks
results = vectorstore.similarity_search(
    question,
    k=6
)


# Display results
print("\nQUESTION:")
print(question)

print("\nRETRIEVED CHUNKS:")

for i, doc in enumerate(results, start=1):
    print(f"\n--- Chunk {i} ---")
    print(doc.page_content)