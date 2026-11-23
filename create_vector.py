from pathlib import Path
import re

from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma


# Project paths
BASE_DIR = Path(__file__).resolve().parent
DOCUMENTS_DIR = BASE_DIR / "documents"
DB_DIR = BASE_DIR / "db"

PDF_PATH = DOCUMENTS_DIR / "Aditya_Sugandhi_Resume.pdf"


# Load resume PDF
def load_resume():
    reader = PdfReader(str(PDF_PATH))

    text = ""

    for page in reader.pages:
        text += page.extract_text() or ""

    return text


# Clean text
def clean_text(text):
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


# Split resume into chunks
def split_text(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100
    )

    chunks = splitter.split_text(text)

    return chunks


# Load resume
resume_text = load_resume()

cleaned_text = clean_text(resume_text)

chunks = split_text(cleaned_text)

print(f"Total chunks created: {len(chunks)}")


# Load embedding model
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)


# Delete old database collection
vectorstore = Chroma(
    collection_name="resume_collection",
    embedding_function=embeddings,
    persist_directory=str(DB_DIR)
)

vectorstore.delete_collection()


# Create fresh vector database
vectorstore = Chroma.from_texts(
    texts=chunks,
    embedding=embeddings,
    collection_name="resume_collection",
    persist_directory=str(DB_DIR)
)


print("\nResume successfully stored in ChromaDB!")
print(f"Total chunks stored: {len(chunks)}")