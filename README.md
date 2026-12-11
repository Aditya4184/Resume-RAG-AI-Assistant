# Resume AI Assistant — RAG Application

A locally running AI-powered Resume Assistant that allows users to upload a resume in PDF format and ask questions about their skills, education, projects, technical knowledge, and other resume details.

The application uses Retrieval-Augmented Generation (RAG) to provide answers based on the uploaded resume rather than relying solely on the language model's general knowledge.

## Features

- Upload a resume in PDF format
- Extract text from PDF documents
- Split resume text into smaller chunks
- Generate embeddings using Ollama
- Store resume chunks in ChromaDB
- Retrieve stored resume context for user questions
- Generate answers using a locally running LLM
- Display retrieved source chunks for transparency
- Chat interface built using Streamlit
- Clear conversation using the New Chat feature

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| Streamlit | Web-based user interface |
| LangChain | LLM and document processing workflow |
| Ollama | Local AI model execution |
| Llama 3.2 | Answer generation |
| Nomic Embed Text | Text embeddings |
| ChromaDB | Vector database |
| PyPDF | PDF text extraction |

## Project Workflow

1. User uploads a resume PDF.
2. The application extracts text from the PDF.
3. The extracted text is divided into chunks.
4. Ollama generates embeddings for the text chunks.
5. ChromaDB stores the chunks and their embeddings.
6. When a user asks a question, the application retrieves the stored resume chunks.
7. Retrieved resume content is passed to Llama 3.2.
8. The LLM generates an answer based on the resume context.
9. The answer and retrieved sources are displayed in Streamlit.

## RAG Architecture

```text
              Resume PDF
                  |
                  v
            PDF Extraction
               (PyPDF)
                  |
                  v
           Text Chunking
       (RecursiveCharacterTextSplitter)
                  |
                  v
          Text Embeddings
         (Nomic Embed Text)
                  |
                  v
             ChromaDB
          (Vector Storage)
                  |
                  v
         User Question
                  |
                  v
       Retrieve Resume Chunks
                  |
                  v
      Resume Context + Question
                  |
                  v
           Llama 3.2
                  |
                  v
          Generated Answer
                  |
                  v
          Streamlit Interface
```

## Project Structure

```text
Resume_Rag/
│
├── documents/
│   └── Aditya_Sugandhi_Resume.pdf
│
├── db/
│   └── ChromaDB persistent storage
│
├── app.py
├── create_vector.py
├── test_retrieval.py
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Aditya4184/Resume-RAG-AI-Assistant.git

cd Resume-RAG-AI-Assistant
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Install Ollama

Download and install Ollama from:

https://ollama.com/

### 6. Download the required models

```bash
ollama pull llama3.2
```

```bash
ollama pull nomic-embed-text
```

### 7. Run the application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

Upload a resume PDF and start asking questions.

## Example Questions

- What programming languages are mentioned in the resume?
- Explain my technical skills.
- What projects have I worked on?
- Summarize my educational background.
- What technologies are used in my projects?
- What databases are mentioned in my resume?

## Privacy

The application is designed to run locally using Ollama. Resume processing, embedding generation, vector storage, and answer generation are handled locally on the machine running the application.

Do not upload personal resumes or other sensitive documents to a public GitHub repository.

## Future Improvements

- Support multiple resumes
- Resume selection and management
- Improve document retrieval
- Add conversation export
- Improve PDF parsing
- Add support for DOCX resumes
- Add resume analysis and job-description matching

## Author

Aditya Sugandhi

Computer Science Engineering Graduate | Python | Generative AI | RAG | Data & AI
