
import streamlit as st
import hashlib
from io import BytesIO

from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma


# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Resume AI Assistant",
    page_icon="📄",
    layout="wide"
)


# ---------------- SIDEBAR ----------------
with st.sidebar:

    st.title("📄 Resume AI")
    st.write("Personal Resume Assistant")

    st.divider()

    uploaded_file = st.file_uploader(
        "Upload your resume",
        type=["pdf"]
    )

    if st.button("➕ New Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.markdown("### About")
    st.write(
        "This AI assistant answers questions "
        "based on resume information using RAG."
    )

    st.markdown("### Technologies")
    st.write("🐍 Python")
    st.write("🦜 LangChain")
    st.write("🦙 Ollama")
    st.write("🗄️ ChromaDB")
    st.write("🌐 Streamlit")


# ---------------- MAIN PAGE ----------------
st.title("Resume AI Assistant")
st.caption("Ask questions about experience, skills, projects, and education.")


# ---------------- INITIALIZE CHAT HISTORY ----------------
if "messages" not in st.session_state:
    st.session_state.messages = []


# ---------------- LOAD MODELS ----------------
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

llm = ChatOllama(
    model="llama3.2",
    temperature=0
)


# ---------------- VECTOR DATABASE ----------------
DB_DIR = "db"
COLLECTION_NAME = "resume_collection"

vectorstore = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=DB_DIR
)


# ---------------- PROCESS UPLOADED PDF ----------------
if uploaded_file is not None:

    file_hash = hashlib.md5(
        uploaded_file.getvalue()
    ).hexdigest()

    if st.session_state.get("uploaded_file_hash") != file_hash:

        try:
            with st.spinner("Processing uploaded resume..."):

                pdf_reader = PdfReader(
                    BytesIO(uploaded_file.getvalue())
                )

                resume_text = ""

                for page in pdf_reader.pages:
                    resume_text += page.extract_text() or ""

                if not resume_text.strip():
                    st.error("Could not extract text from this PDF.")
                    st.stop()

                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=700,
                    chunk_overlap=100
                )

                chunks = text_splitter.split_text(resume_text)

                vectorstore.delete_collection()

                vectorstore = Chroma.from_texts(
                    texts=chunks,
                    embedding=embeddings,
                    collection_name=COLLECTION_NAME,
                    persist_directory=DB_DIR
                )

                st.session_state.uploaded_file_hash = file_hash
                st.session_state.uploaded_file_name = uploaded_file.name

                st.session_state.messages = []

            st.success(
                f"Resume uploaded successfully: {uploaded_file.name}"
            )

        except Exception as e:
            st.error(f"Error processing PDF: {e}")


# ---------------- DISPLAY UPLOADED FILE ----------------
if "uploaded_file_name" in st.session_state:

    st.info(
        f"📄 Active Resume: {st.session_state.uploaded_file_name}"
    )


# ---------------- DISPLAY CHAT HISTORY ----------------
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant" and "sources" in message:

            with st.expander("📚 View retrieved resume sources"):

                for i, source in enumerate(
                    message["sources"], start=1
                ):

                    st.markdown(f"**Source {i}**")
                    st.write(source)


# ---------------- CHAT INPUT ----------------
question = st.chat_input(
    "Ask anything about the resume..."
)


if question:

    st.chat_message("user").markdown(question)

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    try:

        # Retrieve ALL documents from ChromaDB
        stored_data = vectorstore.get(
            include=["documents"]
        )

        results = [
            Document(page_content=text)
            for text in stored_data["documents"]
            if text
        ]

        # Prepare complete resume context
        context = "\n\n".join(
            doc.page_content for doc in results
        )

        prompt = f"""
You are a resume AI assistant.

Answer questions using only the resume context below.

Rules:
- Give clear and direct answers.
- Use bullet points when appropriate.
- Include ALL relevant information from the context.
- Do not omit matching items when asked to list them.
- Do not invent information.
- If the answer is missing, say it is not mentioned in the resume.

Resume Context:
{context}

Question:
{question}

Answer:
"""

        with st.chat_message("assistant"):

            with st.spinner("Analyzing resume..."):

                response = llm.invoke(prompt)

                answer = response.content

                st.markdown(answer)

                with st.expander("📚 View retrieved resume sources"):

                    for i, doc in enumerate(
                        results, start=1
                    ):

                        st.markdown(f"**Source {i}**")
                        st.write(doc.page_content)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": [
                doc.page_content for doc in results
            ]
        })

    except Exception as e:

        st.error(f"Error generating answer: {e}")
