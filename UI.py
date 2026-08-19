import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import os
import re
import tempfile
from pathlib import Path
from dotenv import load_dotenv
import streamlit as st
import chromadb

load_dotenv()

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
    CSVLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.retrievers.multi_query import MultiQueryRetriever

st.set_page_config(page_title="RAG Document Assistant", page_icon="📄", layout="wide")

# 1. LOAD & CLEAN FUNCTION
def load_and_clean_document(file_path: Path):
    ext = file_path.suffix.lower()
    if ext == ".pdf":
        loader = PyPDFLoader(str(file_path))
    elif ext == ".txt":
        loader = TextLoader(str(file_path), encoding="utf-8")
    elif ext in [".docx", ".doc"]:
        loader = Docx2txtLoader(str(file_path))
    elif ext == ".csv":
        loader = CSVLoader(str(file_path))
    else:
        raise ValueError(f"Unsupported file extension: {ext}")
    
    docs = loader.load()
    for doc in docs:
        text = doc.page_content
        text = text.replace('●', '* ').replace('○', '* ')
        text = re.sub(r'[ \t]+', ' ', text)
        doc.page_content = text.strip()
    return docs

# 2. VECTOR DB CREATION SETUP (Cached to prevent re-building on user input)
@st.cache_resource(show_spinner=False)
def setup_vector_db(file_bytes, file_name):
    # Save uploaded file bytes to a temporary file
    suffix = Path(file_name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
        tmp_file.write(file_bytes)
        tmp_path = Path(tmp_file.name)

    docs = load_and_clean_document(tmp_path)
    os.remove(tmp_path)

    embed_model = MistralAIEmbeddings(model="mistral-embed")

    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n\n", "\n\n", "\n", " "],
        chunk_size=1000,
        chunk_overlap=300
    )
    chunks = splitter.split_documents(docs)

    # Use EphemeralClient (In-Memory) to avoid SQLite file locking on Cloud servers
    ephemeral_client = chromadb.EphemeralClient()

    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embed_model,
        client=ephemeral_client,
        collection_name="rag_collection"
    )

    base_retriever = vector_db.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 8, "fetch_k": 30}
    )

    llm = ChatMistralAI(
        model_name="mistral-small-latest",
        temperature=0
    )

    flexible_retriever = MultiQueryRetriever.from_llm(
        retriever=base_retriever,
        llm=llm
    )

    return flexible_retriever, llm

# Session State Initialization
if "messages" not in st.session_state:
    st.session_state.messages = []

if "processed_file" not in st.session_state:
    st.session_state.processed_file = None

if "retriever" not in st.session_state:
    st.session_state.retriever = None

if "llm" not in st.session_state:
    st.session_state.llm = None

# Sidebar File Upload Section
with st.sidebar:
    st.header("📄 Document Upload")
    uploaded_file = st.file_uploader(
        "Upload a document (.pdf, .txt, .docx, .csv)",
        type=["pdf", "txt", "docx", "doc", "csv"]
    )

    if uploaded_file and uploaded_file.name != st.session_state.processed_file:
        with st.spinner("Processing document and generating vector index..."):
            # Pass raw bytes and name to facilitate caching
            file_bytes = uploaded_file.getvalue()
            retriever, llm = setup_vector_db(file_bytes, uploaded_file.name)
            
            st.session_state.retriever = retriever
            st.session_state.llm = llm
            st.session_state.processed_file = uploaded_file.name
            st.session_state.messages = []
            st.success(f"Successfully loaded: {uploaded_file.name}")

st.title("RAG Document Assistant")

# Prompt Definition
rag_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are an adaptable and strict document assistant.

INSTRUCTIONS:
1. Answer the question using ONLY the provided Context extracted from the document.
2. If the user asks for a summary, key takeaways, lists, or specific details, adapt your output format accordingly.
3. Do NOT make up facts or use knowledge outside the provided Context.
4. Match the user's language (Roman Urdu, Urdu, or English).
5. If the required information is completely missing from the Context, reply: "Context not found." """,
    ),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])

# Render Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat Input & Query Execution
if user_query := st.chat_input("Ask a question about your document..."):
    if not st.session_state.retriever or not st.session_state.llm:
        st.error("Please upload a file from the sidebar first.")
    else:
        retriever = st.session_state.retriever
        llm = st.session_state.llm
        
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner("Searching document..."):
                retrieved_docs = retriever.invoke(user_query)
                context = "\n\n".join([f"[Source Chunk {i+1}]: {d.page_content}" for i, d in enumerate(retrieved_docs)])

                final_prompt = rag_prompt.invoke({
                    "context": context,
                    "question": user_query
                })

                response = llm.invoke(final_prompt)
                answer = str(response.content)
                st.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})