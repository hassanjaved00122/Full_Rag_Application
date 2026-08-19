import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import os
import shutil
import re
from pathlib import Path
from dotenv import load_dotenv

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
# from langchain_core.output_parsers import StrOutputParser
from langchain_classic.retrievers.multi_query import MultiQueryRetriever

# 1. LOAD & CLEAN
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

user_input = input("File path enter (.pdf, .txt, .docx, .csv): ").strip('\'"')
file_path = Path(user_input)

if not file_path.is_file():
    print(f"Error: Path '{file_path}' - File not found!")
    exit()

docs = load_and_clean_document(file_path)
print(f"Successfully loaded and cleaned: {file_path.name}")

# Embeddings & Chunking
embed_model = MistralAIEmbeddings(model="mistral-embed")

splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n\n", "\n\n", "\n", " "],
    chunk_size=1000,
    chunk_overlap=300
)
chunks = splitter.split_documents(docs)

db_path = "Chroma_DB_Universal"
if os.path.exists(db_path):
    shutil.rmtree(db_path)

vector_db = Chroma.from_documents(
    documents=chunks,
    embedding=embed_model,
    persist_directory=db_path,
    collection_name="rag_collection"
)

# Base MMR Retriever
base_retriever = vector_db.as_retriever(
    search_type="mmr",
    
    search_kwargs={"k": 8, "fetch_k": 30}
)

llm = ChatMistralAI(
    model_name="mistral-small-latest",
    temperature=0
)

# Multi-Query Expansion Retriever (Flexibility to handles any user input)
flexible_retriever = MultiQueryRetriever.from_llm(
    retriever=base_retriever,
    llm=llm
)

# Flexible System Prompt
rag_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are an adaptable and strict document assistant.

INSTRUCTIONS:
1. Answer the question using ONLY the provided Context extracted from the document.
2. If the user asks for a summary, key takeaways, lists, or specific details, adapt your output format accordingly.
3. Do NOT make up facts or use knowledge outside the provided Context.
4. Match the user's language (Roman Urdu, Urdu, or English).
5. If the required information is completely missing from the Context, reply: "Context mein yeh jankari nahi hai." """,
    ),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])

print("\n--- Flexible RAG Query System Ready ('q' to exit) ---")

while True:
    user_query = input("\nYou: ").strip()
    if user_query.lower() == "q":
        break
    if not user_query:
        continue

    # MultiQueryRetriever handles query re-writing automatically
    retrieved_docs = flexible_retriever.invoke(user_query)
    
    context = "\n\n".join([f"[Source Chunk {i+1}]: {d.page_content}" for i, d in enumerate(retrieved_docs)])

    final_prompt = rag_prompt.invoke({
        "context": context,
        "question": user_query
    })

    response = llm.invoke(final_prompt)
    
    print("\n@@@@@@@@@ Answer @@@@@@@@@")
    print(response.content)