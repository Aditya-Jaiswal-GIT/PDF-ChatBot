import streamlit as st
import tempfile
import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# -----------------------------
# Streamlit Page Config
# -----------------------------
st.set_page_config(
    page_title="PDF Q&A Bot",
    page_icon="📘",
    layout="centered"
)

st.title("📘 PDF Question Answering Bot")
st.caption("Upload any PDF and ask questions (Powered by Ollama + LangChain)")

# -----------------------------
# PDF Upload
# -----------------------------
uploaded_file = st.file_uploader(
    "Upload a PDF file",
    type=["pdf"]
)

# -----------------------------
# Build Vector DB from PDF
# -----------------------------
@st.cache_resource
def build_vector_db(pdf_path):
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(documents)

    embeddings = OllamaEmbeddings(model="bge-m3")

    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    return vector_db


# -----------------------------
# Prompt & LLM
# -----------------------------
prompt = ChatPromptTemplate.from_template(
    """
You are an extraction system.

Use ONLY the context to answer.

If the question asks for:
- "types", "list", or "kinds": list ALL items mentioned in the context
- a definition: give the definition

Context:
{context}

Question:
{question}

Rules:
- Do NOT add outside information
- Do NOT remove items present in the context
- Output a complete answer
"""
)

llm = ChatOllama(model="llama3.2", temperature=0)
parser = StrOutputParser()

chain = prompt | llm | parser


# -----------------------------
# Question Input
# -----------------------------
if uploaded_file is not None:
    # Save uploaded PDF to temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.read())
        pdf_path = tmp_file.name

    st.success("PDF uploaded successfully!")

    vector_db = build_vector_db(pdf_path)
    retriever = vector_db.as_retriever(search_kwargs={"k": 3})

    question = st.text_input("Enter your question from the PDF:")

    if st.button("Ask Question"):
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Searching PDF and generating answer..."):
                docs = retriever.invoke(question)

                context = "\n\n".join(
                    dict.fromkeys(doc.page_content for doc in docs)
                )

                context = (
                    context.replace("§", "\n")
                           .replace("Ø", "-")
                )

                answer = chain.invoke({
                    "context": context,
                    "question": question
                })

            st.subheader("🤖 Answer")
            st.write(answer)

    # Cleanup temp file (optional)
    if os.path.exists(pdf_path):
        os.remove(pdf_path)
else:
    st.info("Please upload a PDF to get started.")
