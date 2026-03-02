# app.py

import streamlit as st
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.llms import Ollama
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain
from langchain.retrievers import EnsembleRetriever

# Set page config
st.set_page_config(page_title="AI Career Advisor", layout="centered")
st.title("💼 AI Career Advisor Chatbot")

# Upload resume
with st.sidebar:
    st.header("📄 Upload Your Resume")
    uploaded_resume = st.file_uploader("Upload resume (PDF)", type=["pdf"])
    st.markdown("---")
    st.caption("🧠 Preloaded: Shortage Jobs & Opportunity Card")

# Load and cache reference documents (shortage + opportunity card)
@st.cache_resource
def load_reference_retriever():
    ref_docs = []
    for file in ["Shortage occupations.pdf", "opportunity-card-data.pdf"]:
        file_path = os.path.join("static", file)
        loader = PyPDFLoader(file_path)
        ref_docs.extend(loader.load())

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    split_docs = splitter.split_documents(ref_docs)

    embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(split_docs, embedding)
    return vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 6})

# Load and process user resume
def load_resume(file_path):
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    return splitter.split_documents(docs)

# Build the ConversationalRetrievalChain
def build_chain(resume_docs, reference_retriever):
    embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    resume_vectorstore = FAISS.from_documents(resume_docs, embedding)

    ensemble_retriever = EnsembleRetriever(
        retrievers=[reference_retriever, resume_vectorstore.as_retriever()],
        weights=[0.5, 0.5]
    )

    llm = Ollama(model="llama3.2", temperature=0.3)
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=ensemble_retriever,
        memory=memory
    )
    return chain

# Main logic
if uploaded_resume:
    os.makedirs("temp", exist_ok=True)
    temp_path = os.path.join("temp", uploaded_resume.name)
    with open(temp_path, "wb") as f:
        f.write(uploaded_resume.read())

    with st.spinner("Processing your resume and job data..."):
        resume_docs = load_resume(temp_path)
        reference_retriever = load_reference_retriever()
        qa_chain = build_chain(resume_docs, reference_retriever)

    st.success("✅ All set! You can now ask questions below.")

    # Initialize chat history
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Input field
    question = st.text_input(
        "Ask something about your career, resume, or job options 👇",
        placeholder="e.g., What jobs suit my profile? How do I qualify for the opportunity card?"
    )

    if question:
        with st.spinner("Thinking..."):
            response = qa_chain({"question": question})
            answer = response["answer"]

            st.session_state.chat_history.append(("🧑 You", question))
            st.session_state.chat_history.append(("🤖 AI", answer))

        for sender, msg in st.session_state.chat_history:
            st.markdown(f"**{sender}:** {msg}")
else:
    st.info("👆 Upload your resume in PDF format from the sidebar to get started.")

