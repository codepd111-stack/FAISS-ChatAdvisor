# 📄 AI Career Advisor Chatbot

## 📌 Overview

This project is a basic **Document Question Answering System** built using FastAPI and FAISS.  
It allows users to upload documents and ask questions based on the document content.

The system uses a **Retrieval-Augmented Generation (RAG)** approach where relevant document chunks are retrieved using vector similarity search and then used to generate answers.

---

## 🛠 Technologies Used

- Python  
- FastAPI  
- LangChain  
- FAISS  
- Sentence Transformers  
- Uvicorn  

---

## ⚙️ How It Works

1. Document is uploaded and split into smaller text chunks.  
2. Each chunk is converted into embeddings (numerical vectors).  
3. Embeddings are stored in FAISS for similarity search.  
4. When a user asks a question:
   - The question is converted into an embedding  
   - Similar chunks are retrieved from FAISS  
   - Relevant context is used to generate the final answer  

---

## 🚀 Installation

```bash
git clone <repository-url>
cd <project-folder>
pip install -r requirements.txt
uvicorn app.main:app --reload
