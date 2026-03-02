Overview

This project is a basic Document Question Answering system built using FastAPI and FAISS. It allows users to upload documents and ask questions based on the document content.

The system uses a Retrieval-Augmented Generation (RAG) approach where relevant document chunks are retrieved using vector similarity search and then used to generate answers.

Technologies Used

Python

FastAPI

LangChain

FAISS

Sentence Transformers

Uvicorn

How It Works

Document is uploaded and split into smaller text chunks.

Each chunk is converted into embeddings (numerical vectors).

Embeddings are stored in FAISS for similarity search.

When a user asks a question:

The question is converted into an embedding.

Similar chunks are retrieved from FAISS.

Relevant context is used to generate the final answer.

Installation
git clone <repository-url>
cd <project-folder>
pip install -r requirements.txt
uvicorn app.main:app --reload

Server runs at:

http://127.0.0.1:8000
API Endpoints

POST /upload → Upload document

POST /query → Ask question

GET /docs → Swagger documentation

Learning Outcome

Understood basic RAG pipeline

Worked with vector embeddings and FAISS

Built REST APIs using FastAPI
