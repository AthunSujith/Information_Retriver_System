Information Retrieval System (RAG with Ollama)

A local Retrieval-Augmented Generation (RAG) system built using Streamlit, LangChain, FAISS, and Ollama.
The application allows users to upload PDF documents, index them into a vector store, and ask questions that are answered strictly based on the uploaded content.

Features

📄 Upload and process multiple PDF documents

🔍 Semantic search using FAISS vector store

🧠 Local LLM inference via Ollama (no cloud dependency)

📌 Context-grounded answers (RAG)

🧪 Structured outputs with grounding flag

🖥️ Interactive UI using Streamlit

Architecture Overview
PDFs
 ↓
Document Loader (PyPDF)
 ↓
Text Chunking (RecursiveCharacterTextSplitter)
 ↓
Embeddings (Ollama Embeddings)
 ↓
FAISS Vector Store
 ↓
Semantic Search
 ↓
LLM (Ollama)
 ↓
Answer (Grounded to Context)

Tech Stack

Python 3.10+

Streamlit – UI

LangChain – RAG orchestration

FAISS – Vector similarity search

Ollama – Local LLM runtime

PyPDF – PDF parsing

Project Structure
