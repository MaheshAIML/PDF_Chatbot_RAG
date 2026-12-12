# PDF Chatbot Using RAG
An AI-powered PDF Question Answering Chatbot built using Retrieval-Augmented Generation (RAG).


## Technologies Used
Python

Streamlit

LangChain

Google Gemini

HuggingFace Embeddings

FAISS

PyPDFLoader


## Features
Upload PDF documents

Extract and split PDF text into chunks

Generate embeddings using HuggingFace

Store embeddings using FAISS

Retrieve relevant information using similarity search

Generate answers using Google Gemini

Display source page numbers


## How to Run
1. Clone this repository.

2. Install dependencies.
    pip install -r requirements.txt

3. Create a .env file and add your Google API key.
    GOOGLE_API_KEY=your_api_key

4. Run the application.
    streamlit run app.py


## Project Structure
app.py – Streamlit frontend

rag.py – RAG backend

requirements.txt – Dependencies


## Author
Mahesh Reddy
