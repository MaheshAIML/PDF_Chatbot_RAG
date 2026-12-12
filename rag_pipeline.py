
import os
from pathlib import Path

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import PyPDFLoader


# 1. Load environment variables
env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(env_path, override=True)

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("Google API key not found. Check your .env file.")


# 2. Initialize Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    api_key=api_key,
    temperature=0
)


# 3. Initialize embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# 4. Create prompt template
prompt = ChatPromptTemplate.from_template("""
You are a PDF question-answering assistant.

Answer using only the provided context.
Give a clear and direct answer in simple language.

If the answer is not available in the context,
say exactly:
"I couldn't find this information in the uploaded PDF."

Context:
{context}

Question:
{question}

Answer:
""")


# 5. Process PDF
def process_pdf(pdf_path):

    try:
        loader = PyPDFLoader(str(pdf_path))
        documents = loader.load()

        if not documents:
            raise ValueError("No pages found in the PDF.")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )

        chunks = splitter.split_documents(documents)

        if not chunks:
            raise ValueError(
                "No readable text found in the PDF. "
                "The PDF may be scanned."
            )

        vectorstore = FAISS.from_documents(
            chunks,
            embeddings
        )

        return vectorstore

    except Exception as e:
        raise RuntimeError(f"PDF processing failed: {e}") from e


# 6. Ask questions
def ask_pdf(question, vectorstore):

    if not question.strip():
        raise ValueError("Please enter a question.")

    try:
        # Retrieve relevant chunks
        docs = vectorstore.similarity_search(
            question,
            k=3
        )

        if not docs:
            return (
                "I couldn't find this information in the uploaded PDF.",
                []
            )

        # Extract retrieved text
        context = "\n\n".join(
            doc.page_content for doc in docs
        )

        # Generate prompt
        messages = prompt.format_messages(
            context=context,
            question=question
        )

        # Get Gemini response
        response = llm.invoke(messages)

        # Extract answer
        answer = response.content

        if isinstance(answer, list):
            answer = " ".join(
                item if isinstance(item, str)
                else item.get("text", "")
                for item in answer
                if isinstance(item, (str, dict))
            )

        # Extract PDF page numbers
        pages = sorted(set(
            doc.metadata["page"] + 1
            for doc in docs
            if isinstance(doc.metadata.get("page"), int)
        ))

        return answer, pages

    except Exception as e:
        raise RuntimeError(f"Question answering failed: {e}") from e
