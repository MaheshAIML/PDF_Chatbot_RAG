
import streamlit as st
import tempfile
import hashlib
from pathlib import Path

from rag_pipeline import process_pdf, ask_pdf


# 1. Page configuration
st.set_page_config(
    page_title="PDF Chatbot",
    page_icon="📄",
    layout="centered"
)


# 2. Website title
st.title("📄 PDF Chatbot")
st.write("Upload a PDF and ask questions about its content.")


# 3. Initialize session state
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "pdf_hash" not in st.session_state:
    st.session_state.pdf_hash = None

if "messages" not in st.session_state:
    st.session_state.messages = []


# 4. Upload PDF
uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)


# 5. Process uploaded PDF
if uploaded_file is not None:

    pdf_bytes = uploaded_file.getvalue()

    current_hash = hashlib.sha256(
        pdf_bytes
    ).hexdigest()

    if current_hash != st.session_state.pdf_hash:

        try:
            with st.spinner("Processing your PDF..."):

                with tempfile.NamedTemporaryFile(
                    suffix=".pdf",
                    delete=False
                ) as temp_file:

                    temp_file.write(pdf_bytes)
                    temp_path = temp_file.name

                try:
                    vectorstore = process_pdf(temp_path)

                finally:
                    Path(temp_path).unlink(missing_ok=True)

                st.session_state.vectorstore = vectorstore
                st.session_state.pdf_hash = current_hash
                st.session_state.messages = []

            st.success("PDF processed successfully!")

        except Exception as e:
            st.error(str(e))


# 6. Display previous chat messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.write(message["content"])

        if message.get("pages"):
            st.caption(
                "Source pages: " +
                ", ".join(map(str, message["pages"]))
            )


# 7. Chat input
question = st.chat_input(
    "Ask a question about your PDF..."
)


# 8. Generate answer
if question:

    if st.session_state.vectorstore is None:

        st.warning("Please upload a PDF first.")

    else:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):

            try:
                with st.spinner("Finding your answer..."):

                    answer, pages = ask_pdf(
                        question,
                        st.session_state.vectorstore
                    )

                st.write(answer)

                if pages:
                    st.caption(
                        "Source pages: " +
                        ", ".join(map(str, pages))
                    )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "pages": pages
                })

            except Exception as e:

                st.error(str(e))


