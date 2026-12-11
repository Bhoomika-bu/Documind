import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="DocuMind", page_icon="📚")
st.title("📚 DocuMind")
st.subheader("Document Intelligence Assistant")

files = st.file_uploader(
    "Upload PDF Documents",
    type=["pdf"],
    accept_multiple_files=True
)

documents = []

if files:
    for file in files:
        reader = PdfReader(file)
        for page_no, page in enumerate(reader.pages, start=1):
            text = page.extract_text()
            if text and text.strip():
                documents.append({
                    "text": text,
                    "name": file.name,
                    "page": page_no
                })

    st.success(f"{len(files)} PDF file(s) uploaded!")

    if documents:
        question = st.text_input("Ask a question about your documents")

        if st.button("Find Answer"):
            if question.strip():
                texts = [doc["text"] for doc in documents]
                vectorizer = TfidfVectorizer(stop_words="english")
                matrix = vectorizer.fit_transform(texts + [question])

                scores = cosine_similarity(
                    matrix[-1], matrix[:-1]
                ).flatten()

                best = scores.argsort()[::-1][:3]

                st.subheader("Relevant Information")

                for index in best:
                    if scores[index] > 0:
                        doc = documents[index]
                        st.write(doc["text"][:1000])
                        st.caption(
                            f"Source: {doc['name']} | Page: {doc['page']}"
                        )
                        st.divider()
            else:
                st.warning("Please enter a question.")
    else:
        st.warning("No readable text found in the PDFs.")
else:
    st.info("Upload a PDF to get started.")