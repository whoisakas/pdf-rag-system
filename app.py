import streamlit as st
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

st.set_page_config(page_title="AI PDF Assistant")

st.title("AI PDF Assistant")

st.write("Upload your PDF and ask questions.")

@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)

question = st.text_input("Ask a question")

st.caption("Relevant PDF text will be sent to Google's Gemini API.")

if st.button("Generate Answer"):
    if uploaded_file and question:

        reader = PdfReader(uploaded_file)

        text = ""

        for page in reader.pages:
            text += (page.extract_text() or "") + "\n"

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        chunks = splitter.split_text(text)

        if chunks:
            with st.spinner("Searching document..."):

                embeddings = model.encode(chunks)

                dimension = embeddings.shape[1]

                index = faiss.IndexFlatL2(dimension)

                index.add(embeddings)

                question_embedding = model.encode([question])

                distances, indices = index.search(
                    question_embedding,
                    k=min(3, len(chunks))
                )

                context = "\n\n".join(
                    chunks[i] for i in indices[0]
                )

            prompt = f"""
Answer the question using only the provided context.
If the answer is not available in the context,
say "Information not found in the document."

Context:
{context}

Question:
{question}
"""

            with st.spinner("Generating AI answer..."):
                try:
                    interaction = client.interactions.create(
                        model="gemini-3.5-flash-lite",
                        input=prompt
                    )

                    st.subheader("AI Answer")
                    st.markdown(interaction.output_text)

                except Exception:
                    st.error("Gemini request failed. Please try again.")

            with st.expander("View Retrieved Context"):
                st.write(context)

        else:
            st.warning("No readable text found in the PDF.")

    else:
        st.warning("Please upload a PDF and enter a question.")