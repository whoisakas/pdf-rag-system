from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

reader = PdfReader("data/sample.pdf")

text = ""

for page in reader.pages:
    text += page.extract_text() + "\n"

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_text(text)

model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = model.encode(chunks)

print("Total chunks:", len(chunks))
print("Embedding shape:", embeddings.shape)
print("First embedding:", embeddings[0])

import faiss

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(embeddings)

print("Vectors stored in FAISS:", index.ntotal)

question = input("Ask a question: ")

question_embedding = model.encode([question])

distances, indices = index.search(question_embedding, k=1)

print("\nMost relevant chunk:")
print(chunks[indices[0][0]])

print("\nDistance:", distances[0][0])



import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

context = chunks[indices[0][0]]

prompt = f"""
Answer the question using only the provided context.
If the answer is not available in the context,
say "Information not found in the document."

Context:
{context}

Question:
{question}
"""


interaction = client.interactions.create(
    model="gemini-3.5-flash-lite",
    input=prompt
)

print("\nAI Answer:")
print(interaction.output_text)