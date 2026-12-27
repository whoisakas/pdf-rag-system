
# AI PDF Assistant Using RAG

An AI-powered application that allows users to upload PDF
documents and ask questions related to their content.

Built using Python, RAG, FAISS, Gemini and Streamlit.

**Author:** Akash Yadav

**Live Demo:** https://pdf-rag-systemm.streamlit.app/

## 1. What is RAG?

RAG stands for Retrieval-Augmented Generation.

- Retrieval: Find relevant information from a document.
- Augmented: Add that information to the AI prompt.
- Generation: Generate an answer using an LLM.

Instead of depending only on the LLM's existing knowledge,
RAG provides relevant external information to the model.

This helps reduce hallucinations and generate
document-based answers.

## 2. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application logic |
| PyPDF | Extract text from PDFs |
| LangChain | Divide text into chunks |
| Sentence Transformers | Convert text into vectors |
| FAISS | Search similar vectors |
| Gemini | Generate AI answers |
| Streamlit | Create web interface |
| Python-dotenv | Load API key |
| GitHub | Store source code |
| Streamlit Cloud | Deploy application |

## 3. System Architecture

```mermaid
flowchart TD
    A[Upload PDF] --> B[Text Extraction]
    B --> C[Text Chunking]
    C --> D[Generate Embeddings]
    D --> E[FAISS Index]
    F[User Question] --> G[Question Embedding]
    G --> H[Similarity Search]
    E --> H
    H --> I[Relevant Context]
    I --> J[Gemini LLM]
    F --> J
    J --> K[Final Answer]
```

## 4. How the Project Works

### Step 1: PDF Text Extraction

PyPDF extracts text from every page of the uploaded PDF.

```python
reader = PdfReader(uploaded_file)

text = ""

for page in reader.pages:
    text += (page.extract_text() or "") + "\n"
```

Input: PDF document

Output: Plain text

### Step 2: Text Chunking

Chunking means dividing large text into smaller pieces
so that relevant information can be searched easily.

```python
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_text(text)
```

- Chunk size: Maximum target of 1000 characters.
- Chunk overlap: Up to 200 shared characters between chunks.

Overlap helps preserve information between chunks.

### Step 3: Generate Embeddings

An embedding is a numerical representation of text
that captures information about its meaning.

For example, "What is AI?" and "Explain artificial
intelligence" have similar meanings and generally
have similar embeddings.

```python
model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = model.encode(chunks)
```

Our model converts each chunk into 384 numbers.

If there are 13 chunks, the embedding shape is (13, 384).

### Step 4: Create FAISS Index

FAISS stands for Facebook AI Similarity Search.

It stores vectors in an index and helps find similar
vectors efficiently.

```python
dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(embeddings)
```

L2 distance measures the distance between vectors.
A smaller distance means the vectors are closer.

### Step 5: Retrieve Relevant Information

Convert the user's question into an embedding using
the same embedding model.

```python
question_embedding = model.encode([question])

distances, indices = index.search(
    question_embedding,
    k=min(3, len(chunks))
)
```

FAISS retrieves up to three closest matching chunks.

```python
context = "\n\n".join(
    chunks[i] for i in indices[0]
)
```

Context means the relevant document information
provided to the LLM.

### Step 6: Generate Answer Using Gemini

LLM stands for Large Language Model.

We use Google's pretrained Gemini model through an API
instead of training our own AI model.

```python
prompt = f"""
Answer using only the provided context.
If the answer is unavailable, say
"Information not found in the document."

Context:
{context}

Question:
{question}
"""
```

This is called prompt engineering: giving instructions
to an AI model to control its response.

```python
interaction = client.interactions.create(
    model="gemini-3.5-flash-lite",
    input=prompt
)
```

Gemini generates an answer using the retrieved context.

### Step 7: Display the Answer

Streamlit displays the generated answer on the website.

```python
st.markdown(interaction.output_text)
```

Users can also view the retrieved context.

## 5. Practical Example

PDF: Plant Disease Detection Report

Question: Which algorithm is used?

The application searches relevant document chunks,
retrieves information about the algorithm and sends
it to Gemini.

Answer: CNN (Convolutional Neural Network).

## 6. Project Folder Structure

```text
pdf-rag-system/
    app.py
    pdf_loader.py
    test_llm.py
    list_models.py
    requirements.txt
    README.md
    .gitignore
    .env
    venv/
    data/
```

- app.py: Complete Streamlit RAG application.
- pdf_loader.py: Initial RAG development and testing.
- test_llm.py: Tests Gemini API connection.
- list_models.py: Checks available Gemini models.
- requirements.txt: Required Python libraries.
- .env: Stores the local API key.
- .gitignore: Excludes private and unnecessary files.
- venv: Python virtual environment.
- data: Sample PDF documents.

## 7. Installation and Setup

Clone the repository:

```bash
git clone https://github.com/whoisakas/pdf-rag-system.git
cd pdf-rag-system
```

Create and activate a virtual environment (Windows Git Bash):

```bash
python -m venv venv
source venv/Scripts/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a .env file:

```env
GEMINI_API_KEY=your_api_key_here
```

Never upload the actual API key to GitHub.

Run the application:

```bash
streamlit run app.py
```

Open http://localhost:8501.

## 8. Cloud Deployment

The application is deployed using Streamlit Community Cloud.

1. Create requirements.txt and .gitignore.
2. Upload the project to GitHub.
3. Open https://share.streamlit.io.
4. Connect the GitHub repository.
5. Select main branch and app.py.
6. Select Python 3.12.
7. Configure the API key in Advanced Settings.
8. Click Deploy.

Streamlit Secrets format:

```toml
GEMINI_API_KEY = "your_api_key_here"
```

To update the deployed application:

```bash
git add .
git commit -m "Update application"
git push origin main
```

Check that private files are excluded before pushing.

## 9. Important Concepts for Revision

| Concept | Simple Meaning |
|---|---|
| RAG | Retrieve information before generating answers |
| Chunking | Divide large text into smaller pieces |
| Embedding | Convert text into numerical vectors |
| Semantic Search | Search based on meaning |
| FAISS | Find similar vectors |
| Context | Relevant information given to AI |
| Prompt | Instructions given to AI |
| LLM | AI model that generates text |
| API | Allows applications to communicate |
| Hallucination | AI generates unsupported information |

## 10. Project Configuration

- Chunk size: 1000 characters
- Chunk overlap: 200 characters
- Embedding model: all-MiniLM-L6-v2
- Embedding dimensions: 384
- Vector index: FAISS IndexFlatL2
- Top-K retrieval: Up to 3 chunks
- LLM: gemini-3.5-flash-lite
- Frontend: Streamlit

## 11. Limitations and Future Improvements

Current limitations:

- Supports one PDF at a time.
- Cannot read image-only scanned PDFs.
- Does not remember previous conversations.
- Recreates the FAISS index for each question.
- Answers may occasionally be inaccurate.
- Relevant PDF text is sent to Google's Gemini API.

Future improvements:

- Multiple PDF support
- Conversational memory
- Hybrid search and reranking
- Page-level source citations
- Persistent vector database
- User authentication

## 12. Interview Explanation

I developed an AI-powered PDF question-answering
application using Retrieval-Augmented Generation.

I used PyPDF for text extraction, LangChain for chunking,
Sentence Transformers for embeddings and FAISS for
semantic similarity search.

The relevant document chunks are passed to Gemini
to generate context-based answers.

The user interface is built using Streamlit and
deployed on Streamlit Community Cloud.

## 13. Quick Revision

Remember the complete RAG pipeline:

PDF -> Text Extraction -> Chunking -> Embeddings
-> FAISS -> Similarity Search -> Context
-> Gemini -> Answer

## Author

Akash Yadav

B.Tech - Computer Science and Engineering (AI & ML)

GitHub: https://github.com/whoisakas
