## How the RAG System Works

This project implements a Retrieval-Augmented Generation (RAG) pipeline using LangChain, Chroma Vector Database, HuggingFace embeddings, and Llama 3 running locally through Ollama.

### Workflow

1. **Website Loading**
   - The target website is downloaded using the `requests` library.
   - `BeautifulSoup` extracts readable text from the HTML content.

2. **Data Cleaning**
   - URLs are removed.
   - HTML entities are cleaned.
   - Tabs, extra spaces, and unnecessary whitespace are normalized.
   - Repeated punctuation is reduced.
   - This improves embedding quality and retrieval accuracy.

3. **Document Creation**
   - The cleaned text is converted into a LangChain `Document` object.
   - Metadata such as the source URL is stored alongside the content.

4. **Text Chunking**
   - `RecursiveCharacterTextSplitter` divides the document into smaller chunks.
   - Chunk Size: 1000 characters
   - Chunk Overlap: 200 characters
   - Overlapping chunks preserve context across chunk boundaries.

5. **Embedding Generation**
   - The `sentence-transformers/all-MiniLM-L6-v2` model converts each chunk into a numerical vector (embedding).
   - Similar texts produce similar vectors, enabling semantic search.

6. **Vector Database Storage**
   - All chunk embeddings are stored in a Chroma Vector Database.
   - Chroma enables efficient similarity-based retrieval.

7. **User Query Processing**
   - The user enters a question.
   - The same embedding model converts the query into a vector.

8. **Similarity Search**
   - Chroma compares the query vector against stored chunk vectors.
   - The top 3 most relevant chunks are retrieved.

9. **Context Construction**
   - Retrieved chunks are combined into a single context block.
   - This context provides knowledge for answer generation.

10. **Prompt Engineering**
    - A structured prompt is created containing:
      - System instructions
      - Retrieved context
      - User question
    - The model is instructed to answer only from the provided context.

11. **Local LLM Generation**
    - The prompt is sent to Llama 3 running locally through Ollama.
    - No external API calls or paid services are required.

12. **Streaming Response**
    - Instead of waiting for the entire answer, tokens are streamed in real time.
    - This creates a ChatGPT-like typing experience.

### Architecture

Website
↓
BeautifulSoup
↓
Data Cleaning
↓
LangChain Document
↓
RecursiveCharacterTextSplitter
↓
MiniLM Embeddings
↓
Chroma Vector Database
↓
Similarity Search
↓
Top-K Relevant Chunks
↓
Prompt Creation
↓
Llama 3 (Ollama)
↓
Streaming Response

### Technologies Used

- Python
- LangChain
- ChromaDB
- HuggingFace Sentence Transformers
- Ollama
- Llama 3
- BeautifulSoup
- Requests

### Key Features

- Fully Local RAG Pipeline
- No OpenAI API Required
- Semantic Search using Embeddings
- Context-Aware Question Answering
- Streaming Responses
- Transparent Retrieval Process
- Cost-Free Local Inference