import re
import requests
import bs4

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama


# ==================================================
# DATA CLEANING FUNCTION
# ==================================================

def clean_text(text):

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove HTML entities
    text = re.sub(r"&[a-zA-Z]+;", " ", text)

    # Remove tabs
    text = re.sub(r"\t+", " ", text)

    # Remove extra spaces/newlines
    text = re.sub(r"\s+", " ", text)

    # Remove repeated punctuation
    text = re.sub(r"([!?.,])\1+", r"\1", text)

    return text.strip()


# ==================================================
# LOAD WEBSITE
# ==================================================

url = "https://lilianweng.github.io/posts/2023-06-23-agent/"

print("\nLoading Website...")

response = requests.get(url)

soup = bs4.BeautifulSoup(
    response.text,
    "html.parser"
)

raw_text = soup.get_text()

print("Website Loaded Successfully")


# ==================================================
# CLEAN DATA
# ==================================================

print("\nCleaning Text...")

text = clean_text(raw_text)

print("Data Cleaning Completed")


# ==================================================
# CREATE DOCUMENT
# ==================================================

docs = [
    Document(
        page_content=text,
        metadata={"source": url}
    )
]

print("Document Created")


# ==================================================
# SPLIT DOCUMENTS
# ==================================================

print("\nSplitting Documents...")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(docs)

print(f"Total Chunks Created: {len(chunks)}")


# ==================================================
# LOAD EMBEDDING MODEL
# ==================================================

print("\nLoading Embedding Model...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding Model Loaded")


# ==================================================
# CREATE VECTOR DATABASE
# ==================================================

print("\nCreating Vector Database...")

vector_db = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="vector_db"
)

print("Vector Database Ready")


# ==================================================
# LOAD OLLAMA MODEL
# ==================================================

print("\nConnecting To Llama3...")

llm = Ollama(
    model="llama3"
)

print("Llama3 Connected Successfully")


# ==================================================
# CHAT LOOP
# ==================================================

while True:

    print("\n" + "=" * 80)

    query = input(
        "\nAsk Question (type 'exit' to quit): "
    )

    if query.lower() == "exit":

        print("\nGoodbye!")
        break

    # =============================================
    # RETRIEVAL
    # =============================================

    print("\nSearching Vector Database...")

    retrieved_docs = vector_db.similarity_search(
        query,
        k=3
    )

    print(
        f"\nRetrieved {len(retrieved_docs)} Relevant Chunks"
    )

    # =============================================
    # SHOW RETRIEVED CONTEXT
    # =============================================

    print("\n" + "=" * 80)
    print("RETRIEVED CONTEXT")
    print("=" * 80)

    for i, doc in enumerate(
        retrieved_docs,
        start=1
    ):

        print(f"\nChunk {i}")
        print("-" * 50)

        preview = doc.page_content[:500]

        print(preview)

        if len(doc.page_content) > 500:

            print("\n...[truncated]...")

    # =============================================
    # BUILD CONTEXT
    # =============================================

    context = "\n\n".join(
        doc.page_content
        for doc in retrieved_docs
    )

    # =============================================
    # PROMPT
    # =============================================

    prompt = f"""
You are a helpful AI assistant.

Answer ONLY from the provided context.

If the answer is not present in the context,
reply:

"I don't know based on the provided documents."

Context:
{context}

Question:
{query}

Answer:
"""

    # =============================================
    # STREAMING RESPONSE
    # =============================================

    print("\n" + "=" * 80)
    print("GENERATING ANSWER")
    print("=" * 80 + "\n")

    for chunk in llm.stream(prompt):

        print(
            chunk,
            end="",
            flush=True
        )

    print("\n")
