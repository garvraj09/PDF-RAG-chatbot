import os
import pymupdf
import ollama
import chromadb

# ─── CONFIG ───────────────────────────────────────────────
COLLECTION_NAME = "my_pdf"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2"
CHUNK_SIZE = 500  # characters per chunk
TOP_K = 3         # number of relevant chunks to retrieve
# ──────────────────────────────────────────────────────────


def extract_text_from_pdf(path):
    """Extract all text from a PDF file."""
    try:
        doc = pymupdf.open(path)

        full_text = ""

        for page in doc:
            full_text += page.get_text()

        doc.close()

        return full_text

    except Exception as e:
        print(f" Error reading PDF: {e}")
        return ""


def chunk_text(text, chunk_size=CHUNK_SIZE):
    """Split text into chunks of roughly equal size."""
    chunks = []

    start = 0

    while start < len(text):
        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start = end

    return chunks


def build_vector_store(chunks):
    """Store chunks in ChromaDB with embeddings."""

    client = chromadb.Client()

    # Delete old collection if it exists
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(COLLECTION_NAME)

    print(f"\nEmbedding {len(chunks)} chunks into ChromaDB...")

    for i, chunk in enumerate(chunks):

        # Generate embedding using Ollama
        embedding_response = ollama.embeddings(
            model=EMBED_MODEL,
            prompt=chunk
        )

        embedding = embedding_response.embedding

        # Store chunk + embedding in ChromaDB
        collection.add(
            ids=[str(i)],
            embeddings=[embedding],
            documents=[chunk]
        )

        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(chunks)} chunks done...")

    print("\n✓ PDF loaded into ChromaDB successfully!")

    return collection


def get_relevant_chunks(question, collection, top_k=TOP_K):
    """Find the most relevant chunks for a question."""

    # Embed the question
    embedding_response = ollama.embeddings(
        model=EMBED_MODEL,
        prompt=question
    )

    question_embedding = embedding_response.embedding

    # Search ChromaDB
    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=top_k
    )

    return results["documents"][0]


def ask_question(question, collection):
    """Retrieve relevant context and ask Llama."""

    # Step 1: Retrieve relevant chunks
    relevant_chunks = get_relevant_chunks(
        question,
        collection
    )

    # Step 2: Combine chunks
    context = "\n\n---\n\n".join(relevant_chunks)

    # Step 3: Build prompt
    prompt = f"""
You are a helpful document assistant.

Answer the user's question ONLY using the information provided
in the document context below.

If the answer cannot be found in the provided context, say:
"I could not find that information in the document."

Do not make up information or use outside knowledge.

DOCUMENT CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

    # Step 4: Ask Llama
    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.message.content


def get_pdf_path():
    """Ask the user to provide the PDF path."""

    print("\n" + "=" * 50)
    print("       📄 PDF RAG CHATBOT")
    print("=" * 50)

    print("\nEnter the path of the PDF you want to chat with.")
    print("Example:")
    print(r"D:\Documents\machine_learning.pdf")

    while True:

        pdf_path = input("\nPDF Path: ").strip()

        # Remove quotes if user pasted a quoted path
        pdf_path = pdf_path.strip('"').strip("'")

        # Check if file exists
        if not os.path.exists(pdf_path):
            print("❌ File not found.")
            print("Please enter a valid PDF path.")

            continue

        # Check extension
        if not pdf_path.lower().endswith(".pdf"):
            print("❌ This file is not a PDF.")
            print("Please provide a .pdf file.")

            continue

        return pdf_path


def main():

    # ─────────────────────────────────────────────
    # STEP 1: Get PDF from user
    # ─────────────────────────────────────────────

    pdf_path = get_pdf_path()

    print("\nReading PDF...")

    # ─────────────────────────────────────────────
    # STEP 2: Extract text
    # ─────────────────────────────────────────────

    text = extract_text_from_pdf(pdf_path)

    if not text.strip():
        print("\n❌ Could not extract any text from this PDF.")
        print("The PDF may be scanned/image-based or empty.")
        return

    print(f"✓ Extracted {len(text)} characters from PDF")

    # Show preview
    print("\n--- PDF Preview ---")
    print(text[:500])
    print("-------------------")

    # ─────────────────────────────────────────────
    # STEP 3: Chunk text
    # ─────────────────────────────────────────────

    chunks = chunk_text(text)

    print(f"\n✓ Split into {len(chunks)} chunks")

    # ─────────────────────────────────────────────
    # STEP 4: Build vector store
    # ─────────────────────────────────────────────

    collection = build_vector_store(chunks)

    # ─────────────────────────────────────────────
    # STEP 5: Chat
    # ─────────────────────────────────────────────

    print("\n" + "=" * 50)
    print("CHAT STARTED")
    print("=" * 50)

    print("\nAsk questions about your PDF.")
    print("Type 'exit' to quit.")
    print("-" * 50)

    while True:

        question = input("\nYou: ").strip()

        if not question:
            continue

        if question.lower() == "exit":
            print("\nGoodbye! 👋")
            break

        try:
            answer = ask_question(
                question,
                collection
            )

            print(f"\nAssistant: {answer}")

        except Exception as e:
            print(f"\n❌ Error: {e}")


if __name__ == "__main__":
    main()