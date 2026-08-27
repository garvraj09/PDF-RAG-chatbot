# PDF RAG Chatbot

A simple chatbot that can answer questions from a PDF using **RAG (Retrieval-Augmented Generation)**.

The project uses **Ollama and Llama 3.2** to generate answers and **ChromaDB** to store and search the document embeddings.

## How it works

The PDF is first read using PyMuPDF and its text is divided into smaller chunks. Each chunk is converted into an embedding using `nomic-embed-text` and stored in ChromaDB.

When a question is asked, the question is also converted into an embedding. ChromaDB finds the most relevant parts of the PDF and those parts are passed to Llama 3.2 as context.

```text
PDF
 ↓
Extract text
 ↓
Split into chunks
 ↓
Create embeddings
 ↓
Store in ChromaDB
 ↓
User asks a question
 ↓
Find relevant chunks
 ↓
Llama 3.2
 ↓
Answer
```

## Tech Stack

- Python
- PyMuPDF
- ChromaDB
- Ollama
- Llama 3.2
- Nomic Embed Text

## Project Structure

```text
PDF-RAG-chatbot/
│
├── rag_chat.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Requirements

Before running the project, you need:

- Python 3.9 or above
- Ollama

You also need to download the two Ollama models:

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

## Installation

Clone the repository:

```bash
git clone https://github.com/garvraj09/PDF-RAG-chatbot.git
```

Go to the project directory:

```bash
cd PDF-RAG-chatbot
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

## Run the chatbot

Run:

```bash
python rag_chat.py
```

The program will ask you to enter the path of the PDF.

For example:

```text
PDF Path: D:\Documents\machine_learning.pdf
```

After the PDF is processed, you can start asking questions about it.

```text
You: What is supervised learning?

Assistant: ...
```

Type `exit` when you want to stop the chatbot.

## Example

You can use a PDF such as a book, notes, documentation, or any other text-based PDF.

For example, if the PDF contains information about Java, you can ask:

```text
What is inheritance in Java?
What is the difference between an interface and an abstract class?
What are the advantages of inheritance?
```

The chatbot retrieves relevant information from the PDF before generating the answer.

If the information is not available in the retrieved content, it responds:

```text
I could not find that information in the document.
```

## Note

This is currently a command-line project, so the PDF path is entered through the terminal.

Scanned PDFs or PDFs that mainly contain images may not work properly because the current version extracts text directly from the PDF.

Ollama also needs to be installed and running locally for the chatbot to work.

## Future Improvements

- Add a React frontend
- Allow users to upload PDFs directly through the browser
- Build a FastAPI backend
- Support multiple PDFs
- Show the page/source where an answer was found
- Add a better chat interface
- Deploy the web version

## Author

Garv Raj

GitHub: https://github.com/garvraj09
