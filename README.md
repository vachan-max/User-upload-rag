# PDF RAG Chatbot

A Streamlit application that lets users upload PDF documents and ask questions about their contents. The app processes PDFs into text chunks, stores embeddings in an in-memory vector database, and uses a LangGraph agent with Groq and Google embeddings to retrieve relevant context before answering.

## Features

- Upload one or more PDF files
- Split PDF text into overlapping chunks
- Generate document embeddings with Google Generative AI
- Retrieve relevant context with an in-memory vector store
- Chat with an agent powered by Groq
- Keep chat history and the agent checkpoint during the Streamlit session

## How It Works

1. Uploaded PDFs are stored in the `data/` directory.
2. `PyPDFDirectoryLoader` extracts text from the PDF files.
3. `RecursiveCharacterTextSplitter` splits the text into chunks of 1,000 characters with 200-character overlap.
4. Google Generative AI embeddings are created for the chunks.
5. `InMemoryVectorStore` indexes the chunks for similarity search.
6. The LangGraph agent uses a `retrieve_context` tool to fetch the four most relevant chunks before answering.

The vector store and session state are stored in memory. Rebuilding or restarting the app requires the PDFs to be uploaded again.

## Requirements

- Python 3.10 or later
- A Groq API key
- A Google API key with access to the configured embedding model

The project dependencies are listed in `requirements.txt`.

## Installation

Clone the repository and move into the project directory:

```bash
git clone https://github.com/vachan-max/User-upload-ragn.git
cd User-upload-ragn
```

Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install the dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Environment Configuration

Create `.streamlit/secrets.toml` in the project directory and add:

```toml
GROQ_API_KEY = "your-groq-api-key"
GOOGLE_API_KEY = "your-google-api-key"
```

The application also loads a local `.env` file through `python-dotenv`, but its Google and Groq API credentials must be available through environment variables or Streamlit secrets. The following `.env` format is suitable for most local setups:

```dotenv
GROQ_API_KEY=your-groq-api-key
GOOGLE_API_KEY=your-google-api-key
```

Do not commit API keys or the `.streamlit/secrets.toml` file to source control.

## Run the App

```bash
streamlit run User-upload-rag.py
```

Open the local URL printed by Streamlit, upload one or more PDF files, wait for processing to finish, and then enter questions in the chat box.

## Project Structure

```text
.
├── .env                     # Optional local environment variables
├── .streamlit/
│   └── secrets.toml         # Local Streamlit secrets
├── data/                    # Uploaded PDFs
├── requirements.txt         # Python dependencies
├── User-upload-rag.py       # Streamlit application
└── Readme.md                # Project documentation
```

## Main Technologies

- Streamlit
- LangChain
- LangGraph
- Google Generative AI Embeddings
- Groq
- PyPDF
- Python dotenv

## Notes

- Questions are answered only from context retrieved from the uploaded PDFs.
- Existing PDF files in `data/` are removed before newly uploaded files are processed.
- Streamlit's session state keeps the uploaded-document state and chat history in memory.
- The configured chat model is `openai/gpt-oss-120b`, and the embedding model is `models/gemini-embedding-2`.
