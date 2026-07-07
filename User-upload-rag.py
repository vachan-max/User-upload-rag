import os
import warnings

import streamlit as st
from dotenv import load_dotenv

from langchain.tools import tool
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_community.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq

warnings.filterwarnings("ignore", category=FutureWarning)

load_dotenv()
groq_key = st.secrets["GROQ_API_KEY"]
google_key = st.secrets["GEMINI_API_KEY"]

# ---------------- Session State ---------------- #

if "document_uploaded" not in st.session_state:
    st.session_state.document_uploaded = False

if "agent" not in st.session_state:
    st.session_state.agent = None

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "messages" not in st.session_state:
    st.session_state.messages = []


# ---------------- Process Documents ---------------- #

def process_document(folder_path):

    loader = PyPDFDirectoryLoader(folder_path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    docs = splitter.split_documents(documents)

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-2"
    )

    vector_store = InMemoryVectorStore.from_documents(
        documents=docs,
        embedding=embeddings
    )

    model = ChatGroq(
        model="openai/gpt-oss-120b"
    )

    @tool
    def retrieve_context(query: str):
        """Retrieve relevant context from uploaded documents."""

        docs = vector_store.similarity_search(query, k=4)

        return "\n\n".join(doc.page_content for doc in docs)

    system_prompt = """
    You are a helpful assistant.

    Answer questions ONLY using the retrieved context.

    Always use the retrieve_context tool before answering.
    """

    checkpoint = InMemorySaver()

    agent = create_agent(
        model=model,
        tools=[retrieve_context],
        system_prompt=system_prompt,
        checkpointer=checkpoint,
    )

    st.session_state.agent = agent
    st.session_state.vector_store = vector_store
    st.session_state.document_uploaded = True


# ---------------- Upload PDFs ---------------- #

if not st.session_state.document_uploaded:

    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type="pdf",
        accept_multiple_files=True,
    )

    if uploaded_files:

        os.makedirs("data", exist_ok=True)

        # Remove old PDFs
        for file in os.listdir("data"):
            if file.endswith(".pdf"):
                os.remove(os.path.join("data", file))

        with st.spinner("Processing documents..."):

            for pdf in uploaded_files:
                with open(os.path.join("data", pdf.name), "wb") as f:
                    f.write(pdf.getbuffer())

            process_document("data")

        st.success("Documents processed successfully!")

        st.rerun()


# ---------------- Chat UI ---------------- #

if st.session_state.document_uploaded:

    st.title("📄 PDF Chatbot")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    query = st.chat_input("Ask a question about your documents")

    if query:

        st.session_state.messages.append(
            {"role": "user", "content": query}
        )

        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):

            with st.spinner("Thinking..."):

                response = st.session_state.agent.invoke(
                    {
                        "messages": [
                            {
                                "role": "user",
                                "content": query,
                            }
                        ]
                    },
                    {"configurable": {"thread_id": "1"}},
                )

                answer = response["messages"][-1].content

                st.markdown(answer)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
            }
        )
