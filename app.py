import streamlit as st
import os
import tempfile
from dotenv import load_dotenv

# LangChain Imports
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.tools import create_retriever_tool
from langgraph.prebuilt import create_react_agent

# Load environment variables
load_dotenv()

# --- UI Setup ---
st.set_page_config(page_title="PDF & Web Agent", layout="wide")
st.title("🔍 Agentic RAG: PDF + Web Search")
st.markdown("Upload a document to chat with it, or ask me to search the web for real-time info.")

# --- Tool Initialization ---
@st.cache_resource(show_spinner="Processing PDF and initializing agent...")
def setup_agent_tools(file_bytes):
    # 1. PDF RAG Tool setup
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    
    loader = PyPDFLoader(tmp_path)
    docs = loader.load()
    splits = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(docs)
    
    # Vector Store (using OpenAI Embeddings)
    vectorstore = FAISS.from_documents(splits, OpenAIEmbeddings())
    
    pdf_tool = create_retriever_tool(
        vectorstore.as_retriever(),
        "pdf_search",
        "Use this tool to find specific information within the uploaded PDF document."
    )

    # 2. Web Search Tool (Tavily)
    search_tool = TavilySearchResults(max_results=3)

    return [pdf_tool, search_tool]

# --- Sidebar ---
with st.sidebar:
    st.header("Upload Center")
    uploaded_file = st.file_uploader("Upload your PDF", type="pdf")

# --- Main App Logic ---
if uploaded_file:
    # Initialize Tools and Agent
    tools = setup_agent_tools(uploaded_file.read())
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    
    # Create the Agent using langgraph
    agent_executor = create_react_agent(llm, tools)

    # Chat History State
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display History
    for msg in st.session_state.messages:
        st.chat_message(msg["role"]).write(msg["content"])

    # User Input
    if user_input := st.chat_input("Ask about the PDF or recent news..."):
        st.session_state.messages.append({"role": "user", "content": user_input})
        st.chat_message("user").write(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Agent is reasoning..."):
                try:
                    # Agent decides: PDF search, Web search, or both
                    response = agent_executor.invoke({"messages": [{"role": "user", "content": user_input}]})
                    ans = response["messages"][-1].content
                    st.write(ans)
                    st.session_state.messages.append({"role": "assistant", "content": ans})
                except Exception as e:
                    st.error(f"An error occurred: {str(e)}")
else:
    st.info("👋 Please upload a PDF in the sidebar to get started.")