import streamlit as st
import os
from dotenv import load_dotenv

# Load environment variables FIRST before any other imports
load_dotenv()

# Load environment variables FIRST before any other imports
load_dotenv()

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
import tempfile

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="RAG Document Q&A System",
    page_icon="📚",
    layout="wide"
)

# Initialize session state
if 'vector_store' not in st.session_state:
    st.session_state.vector_store = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

def load_documents(uploaded_files):
    """Load and process uploaded PDF documents"""
    documents = []
    
    for uploaded_file in uploaded_files:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name
        
        # Load PDF
        loader = PyPDFLoader(tmp_path)
        docs = loader.load()
        documents.extend(docs)
        
        # Clean up temp file
        os.unlink(tmp_path)
    
    return documents

def create_vector_store(documents):
    """Create FAISS vector store from documents"""
    # Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    chunks = text_splitter.split_documents(documents)
    
    # Create embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    
    # Create vector store
    vector_store = FAISS.from_documents(chunks, embeddings)
    
    return vector_store, len(chunks)

def get_qa_chain(vector_store):
    """Create QA chain with Groq LLM"""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        st.error("⚠️ GROQ_API_KEY not found! Please check your .env file.")
        st.stop()
    
    llm = ChatGroq(
        temperature=0,
        model_name="llama-3.3-70b-versatile",
        groq_api_key=api_key
    )
    
    # Create retriever
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    
    return llm, retriever

# App UI
st.title("📚 RAG-Powered Document Q&A System")
st.markdown("Upload your documents and ask questions - powered by LLM and vector search!")

# Sidebar for document upload
with st.sidebar:
    st.header("📄 Upload Documents")
    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=['pdf'],
        accept_multiple_files=True
    )
    
    if uploaded_files:
        if st.button("Process Documents", type="primary"):
            with st.spinner("Processing documents..."):
                try:
                    # Load documents
                    documents = load_documents(uploaded_files)
                    st.success(f"Loaded {len(documents)} pages")
                    
                    # Create vector store
                    vector_store, num_chunks = create_vector_store(documents)
                    st.session_state.vector_store = vector_store
                    st.success(f"Created {num_chunks} text chunks")
                    st.success("✅ Ready to answer questions!")
                    
                except Exception as e:
                    st.error(f"Error processing documents: {str(e)}")
    
    st.divider()
    st.markdown("### About")
    st.markdown("""
    This system uses:
    - **LangChain** for orchestration
    - **FAISS** for vector storage
    - **Groq LLM** for answers
    - **RAG** architecture
    """)

# Main chat interface
if st.session_state.vector_store is None:
    st.info("👈 Please upload and process documents to start asking questions")
else:
    st.markdown("### 💬 Ask Questions")
    
    # Display chat history
    for qa in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(qa['question'])
        with st.chat_message("assistant"):
            st.write(qa['answer'])
            if qa.get('sources'):
                with st.expander("📎 View Sources"):
                    for i, source in enumerate(qa['sources'], 1):
                        st.markdown(f"**Source {i}:**")
                        st.text(source[:300] + "...")
                        st.divider()
    
    # Question input
    question = st.chat_input("Ask a question about your documents...")
    
    if question:
        # Display user question
        with st.chat_message("user"):
            st.write(question)
        
        # Get answer
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    llm, retriever = get_qa_chain(st.session_state.vector_store)
                    
                    # Get relevant documents using invoke
                    source_docs = retriever.invoke(question)
                    
                    # Create context from documents
                    context = "\n\n".join([doc.page_content for doc in source_docs])
                    
                    # Create prompt
                    prompt = f"""Based on the following context, answer the question. If you cannot answer based on the context, say so.

Context:
{context}

Question: {question}

Answer:"""
                    
                    # Get answer from LLM
                    answer = llm.invoke(prompt).content
                    
                    st.write(answer)
                    
                    # Show sources
                    if source_docs:
                        with st.expander("📎 View Sources"):
                            for i, doc in enumerate(source_docs, 1):
                                st.markdown(f"**Source {i}:**")
                                st.text(doc.page_content[:300] + "...")
                                st.divider()
                    
                    # Save to chat history
                    st.session_state.chat_history.append({
                        'question': question,
                        'answer': answer,
                        'sources': [doc.page_content for doc in source_docs]
                    })
                    
                except Exception as e:
                    st.error(f"Error generating answer: {str(e)}")

# Footer
st.divider()
st.markdown("""
<div style='text-align: center'>
    <p>Built with LangChain 🦜 | FAISS 🔍 | Groq ⚡ | Streamlit 🎈</p>
</div>
""", unsafe_allow_html=True)