# 📚 RAG-Powered Document Q&A System

An intelligent document question-answering system powered by **Retrieval Augmented Generation (RAG)**, built with LangChain, FAISS vector database, and Groq's Llama 3.3 70B LLM.


## 🎯 Overview

This project demonstrates a modern approach to document understanding using Large Language Models (LLMs) and vector databases. Users can upload PDF documents and ask natural language questions, receiving accurate answers with source citations.

### Key Features

✅ **Multi-Document Support** - Upload and analyze multiple PDFs simultaneously  
✅ **Semantic Search** - Uses FAISS for fast vector similarity search  
✅ **Source Attribution** - See exactly which parts of documents answers come from  
✅ **Conversation History** - Maintains chat context within session  
✅ **Free to Run** - Uses Groq's free API tier for LLM inference  
✅ **Modern Tech Stack** - Built with latest LangChain and Streamlit

## 📸 Demo

### Features Showcase

**Upload & Process**: Upload multiple PDF documents through an intuitive sidebar interface

**Smart Q&A**: Ask natural language questions like:
- "Who is the author of this document?"
- "What are the main topics discussed?"
- "Summarize the key findings"

**Source Citations**: Every answer includes references to the exact document sections used

**Conversation History**: Maintains context throughout your session

> 💡 **Live Demo**: [(https://srag-document.streamlit.app/) 🚀]

### Screenshots

![Upload Interface](screenshots/screenshot1-upload-interface.png)
*Upload interface with document processing*

![Q&A Example](screenshots/screenshot2-conversation.png)
*Example: Asking "Who is the author?" and getting an answer with sources*

## 🏗️ Architecture

```
┌─────────────┐
│  User Uploads │
│     PDFs      │
└───────┬───────┘
        │
        ▼
┌───────────────────┐
│  Document Loader  │
│   (PyPDFLoader)   │
└─────────┬─────────┘
          │
          ▼
┌──────────────────────┐
│   Text Splitter      │
│  (Chunk into 1000    │
│   char segments)     │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────────┐
│  Generate Embeddings     │
│  (HuggingFace MiniLM)    │
└──────────┬───────────────┘
           │
           ▼
┌──────────────────────────┐
│   FAISS Vector Store     │
│   (Semantic Search DB)   │
└──────────┬───────────────┘
           │
    ┌──────┴──────┐
    │             │
    ▼             ▼
┌────────┐   ┌────────────┐
│  User  │   │  Retriever │
│Question│──▶│  (Top 3    │
└────────┘   │  Chunks)   │
             └─────┬──────┘
                   │
                   ▼
            ┌──────────────┐
            │   LLM (Groq  │
            │   Llama 3.3) │
            └──────┬───────┘
                   │
                   ▼
            ┌──────────────┐
            │ Answer with  │
            │   Sources    │
            └──────────────┘
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- Groq API Key (free at [console.groq.com](https://console.groq.com/))
- pip package manager

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/rag-document-qa.git
   cd rag-document-qa
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   
   # On Windows:
   venv\Scripts\activate
   
   # On Mac/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   
   Create a `.env` file in the project root:
   ```
   GROQ_API_KEY=your_groq_api_key_here
   ```
   
   Get your free API key from [Groq Console](https://console.groq.com/)

5. **Run the application**
   ```bash
   streamlit run app.py
   ```

6. **Open in browser**
   
   The app will automatically open at `http://localhost:8501`

## 💡 Usage

1. **Upload Documents**: Click "Browse files" in the sidebar and select one or more PDF files
2. **Process**: Click "Process Documents" and wait for indexing to complete
3. **Ask Questions**: Type natural language questions in the chat input
4. **View Sources**: Expand the sources section to see which document chunks were used

### Example Questions

- "What is this document about?"
- "Summarize the main points"
- "What are the key findings?"
- "Extract all contact information"
- "What skills are mentioned?"

## 🛠️ Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **LLM Framework** | LangChain | Orchestration of LLM workflows |
| **Vector Database** | FAISS | Fast similarity search |
| **LLM Provider** | Groq (Llama 3.3 70B) | Natural language understanding |
| **Embeddings** | HuggingFace MiniLM | Text vectorization |
| **Web Framework** | Streamlit | Interactive UI |
| **PDF Parser** | PyPDF | Document loading |
| **Environment** | python-dotenv | API key management |

## 📊 How RAG Works

**Retrieval Augmented Generation (RAG)** combines the power of semantic search with LLM generation:

1. **Indexing Phase**:
   - Documents are split into chunks
   - Each chunk is converted to a vector embedding
   - Embeddings are stored in FAISS vector database

2. **Query Phase**:
   - User question is converted to vector
   - Similar document chunks are retrieved
   - Retrieved context + question sent to LLM
   - LLM generates answer based on context

This approach prevents hallucination and grounds answers in your documents.

## 🎓 Key Concepts Demonstrated

- **Vector Embeddings**: Converting text to numerical representations
- **Semantic Search**: Finding relevant information by meaning, not keywords
- **Prompt Engineering**: Structuring LLM inputs for optimal responses
- **Document Chunking**: Splitting large documents while preserving context
- **RAG Architecture**: Combining retrieval with generation

## 📈 Future Enhancements

- [ ] Support for more file types (Word, Excel, CSV, TXT)
- [ ] Multi-language document support
- [ ] Persistent conversation memory across sessions
- [ ] Export chat history to PDF/CSV
- [ ] Fine-tuned embeddings for domain-specific documents
- [ ] OCR support for scanned documents
- [ ] Batch processing for large document sets
- [ ] User authentication and document privacy

## 🚀 Deployment

### Streamlit Cloud (Free)

1. Push your code to GitHub (make sure `.env` is in `.gitignore`!)
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repository
4. Add `GROQ_API_KEY` in Secrets settings
5. Deploy!

### Other Options

- **Render**: Free tier available with easy deployment
- **Hugging Face Spaces**: Free GPU-powered hosting
- **Railway**: Simple deployment with free tier

## 📝 Project Structure

```
rag-document-qa/
├── app.py                 # Main Streamlit application
├── requirements.txt       # Python dependencies
├── .env                   # Environment variables (not committed)
├── .gitignore            # Git ignore rules
├── README.md             # Project documentation
├── screenshots/          # Demo images
├── documents/            # Sample documents (optional)
└── venv/                 # Virtual environment (not committed)
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [LangChain](https://www.langchain.com/) for the amazing LLM framework
- [Groq](https://groq.com/) for fast, free LLM inference
- [Streamlit](https://streamlit.io/) for the beautiful UI framework
- [FAISS](https://github.com/facebookresearch/faiss) for efficient vector search

## 👤 Author

**Sumit Mishra**

- GitHub: [@sumittt2004](https://github.com/sumittt2004)
- LinkedIn: [Sumit Mishra](https://www.linkedin.com/in/mishra-sumit-/)

---

⭐ **Star this repository if you found it helpful!**

## 📧 Contact

Have questions or suggestions? Feel free to reach out or open an issue!

---

*Built with ❤️ using LangChain, FAISS, and Groq*
