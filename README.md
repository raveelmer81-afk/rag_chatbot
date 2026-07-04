Local Retrieval-Augmented Generation (RAG) chatbot that answers questions in your own PDF documents

### How it works : 

User Question
│
▼
FAISS similarity search (top-k candidate chunks)
│
▼
Cross-encoder reranking (re-scores candidates against the question, keeps top-3)
│
▼
Context assembly (chunks + source metadata)
│
▼
Local LLM (Ollama / Mistral 7B) generates a grounded answer
│
▼
Answer + source citations (filename, page number)


### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com) installed and running locally
- (Optional) NVIDIA GPU + CUDA for faster embeddings and reranking

### Installation
```bash
git clone https://github.com/raveelmer81-afk/rag_chatbot.git
cd rag_chatbot
python -m venv .venv
.venv\Scripts\activate      # Windows
source .venv/bin/activate   # macOS/Linux
pip install -r requirements.txt
ollama pull mistral
```



## Known Limitations
- Reranker source attribution is approximate : Source citations reflect every chunk 
  retrieved and passed to the LLM as context, not strictly the chunk the model actually 
  used in its final answer.
- CPU-only performance is slow : Running embeddings, reranking, and LLM inference all on 
  CPU is workable but noticeably slower per query; a GPU is recommended for a smoother 
  experience, especially as the document collection grows.
