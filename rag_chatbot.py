from langchain_community.document_loaders import DirectoryLoader, UnstructuredFileLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import OllamaLLM
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from sentence_transformers import CrossEncoder
import os
import hashlib

load_dotenv()

loader = DirectoryLoader(
    path='./papers',
    glob='**/*.*',
    loader_cls=UnstructuredFileLoader,
    loader_kwargs={"mode": "paged"},
    show_progress=True,
    use_multithreading=True
)
docs = loader.load()

MARKDOWN_SEPARATORS = [
    "\n#{1,6} ",
    "\n```\n",
    "\n\\*\\*\\*+\n",
    "\n---+\n",
    "\n___+\n",
    "\n\n",
    "\n",
    " ",
    "",
]

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1200,
    chunk_overlap=200,
    add_start_index=True,
    strip_whitespace=True,
    separators=MARKDOWN_SEPARATORS,
)

splits = text_splitter.split_documents(docs)

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-base-en-v1.5"
)

reranker = CrossEncoder("BAAI/bge-reranker-base")

if os.path.exists("faiss_index"):
    vectorstore = FAISS.load_local("faiss_index", embeddings)
else:
    vectorstore = FAISS.from_documents(splits, embeddings)
    vectorstore.save_local("faiss_index")

def get_papers_fingerprint(path="./papers"):
    h = hashlib.md5()
    for root, _, files in os.walk(path):
        for f in sorted(files):
            fp = os.path.join(root, f)
            stat = os.stat(fp)
            h.update(f.encode())
            h.update(str(stat.st_mtime).encode())
            h.update(str(stat.st_size).encode())
    return h.hexdigest()

FAISS_DIR = "faiss_index"
FINGERPRINT_FILE = os.path.join(FAISS_DIR, "fingerprint.txt")
current_fingerprint = get_papers_fingerprint()

needs_rebuild = True
if os.path.exists(FAISS_DIR) and os.path.exists(FINGERPRINT_FILE):
    with open(FINGERPRINT_FILE) as f:
        if f.read().strip() == current_fingerprint:
            needs_rebuild = False

if needs_rebuild:
    vectorstore = FAISS.from_documents(splits, embeddings)
    vectorstore.save_local(FAISS_DIR)
    with open(FINGERPRINT_FILE, "w") as f:
        f.write(current_fingerprint)
else:
    vectorstore = FAISS.load_local(
        FAISS_DIR,
        embeddings,
        allow_dangerous_deserialization=True
    )

retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 8}
)

template = """answer ONLY using the context below.

If the answer is not in the context, say: "i don't know".

Context:
{context}

Question: {question}

Answer:"""

prompt = ChatPromptTemplate.from_template(template)

llm = OllamaLLM(
    model="mistral",
    num_ctx=8192
)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def retrieve_reranked(question, top_k=3):
    docs = retriever.invoke(question)
    pairs = [(question, doc.page_content) for doc in docs]
    scores = reranker.predict(pairs)
    reranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    top_docs = [doc for doc, _ in reranked[:top_k]]
    return top_docs

def get_context(question):
    docs = retrieve_reranked(question)
    return format_docs(docs)

rag_chain = (
    {
        "context": get_context,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)

while True:
    question = input("\nQuestion (type 'exit' to quit): ")

    if question.lower() in ["exit", "quit", "q"]:
        print("Goodbye!")
        break

    reranked_docs = retrieve_reranked(question)
    answer = rag_chain.invoke(question)

    page_sources = set()

    for doc in reranked_docs:
        filename = os.path.basename(doc.metadata.get("source", "unknown"))
        page = doc.metadata.get("page_number", "unknown")
        page_sources.add((filename, page))

    print("\n--- Answer ---")
    print(answer)

    print("\n--- Source(s) ---")
    for filename, page in page_sources:
        print(f"- {filename}, page {page}")