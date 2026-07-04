import shutil, os
from langchain_community.document_loaders import DirectoryLoader, UnstructuredFileLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# force a clean slate
if os.path.exists("faiss_index"):
    shutil.rmtree("faiss_index")
    print("Deleted old faiss_index")

loader = DirectoryLoader(
    path='./papers',
    glob='**/*.*',
    loader_cls=UnstructuredFileLoader,
)
docs = loader.load()

for i, d in enumerate(docs):
    if "acronym" in d.page_content.lower():
        idx = d.page_content.lower().find("acronym")
        print(f"Doc {i}: ...{d.page_content[idx-200:idx+200]}...")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1300,
    chunk_overlap=250,
    add_start_index=True,
)
splits = text_splitter.split_documents(docs)
print(f"Total splits: {len(splits)}")

for i, s in enumerate(splits):
    if "acronym" in s.page_content.lower():
        print(f"Split {i}: {s.page_content[:400]}")