import os
from crewai.tools import tool
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")


def _build_vector_store():
    """Loads support documents from data/ and builds an in-memory FAISS index."""
    if not os.path.exists(DATA_DIR):
        return None

    documents = []
    for filename in os.listdir(DATA_DIR):
        file_path = os.path.join(DATA_DIR, filename)
        if not os.path.isfile(file_path):
            continue

        if filename.lower().endswith(".pdf"):
            loader = PyPDFLoader(file_path)
            documents.extend(loader.load())
        elif filename.lower().endswith((".txt", ".md")):
            loader = TextLoader(file_path, encoding="utf-8")
            documents.extend(loader.load())

    if not documents:
        return None

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    chunks = splitter.split_documents(documents)

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    return FAISS.from_documents(chunks, embeddings)


_VECTOR_STORE = _build_vector_store()


@tool("Knowledge Base RAG Tool")
def rag_search_tool(query: str) -> str:
    """Searches internal customer support documents in the data/ folder to answer customer queries."""
    if _VECTOR_STORE is None:
        return (
            "No support documents were found in the data/ folder. "
            "Please add a .pdf, .txt, or .md support file to data/ and restart."
        )

    docs = _VECTOR_STORE.similarity_search(query, k=4)
    if not docs:
        return "No relevant information was found in the internal knowledge base."

    context = "\n\n---\n\n".join(doc.page_content for doc in docs)
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)

    prompt = (
        "Answer the customer's query using ONLY the context below from internal support documents. "
        "If the context does not contain the answer, clearly state that it is not in the knowledge base.\n\n"
        f"Context:\n{context}\n\n"
        f"Customer Query: {query}"
    )
    return llm.invoke(prompt).content