from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document

EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
    )


def build_vectorstore(chunks, persist_dir="./faiss_db"):
    embeddings = get_embeddings()
    vs = FAISS.from_documents(documents=chunks, embedding=embeddings)
    vs.save_local(persist_dir)
    return vs


def load_vectorstore(persist_dir="./faiss_db"):
    embeddings = get_embeddings()
    return FAISS.load_local(persist_dir, embeddings, allow_dangerous_deserialization=True)


def retrieve_context(vectorstore, query, k=4):
    docs = vectorstore.similarity_search(query, k=k)
    return "\n\n".join([d.page_content for d in docs])
