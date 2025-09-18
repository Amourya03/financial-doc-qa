from typing import Any, List, Tuple
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import ConversationalRetrievalChain
from langchain_ollama import ChatOllama


def is_engine_ready() -> bool:
    """Quick check to see if the Ollama server is reachable."""
    try:
        _ = ChatOllama(model="deepseek-r1:1.5b")   
        return True
    except Exception:
        return False


def init_qa(text: str, chunk_size: int = 1000, chunk_overlap: int = 100):
    """
    Build a FAISS vector index from the extracted text
    and return a conversational retrieval chain.
    """
    if not text or not text.strip():
        raise ValueError("Empty text provided to init_qa")

    splitter = CharacterTextSplitter(chunk_size=chunk_size,
                                     chunk_overlap=chunk_overlap)
    chunks = splitter.split_text(text)

    embeddings = OllamaEmbeddings(model="deepseek-r1:1.5b")   
    vectordb = FAISS.from_texts(chunks, embeddings)

    llm = ChatOllama(model="deepseek-r1:1.5b")
    qa_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectordb.as_retriever(),
        return_source_documents=False
    )
    return qa_chain


def ask_question(query: str,
                 qa_chain: Any,
                 chat_history: List[Tuple[str, str]] | None = None) -> str:
    """
    Ask a question with conversational context; returns an answer
    grounded in the uploaded document content.
    """
    if qa_chain is None:
        raise ValueError("QA engine is not initialized.")

    if chat_history is None:
        chat_history = []

    try:
        result = qa_chain.invoke({
            "question": query,
            "chat_history": chat_history
        })
        return result["answer"]
    except Exception as e:
        return f"Error answering the query: {e}"
