from langchain.text_splitter import CharacterTextSplitter
from langchain.embeddings import OllamaEmbeddings
from langchain.vectorstores import FAISS
from langchain.chains import ConversationalRetrievalChain
from langchain.chat_models import ChatOllama
from typing import Any

def is_engine_ready() -> bool:
    """
    Quick check to see if Ollama client can be instantiated.
    """
    try:
        _ = ChatOllama()
        return True
    except Exception:
        return False

def init_qa(text: str, chunk_size: int = 1000, chunk_overlap: int = 100):
    """
    Build a vector index from text and return a conversational retrieval chain.
    """
    if not text or not text.strip():
        raise ValueError("Empty text provided to init_qa")

    splitter = CharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_text(text)

    # Embeddings via Ollama (requires Ollama server and a compatible model)
    embeddings = OllamaEmbeddings(model="tinyllama")

    # Build FAISS vectorstore from chunks
    vectordb = FAISS.from_texts(chunks, embeddings)

    # Local LLM via Ollama
    llm = ChatOllama(model="tinyllama")

    # Conversational retrieval chain: LLM + retriever
    qa_chain = ConversationalRetrievalChain.from_llm(llm=llm, retriever=vectordb.as_retriever())
    # attach vector DB for debugging if needed

    # qa_chain.vectordb = vectordb
    return qa_chain

# def ask_question(query: str, qa_chain: Any) -> str:
#     """
#     Ask the retrieval chain a question; returns the assistant text.
#     """
#     if qa_chain is None:
#         raise ValueError("QA engine is not initialized.")
#     try:
#         return qa_chain.run(query)
#     except Exception as e:
#         # Best-effort fallback: try direct LLM call
#         try:
#             llm = ChatOllama(model="tinyllama")
#             out = llm.generate([{"role": "user", "content": query}])
#             return out.generations[0][0].text
#         except Exception:
#             return f"Error answering the query: {e}"


def ask_question(query: str, qa_chain: Any, chat_history=None) -> str:
    """
    Ask the retrieval chain a question; returns the assistant text.
    """
    if qa_chain is None:
        raise ValueError("QA engine is not initialized.")

    if chat_history is None:
        chat_history = []

    try:
        result = qa_chain({
            "question": query,
            "chat_history": chat_history
        })
        return result["answer"]
    except Exception as e:
        # Fallback direct LLM call if retrieval fails
        try:
            llm = ChatOllama(model="tinyllama")
            out = llm.generate([{"role": "user", "content": query}])
            return out.generations[0][0].text
        except Exception:
            return f"Error answering the query: {e}"

