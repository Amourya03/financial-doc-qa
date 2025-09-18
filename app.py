import streamlit as st
from src.extractor import parse_files
from src.qa_engine import init_qa, ask_question, is_engine_ready
from src.utils import format_response

st.set_page_config(page_title="Financial Document Q&A", layout="wide")
st.title("Financial Document Q&A")

with st.sidebar:
    st.header("Upload financial PDF / Excel")
    uploaded_files = st.file_uploader(
        "Choose PDF or Excel files",
        type=["pdf", "xls", "xlsx"],
        accept_multiple_files=True,
    )
    st.markdown("---")
    st.write("Indexing options")
    chunk_size = st.number_input("Chunk size", min_value=256,
                                 max_value=5000, value=1000, step=128)
    chunk_overlap = st.number_input("Chunk overlap", min_value=0,
                                    max_value=500, value=100, step=10)
    st.markdown("---")
    st.write("Ollama status:")
    if is_engine_ready():
        st.success("Ollama reachable")
    else:
        st.warning(
            "Ollama not reachable. Start Ollama and pull a model "
            "(e.g., `ollama pull mistral`)."
        )

# Keep QA engine and conversation across reruns
if "qa" not in st.session_state:
    st.session_state.qa = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "conversation" not in st.session_state:
    st.session_state.conversation = []

# Build the vector index once files are uploaded
if uploaded_files:
    with st.spinner("Extracting text and building index..."):
        combined_text, tables = parse_files(uploaded_files)
        if not combined_text.strip():
            st.error("No extractable text found in uploads.")
        else:
            st.session_state.qa = init_qa(
                combined_text,
                chunk_size=int(chunk_size),
                chunk_overlap=int(chunk_overlap),
            )
            st.success("Documents indexed. You can ask questions now.")

    # preview first few tables if any
    if tables:
        st.subheader("Extracted table previews")
        for i, df in enumerate(tables[:4]):
            st.write(f"Table #{i + 1}")
            st.dataframe(df)

st.subheader("Ask a question about the uploaded documents")
query = st.text_input("Enter question here", key="user_query")

if st.button("Ask") and query:
    if st.session_state.qa is None:
        st.error("Upload files first to build the knowledge base.")
    else:
        st.session_state.conversation.append(("user", query))
        with st.spinner("Searching documents and composing answer..."):
            raw_answer = ask_question(
                query,
                st.session_state.qa,
                st.session_state.chat_history,
            )
        answer = format_response(raw_answer)
        st.session_state.conversation.append(("assistant", answer))
        st.session_state.chat_history.append((query, answer))

# Show the full conversation
if st.session_state.conversation:
    st.markdown("---")
    for role, text in st.session_state.conversation:
        if role == "user":
            st.markdown(f"**You:** {text}")
        else:
            st.markdown(f"**Assistant:** {text}")
