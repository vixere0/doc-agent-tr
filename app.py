import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import streamlit as st
import tempfile

from core.loader import load_document, split_into_chunks
from core.vectorstore import build_vectorstore
from core.agent import build_agent


st.set_page_config(page_title="DocAgent TR", page_icon="📄", layout="wide")
st.title("📄 Document Analysis Agent")
st.caption("Upload a PDF or Word file — ask questions, summarize, extract key points.")

with st.sidebar:
    st.header("Settings")
    api_key = st.text_input("Groq API Key", type="password", placeholder="gsk_...")
    st.markdown("---")
    st.markdown("""
**How to use:**
1. Enter your Groq API key
2. Upload a PDF or DOCX file
3. Choose a mode
4. Ask questions or run analysis
    """)
    st.markdown("---")
    st.markdown("**GitHub:** [vixere0](https://github.com/vixere0)")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Upload Document")
    uploaded_file = st.file_uploader("Choose PDF or DOCX", type=["pdf", "docx"])

    if uploaded_file and not api_key:
        st.warning("Please enter your Groq API key first.")

    if uploaded_file and api_key:
        file_key = f"loaded_{uploaded_file.name}"
        if file_key not in st.session_state:
            with st.spinner("Processing document..."):
                suffix = ".pdf" if uploaded_file.type == "application/pdf" else ".docx"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uploaded_file.read())
                    tmp_path = tmp.name

                try:
                    text = load_document(tmp_path)
                    chunks = split_into_chunks(text)
                    persist_dir = os.path.join(ROOT, f"faiss_{uploaded_file.name.replace('.', '_')}")
                    vectorstore = build_vectorstore(chunks, persist_dir=persist_dir)

                    st.session_state[file_key] = True
                    st.session_state.vectorstore = vectorstore
                    st.session_state.file_name = uploaded_file.name
                    st.session_state.agent = build_agent(vectorstore, api_key)
                    st.session_state.chat_history = []
                except Exception as e:
                    st.error(f"Error: {e}")
                finally:
                    os.unlink(tmp_path)

        if file_key in st.session_state:
            st.success(f"Loaded: **{uploaded_file.name}**")

with col2:
    st.subheader("Analysis")

    if "agent" not in st.session_state:
        st.info("Upload a document on the left to get started.")
    else:
        mode = st.radio(
            "Select mode:",
            ["Q&A", "Summarize", "Key Points"],
            horizontal=True,
        )

        mode_map = {"Q&A": "qa", "Summarize": "summarize", "Key Points": "keypoints"}

        if mode in ["Summarize", "Key Points"]:
            btn_label = "Generate Summary" if mode == "Summarize" else "Extract Key Points"
            if st.button(btn_label, type="primary"):
                with st.spinner("Analyzing..."):
                    result = st.session_state.agent.invoke({
                        "query": "analyze the full document",
                        "context": "",
                        "response": "",
                        "mode": mode_map[mode],
                    })
                st.markdown("### Result")
                st.markdown(result["response"])
        else:
            chat_box = st.container(height=350)
            with chat_box:
                for msg in st.session_state.get("chat_history", []):
                    with st.chat_message(msg["role"]):
                        st.markdown(msg["content"])

            query = st.chat_input("Ask a question about the document...")
            if query:
                st.session_state.chat_history.append({"role": "user", "content": query})
                with st.spinner("Searching..."):
                    result = st.session_state.agent.invoke({
                        "query": query,
                        "context": "",
                        "response": "",
                        "mode": "qa",
                    })
                st.session_state.chat_history.append({"role": "assistant", "content": result["response"]})
                st.rerun()
