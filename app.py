"""College Document Q&A chatbot website.
Run: streamlit run app.py
"""

import os
import tempfile
import streamlit as st

# Configure Gemini API key
try:
    os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]
except Exception:
    pass

import rag

# ======================= CONFIGURATION =======================

APP_TITLE = "AskIt"

APP_DESCRIPTION = (
    "Curious about Symbiosis Institute of Technology? "
    "Well, you've come to the right place. Ask our chatbot "
    "any questions about admissions, placements, programmes "
    "offered, etc. here."
)

DISCLAIMER = (
    "This chatbot is developed for educational purposes "
    "and is not an official SIT enquiry platform."
)

EXAMPLE_QUESTIONS = [
    "What is the minimum attendance required?",
    "Is there any extra fee for a Minor or Honours specialisation?",
    "What happens if I enter the classroom late?",
    "What internship options are part of the placement process?",
]

SHOW_PASSAGE_TEXT = True
ALLOW_UPLOADS = False
DEBUG_MODE = True

# =============================================================

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🎓"
)

# ----------------------- Temporary Debugging -----------------------

if DEBUG_MODE:
    with st.sidebar.expander("Database Debug Information", expanded=True):
        st.write("Working directory:", os.getcwd())
        st.write("Database exists:", os.path.exists("chroma_db"))
        st.write("Database path:", os.path.abspath("chroma_db"))

        try:
            collection = rag.get_collection()
            st.write("Collection name:", collection.name)
            st.write("Total indexed chunks:", collection.count())
        except Exception as e:
            st.error(f"Database error: {e}")

# ----------------------- Session State -----------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


def loaded_documents():
    """Names of the PDFs currently stored in the database."""
    metadatas = rag.get_collection().get(
        include=["metadatas"]
    )["metadatas"]

    return sorted({
        m["source"]
        for m in metadatas
        if m and "source" in m
    })


# ----------------------- Sidebar -----------------------

with st.sidebar:

    st.header("About")
    st.write(APP_DESCRIPTION)
    st.info(DISCLAIMER)

    st.subheader("Documents loaded")

    docs = loaded_documents()

    if docs:
        for name in docs:
            st.caption(f"📄 {name}")
    else:
        st.warning("No documents found in the knowledge base.")

    st.subheader("Try asking")

    for i, example in enumerate(EXAMPLE_QUESTIONS):
        if st.button(example, key=f"example_{i}"):
            st.session_state.pending_question = example

    if st.button("🗑️ Clear chat"):
        st.session_state.messages = []
        st.session_state.pop("pending_question", None)
        st.rerun()

    # Document uploads disabled for public deployment
    if ALLOW_UPLOADS:
        with st.expander("Add documents"):

            files = st.file_uploader(
                "Upload PDFs",
                type="pdf",
                accept_multiple_files=True
            )

            if files and st.button("Index documents"):
                for f in files:

                    with tempfile.NamedTemporaryFile(
                        suffix=".pdf",
                        delete=False
                    ) as tmp:
                        tmp.write(f.getvalue())
                        tmp_path = tmp.name

                    try:
                        with st.spinner(f"Indexing {f.name}..."):
                            n = rag.index_pdf(
                                tmp_path,
                                source=f.name
                            )

                        st.success(f"{f.name}: {n} chunks")

                    finally:
                        if os.path.exists(tmp_path):
                            os.remove(tmp_path)

                st.rerun()


# ----------------------- Main Area -----------------------

st.title(APP_TITLE)


def show_sources(sources):
    """Show which file and page each answer came from."""

    if not sources:
        return

    with st.expander(f"Sources used ({len(sources)})"):

        for s in sources:

            st.markdown(
                f"**{s['source']}**, "
                f"page {s['page']} · "
                f"distance {s['distance']}"
            )

            if SHOW_PASSAGE_TEXT:
                st.caption(s["text"][:300] + "...")


# Display previous conversation

for m in st.session_state.messages:

    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        show_sources(m.get("sources"))


# Accept a new question

question = st.chat_input(
    "Ask about attendance, courses, fees, placements..."
)

if not question and "pending_question" in st.session_state:
    question = st.session_state.pop("pending_question")


# Process the question

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        try:
            with st.spinner("Searching the documents..."):
                reply, sources = rag.answer(question)

            st.markdown(reply)
            show_sources(sources)

        except Exception:
            reply = (
                "Unable to process your question at the moment. "
                "Please try again later."
            )
            sources = []
            st.error(reply)

    st.session_state.messages.append({
        "role": "assistant",
        "content": reply,
        "sources": sources
    })
