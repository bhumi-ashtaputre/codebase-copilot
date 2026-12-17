import os
import sys
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Codebase Copilot", page_icon="🧭", layout="wide")

sys.path.insert(0, str(Path(__file__).parent / "src"))

try:
    for key in ("GEMINI_API_KEY", "GEMINI_MODEL", "PUBLIC_DEMO"):
        if key in st.secrets:
            os.environ[key] = str(st.secrets[key])
except Exception:
    pass

from copilot import config  # noqa: E402

PUBLIC = os.getenv("PUBLIC_DEMO") == "1"
MAX_QUESTIONS = 10
DEMO_DIR = Path(__file__).parent / "demo_data"


def index_exists():
    return config.CHROMA_DIR.exists() and (config.DATA_DIR / "chunks.json").exists()


@st.cache_resource(show_spinner="Preparing the demo index (first start only)...")
def prepare_demo_index():
    if index_exists() or not DEMO_DIR.is_dir():
        return
    import shutil

    from copilot.indexer import build_chroma, load_chunks

    for name in ("chunks.json", "graph.json"):
        shutil.copy(DEMO_DIR / name, config.DATA_DIR / name)
    build_chroma(load_chunks())


@st.cache_resource(show_spinner="Loading search index...")
def get_retriever():
    from copilot.retriever import Retriever

    return Retriever()


def source_from_chunk(chunk, reason):
    return {
        "label": f"{chunk.file}:{chunk.start_line}-{chunk.end_line}  {chunk.name}",
        "reason": reason,
        "code": chunk.code,
    }


def show_sources(sources):
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for source in sources:
            st.markdown(f"**{source['label']}**  \n_{source['reason']}_")
            st.code(source["code"], language="python")


prepare_demo_index()

with st.sidebar:
    st.header("Codebase")
    if PUBLIC:
        st.write("Demo index: the source code of the Flask web framework.")
    else:
        repo_path = st.text_input(
            "Path to a Python project", value="eval_repos/flask/src/flask"
        )
        if st.button("Index this project"):
            if not Path(repo_path).is_dir():
                st.error("That folder does not exist.")
            else:
                from copilot.indexer import build_index

                with st.spinner("Indexing... this can take a couple of minutes"):
                    chunks = build_index(repo_path)
                get_retriever.clear()
                st.success(f"Indexed {len(chunks)} chunks")

    mode = st.radio(
        "Mode",
        ["Standard", "Agent"],
        help="Standard searches once. Agent explores step by step and uses more model calls.",
    )
    top_k = st.slider("Direct matches", 1, 8, 3)

st.title("Codebase Copilot")
st.caption("Ask questions about an indexed Python codebase.")

if "history" not in st.session_state:
    st.session_state.history = []
if "asked" not in st.session_state:
    st.session_state.asked = 0

for turn in st.session_state.history:
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        st.write(turn["answer"])
        show_sources(turn["sources"])

question = st.chat_input("Ask about the code...")

if question:
    if PUBLIC and st.session_state.asked >= MAX_QUESTIONS:
        st.warning(
            "Demo limit reached for this session. Clone the repo to run it without limits."
        )
        st.stop()
    if not index_exists():
        st.error("No index yet. Index a project in the sidebar first.")
        st.stop()

    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            retriever = get_retriever()
            try:
                if mode == "Agent":
                    from copilot.agent import Agent

                    text, ids = Agent(retriever).run(question, verbose=False)
                    sources = [
                        source_from_chunk(retriever.chunks[i], "read by the agent")
                        for i in ids
                        if i in retriever.chunks
                    ]
                else:
                    from copilot.llm import answer

                    results = retriever.search(question, top_k=top_k)
                    text = answer(question, results)
                    sources = [
                        source_from_chunk(r["chunk"], r["reason"]) for r in results
                    ]
            except Exception as error:
                st.error(f"Something went wrong: {error}")
                st.stop()
        st.write(text)
        show_sources(sources)

    st.session_state.asked += 1
    st.session_state.history.append(
        {"question": question, "answer": text, "sources": sources}
    )