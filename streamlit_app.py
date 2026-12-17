from pathlib import Path

import streamlit as st

from copilot import config

st.set_page_config(page_title="Codebase Copilot", page_icon="🧭", layout="wide")


@st.cache_resource(show_spinner="Loading search index...")
def get_retriever():
    from copilot.retriever import Retriever

    return Retriever()


def index_exists():
    return config.CHROMA_DIR.exists() and (config.DATA_DIR / "chunks.json").exists()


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


with st.sidebar:
    st.header("Codebase")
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
        help="Standard searches once. Agent lets the model explore step by step.",
    )
    top_k = st.slider("Direct matches", 1, 8, 3)

st.title("Codebase Copilot")
st.caption("Ask questions about an indexed Python codebase.")

if "history" not in st.session_state:
    st.session_state.history = []

for turn in st.session_state.history:
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        st.write(turn["answer"])
        show_sources(turn["sources"])

question = st.chat_input("Ask about the code...")

if question:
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

    st.session_state.history.append(
        {"question": question, "answer": text, "sources": sources}
    )