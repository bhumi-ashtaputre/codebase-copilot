# Codebase Copilot

![Codebase Copilot chat UI](docs/screenshot.png)

**Live demo:** https://codebase-copilot-rag.streamlit.app

The demo runs on a free host, so it may take a minute to wake up if nobody has used it for a while. Each visitor session is limited to 10 questions.

A RAG-powered assistant that answers questions about a Python codebase, with the exact code it used shown as sources. It chunks code along its structure (AST), builds a call graph, and combines semantic and keyword search before asking an LLM to answer from the retrieved code only.

Built as a learning project, with an evaluation harness used to test each design decision.

## How it works

1. **Parse:** Python's `ast` module splits each file into one chunk per function, method, and class summary, so code is never cut mid-function.
2. **Graph:** a NetworkX graph records which functions call or contain which others.
3. **Index:** each chunk's name and docstring are embedded locally (`all-MiniLM-L6-v2`) and stored in ChromaDB. A BM25 keyword index is built alongside.
4. **Retrieve:** vector and keyword results are merged with Reciprocal Rank Fusion, then a small number of graph neighbors of the top results are added.
5. **Answer:** the retrieved code goes to an LLM (Gemma, through the Gemini API) with instructions to answer only from that code and to cite files and functions. Requests retry with exponential backoff when the API is busy.
6. **Agent mode (optional):** the model can search, read chunks, and follow graph links over several steps before answering.

## Evaluation

I tested retrieval on the Flask source code (404 chunks) with two question sets of 20 questions each. The LLM wrote each question from a function that has a docstring, and that function is the answer key.

- **Exam 1, plain wording:** questions avoid any code identifiers.
- **Exam 2, natural wording:** questions are phrased the way a developer would search.

Metrics are hit@5 (is the right function in the top 5 results?) and MRR (how high does it rank, on average?).

| Method | Exam 1 hit@5 | Exam 1 MRR | Exam 2 hit@5 | Exam 2 MRR |
|---|---|---|---|---|
| Vector only | 40% | 0.17 | 85% | 0.73 |
| Keyword (BM25) | 20% | 0.13 | 85% | 0.72 |
| Hybrid (RRF) | 35% | 0.22 | 100% | 0.76 |

### Experiments

- **Embed name and docstring only, not the code.** On exam 1, hybrid hit@5 rose from 25% to 35% and vector-only from 25% to 40%. On exam 2 the result was neutral (hybrid 100% in both cases). I kept the change.
- **Limit graph expansion** to the top 2 results and 2 neighbors each, preferring neighbors the search also ranked. The first version sent about 28 chunks to the LLM on exam 1 and 19 on exam 2. The revised version sends about 8, and the right function was in context for 40% of exam 1 questions (45% before) and 100% of exam 2 questions (unchanged).

### Findings and limitations

- Hybrid search helped mainly on coverage: vector and keyword search missed different questions on exam 2, and merging them found all 20. It did not always rank the right answer first.
- Of 12 misses I examined on exam 1, 6 were real retrieval failures, 3 were questions with several valid answers, and 3 were cases where a closely related function was returned instead of the answer key. Scores are therefore pessimistic. I did not loosen the answer key after seeing results.
- Only 20 questions per set, so one question is 5 percentage points. Small differences are noise.
- I tuned against exam 1 during development, so its scores are optimistic about unseen questions. Exam 2 was written afterward.
- The questions are model-generated and answer keys hold a single function.
- Only retrieval is measured, not the quality of the written answers.
- Call links are matched by function name only, so methods that share a name can be linked wrongly.
- Python only, and tested on one codebase.

## Run it yourself

```bash
git clone https://github.com/bhumi-ashtaputre/codebase-copilot.git
cd codebase-copilot
python -m venv .venv
.venv\Scripts\activate        # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Create a `.env` file (see `.env.example`) with a Gemini API key and model name:

```
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemma-4-31b-it
```

Index a project and ask questions:

```bash
copilot index path/to/python/project
copilot ask "how does login work?"
copilot ask "how does login work?" --agent
```

Run the chat UI:

```bash
streamlit run streamlit_app.py
```

Reproduce the evaluation:

```bash
git clone --depth 1 https://github.com/pallets/flask.git eval_repos/flask
copilot index eval_repos/flask/src/flask
python evals/run_eval.py
python evals/run_eval.py questions_natural.json
```

## Project layout

```
src/copilot/
  parser.py     AST chunking
  graph.py      call graph
  indexer.py    embeddings, ChromaDB, chunk and graph files
  retriever.py  vector + BM25 + RRF + graph expansion
  llm.py        answer generation with retries
  agent.py      step-by-step retrieval loop
  cli.py        command-line interface
evals/          question sets and scoring script
streamlit_app.py
```

## Demo data

The bundled demo index (`demo_data/`) is built from the source code of [Flask](https://github.com/pallets/flask), which is released under the BSD-3-Clause license by Pallets.