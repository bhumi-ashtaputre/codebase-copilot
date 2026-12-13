import typer

from copilot import config

app = typer.Typer(help="Ask questions about a Python codebase.")


@app.command()
def index(
    repo: str = typer.Argument(..., help="Path to the Python project to index"),
):
    """Read a codebase and build the search index and graph."""
    from copilot.indexer import build_index

    chunks = build_index(repo)
    typer.echo(f"Indexed {len(chunks)} chunks from {repo}")


@app.command()
def ask(
    question: str = typer.Argument(..., help="Your question, in quotes"),
    top_k: int = typer.Option(3, "--top-k", "-k", help="Number of direct matches"),
    agent: bool = typer.Option(
        False, "--agent", help="Let the model explore the code step by step"
    ),
):
    """Ask a question about the indexed codebase."""
    if not config.CHROMA_DIR.exists():
        typer.echo("No index found. Run: copilot index <path-to-repo>")
        raise typer.Exit(code=1)

    if agent:
        from copilot.agent import Agent

        text, sources = Agent().run(question)
        typer.echo("\n" + text)
        typer.echo("\nCode read:")
        for chunk_id in sources:
            typer.echo(f"  {chunk_id}")
        return

    from copilot.llm import answer
    from copilot.retriever import Retriever

    results = Retriever().search(question, top_k=top_k)
    typer.echo(answer(question, results))

    typer.echo("\nSources:")
    for item in results:
        c = item["chunk"]
        typer.echo(
            f"  {c.file}:{c.start_line}-{c.end_line}  {c.name}  [{item['reason']}]"
        )


if __name__ == "__main__":
    app()