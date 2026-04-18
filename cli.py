# cli.py

import typer
import time
from rich import print
from rich.panel import Panel
from rich.console import Console
from rich.markdown import Markdown

app = typer.Typer()
console = Console()

# ----------------------------------------------------------
# We import the agent lazily (inside commands) so the CLI
# starts fast and only loads heavy dependencies when needed
# ----------------------------------------------------------

def get_agent():
    from src.agent.memory_agent import build_graph
    return build_graph()

# ----------------------------------------------------------
# COMMAND 1: chat
# The main interactive conversational mode
# Usage: uv run python cli.py chat
# ----------------------------------------------------------

@app.command()
def chat(
    thread_id: str = typer.Option(
        None,
        "--thread",
        "-t",
        help="Resume a previous conversation by its thread ID")
):
    
    """
    Start an interactive research conversation with the ArXiv agent.
    Ask about any ML/AI topic and get paper recommendations.
    """

    from langchain_core.messages import HumanMessage

    # Generate a new thread_id if not provided
    if not thread_id:
        thread_id = f"session-{int(time.time())}"

    agent = get_agent()
    config = {"configurable": {"thread_id": thread_id}}

    print(Panel.fit(
        f"[bold cyan]ArXiv Research Agent[/bold cyan]\n\n"
        f"[dim]Thread ID: {thread_id}[/dim]\n"
        f"[dim]Use --thread {thread_id} to resume this conversation later[/dim]\n\n"
        f"[yellow]Commands:[/yellow] 'quit' to exit · 'new' to start fresh",
        border_style="cyan",
        title="🔬 Research Assistant"        
    ))

    while True:
        try:
            user_input = input("\n🧑 You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n[yellow]Goodbye![/yellow]")
            break

        if not user_input:
            continue

        if user_input.lower() == "quit":
            print(f"\n[yellow]Session saved. Resume with:[/yellow]")
            print(f"[bold]uv run python cli.py chat --thread {thread_id}[/bold]")
            break

        if user_input.lower() == "new":
            thread_id = f"session-{int(time.time())}"
            config    = {"configurable": {"thread_id": thread_id}}
            print(f"\n[yellow]Fresh conversation started.[/yellow]")
            print(f"[dim]New thread: {thread_id}[/dim]")
            continue

        # Run agent with streaming so user sees progress
        with console.status("[dim]Agent thinking...[/dim]", spinner="dots"):
            final_state = None
            for state in agent.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=config, stream_mode="values"):

                final_state = state

        answer = final_state["messages"][-1].content

        # Render the answer as Markdown — looks beautiful in terminal
        print(f"\n[bold green]🤖 Agent:[/bold green]")
        print(Panel(
            Markdown(answer),
            border_style="green",
            padding=(1, 2)
        ))        
# ----------------------------------------------------------
# COMMAND 2: search
# Quick one-shot search without entering chat mode
# Usage: uv run python cli.py search "LoRA finetuning"
# ----------------------------------------------------------
@app.command()
def search(
    query: str = typer.Argument(..., help="Research topic to search for"),
    max_results: int = typer.Option(5, "--max", "-n", help="Number of papers to return"),
):
    """
    Quick one-shot search for papers on a topic.
    No conversation — just fast results.
    """
    from src.tools.arxiv_search import search_arxiv_papers
    from rich.table import Table

    with console.status(f"[dim]Searching for '{query}'...[/dim]", spinner="dots"):
        results = search_arxiv_papers.invoke({
            "query": query,
            "max_results": max_results
        })

    if not results:
        print(f"[red]No papers found for: {query}[/red]")
        raise typer.Exit(1)

    # Render results as a clean table
    table = Table(
        title=f"📄 Papers found for: '{query}'",
        show_lines=True,
        border_style="cyan"
    )
    table.add_column("Title",     style="bold white", max_width=50)
    table.add_column("Authors",   style="cyan",       max_width=25)
    table.add_column("Published", style="yellow",     max_width=12)
    table.add_column("URL",       style="blue",       max_width=35)

    for paper in results:
        table.add_row(
            paper["title"],
            ", ".join(paper["authors"]),
            paper["published"],
            paper["url"]
        )

    console.print(table)


# ----------------------------------------------------------
# COMMAND 3: ask
# One-shot question answered by the full agent
# Usage: uv run python cli.py ask "What is LoRA?"
# ----------------------------------------------------------
@app.command()
def ask(
    question: str = typer.Argument(..., help="Your research question"),
):
    """
    Ask the agent a single research question and get a full answer.
    Great for scripting or quick lookups.
    """
    from langchain_core.messages import HumanMessage

    agent  = get_agent()
    config = {"configurable": {"thread_id": f"oneshot-{int(time.time())}"}}

    with console.status("[dim]Agent thinking...[/dim]", spinner="dots"):
        final_state = None
        for state in agent.stream(
            {"messages": [HumanMessage(content=question)]},
            config=config,
            stream_mode="values"
        ):
            final_state = state

    answer = final_state["messages"][-1].content

    print(Panel(
        Markdown(answer),
        title=f"[bold cyan]Answer: {question[:50]}...[/bold cyan]",
        border_style="cyan",
        padding=(1, 2)
    ))

if __name__ == "__main__":
    app()
                
