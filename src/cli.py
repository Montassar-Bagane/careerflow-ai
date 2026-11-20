"""
CLI entry point — quick way to test the multi-agent graph from the terminal.

Usage:
    python -m src.cli
"""

from __future__ import annotations

import asyncio

from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from langchain_core.messages import HumanMessage, AIMessage

from src.graph.workflow import build_graph


console = Console()


async def main():
    """Interactive CLI for CareerFlow AI."""
    console.print(Panel.fit(
        "[bold green]🚀 CareerFlow AI[/bold green]\n"
        "[dim]Multi-Agent Career Intelligence Platform[/dim]\n\n"
        "Commands:\n"
        "  [cyan]analyze[/cyan]    — Analyze your resume\n"
        "  [cyan]optimize[/cyan]   — Optimize your resume\n"
        "  [cyan]jobs[/cyan]       — Search job market\n"
        "  [cyan]interview[/cyan]  — Mock interview prep\n"
        "  [cyan]skills[/cyan]     — Skills gap analysis\n"
        "  [cyan]cover[/cyan]      — Generate cover letter\n"
        "  [cyan]quit[/cyan]       — Exit\n",
        title="Welcome",
        border_style="green",
    ))

    graph = build_graph()
    thread_id = "cli-session"

    while True:
        try:
            user_input = console.input("\n[bold cyan]You:[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            console.print("[yellow]👋 Goodbye! Good luck with your career![/yellow]")
            break

        config = {"configurable": {"thread_id": thread_id}}

        with console.status("[bold green]🧠 Agents are thinking...[/bold green]"):
            try:
                result = await graph.ainvoke(
                    {"messages": [HumanMessage(content=user_input)]},
                    config=config,
                )
            except Exception as e:
                console.print(f"[bold red]Error:[/bold red] {e}")
                continue

        # Print agent logs
        for log in result.get("agent_logs", []):
            console.print(f"  [dim]{log}[/dim]")

        # Print the AI response
        messages = result.get("messages", [])
        for msg in reversed(messages):
            if isinstance(msg, AIMessage):
                console.print()
                console.print(Panel(
                    Markdown(msg.content),
                    title=f"🤖 {result.get('current_agent', 'CareerFlow AI')}",
                    border_style="blue",
                ))
                break


if __name__ == "__main__":
    asyncio.run(main())
