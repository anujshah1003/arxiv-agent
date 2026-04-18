# src/agent/memory_agent.py

import os
import json
from dotenv import load_dotenv

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver # <- NEW: the checkpointer

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, ToolMessage

from typing import Annotated
from typing_extensions import TypedDict

from src.tools.arxiv_search import search_arxiv_papers, fetch_paper_details

load_dotenv()

#----------------------------------------------------------------------
# State is identical to Block 4
# Nothing changes here - memory lives in the checkpointer
# not in teh state itself 
#----------------------------------------------------------------------

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]

# Tools Registry (updated with new tool)
# Both tools are available to agent now

TOOLS_LIST = [search_arxiv_papers,fetch_paper_details]
TOOLS_MAP = {
    "search_arxiv_papers": search_arxiv_papers,
    "fetch_paper_details": fetch_paper_details
}

SYSTEM_PROMPT = """You are an expert AI research assistant
specializing in machine learning and deep learning papers.

You have two tools available:
1. search_arxiv_papers  → use to find papers on a topic
2. fetch_paper_details  → use to get deep details on a specific paper

Workflow:
- For broad questions   → search first, summarize findings
- For specific papers   → fetch details, give thorough analysis
- For follow-up questions → use context from earlier in our conversation

Always search or fetch before answering. 
Never make up paper titles, authors, or results."""

# create Nodes (same pattern as Block 4)

def create_llm():
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key = os.getenv("GROQ_API_KEY"),
        temperature=0
    )

    return llm.bind_tools(TOOLS_LIST)

def llm_node(state: AgentState) -> AgentState:
    print(f"\n📍 LLM Node: thinking...")
    llm = create_llm()

    # This is a LOCAL variable — exists only inside this function call
        # The SystemMessage is never stored in state

    all_messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    response = llm.invoke(all_messages) # SystemMessage sent to LLM

    # ↓ Only the LLM's response goes back into state
    # SystemMessage is NOT included here. SystemMessage appears exactly once per LLM call — which is exactly right.
    return {"messages": [response]}

def tool_node(state: AgentState) -> AgentState:
    print(f"\n🔧 Tool Node: executing...")
    
    last_message = state["messages"][-1]
    tool_results = []

    for tool_call in last_message.tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]

        print(f"  🔧 Calling : {tool_name}")
        print(f"  📥 Args    : {json.dumps(tool_args, indent=2)}")

        tool_fn = TOOLS_MAP[tool_name]
        result = tool_fn.invoke(tool_args)

        print(f"  ✅ Done")

        tool_results.append(
            ToolMessage(
                content=json.dumps(result),
                tool_call_id = tool_call["id"]
            )
        )
    return {"messages": tool_results}  # ← ADD THIS

def should_continue(state: AgentState) -> str:
    
    last_message = state["messages"][-1]
    # print("last message: ", last_message)
    if last_message.tool_calls:
        print(f"\n  ↪️  Routing → tool_node")
        return "tools"
    print(f"\n  ↪️  Routing → END")
    return END

# Build graph with Checkpointer

def build_graph():
    #-----------------------------------------------------------------
    # MemorySaver is an in-memory checkpointer.
    # It saves the full state after every node run.
    # In production you'd swap this for a database-backed
    # checkpointer (Redis, PostgreSQL) - same API, just persistent
    # across server restarts.
    #-----------------------------------------------------------------

    checkpointer = MemorySaver()

    graph = StateGraph(AgentState)

    graph.add_node("llm", llm_node)
    graph.add_node("tools", tool_node)

    graph.add_edge(START, "llm")
    graph.add_edge("tools", "llm")

    graph.add_conditional_edges("llm", should_continue)

    # <- The only change from Block 4:
    # pass checkpointer into compile()
    return graph.compile(checkpointer=checkpointer)

# 5. The conversational Runner
# This is where memory becomes visible. We run multiple turns with the same thread_id

def run_conversation():
    from rich import print
    from rich.panel import Panel
    from rich.markdown import Markdown
    from langchain_core.messages import HumanMessage, AIMessage

    app = build_graph()

    #------------------------------------------------------------------
    # thread_id ties all turns together into one conversation.
    # same thread_id = agent remembers previous turns
    # change this to "session-2" and it starts completely fresh
    #------------------------------------------------------------------

    config = {"configurable": {"thread_id": "session-1"}}

    print(
        Panel.fit(
            "[bold cyan]ArXiv Research Agent with Memory[/bold cyan]\n"
            "Type [bold]'quit'[/bold] to exit, [bold]'new'[/bold] to start fresh conversation",
            border_style="cyan"
        )
    )

    while True:
        # Get user input
        user_input = input("\n🧑 You: ").strip()

        if not user_input:
            continue

        if user_input.lower() == "quit":
            print("\n[yellow]Goodbye![/yellow]")
            break

        if user_input.lower()=="new":
            # start a fresh conversation with new thread_id
            import time
            config = {"configurable": {"thread_id": f"session-{int(time.time())}"}}
            print(["\n[yellow]Started fresh conversation.[/yellow]"])
            continue

        print(f"\n[dim]Agent thinking...[/dim]")

        # Run the graph - same thread_id means it loads
        # full previous state before running

        final_state = app.invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config=config # <- this is how memory is tied to a session
        )

        # FInal answer is always the last message
        answer = final_state["messages"][-1].content

        print(f"\n[bold green]🤖 Agent:[/bold green]")
        print(Panel(answer, border_style="green"))


        #------- Fix repeated answer print

        # answer = next(
        #     (
        #         msg.content
        #         for msg in reversed(final_state["messages"])
        #         if isinstance(msg, AIMessage)
        #         and msg.content                # not empty string
        #         and not msg.tool_calls         # not a tool call request
        #     ),
        #     None
        # )

        # if not answer:
        #     print("[red]Agent did not produce a final answer. Check LangSmith trace.[/red]")
        # else:
        #     print(f"\n[bold green]🤖 Agent:[/bold green]")
        #     print(Panel(
        #         Markdown(answer),
        #         border_style="green",
        #         padding=(1, 2)
        #     ))


        #--------

        # # DEBUG: add this temporarily
        # for i, msg in enumerate(final_state["messages"]):
        #     print(f"Message {i}: type={type(msg).__name__}, content='{msg.content[:100]}'")

if __name__ == "__main__":
    run_conversation()        


