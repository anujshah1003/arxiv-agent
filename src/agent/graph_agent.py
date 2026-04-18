# src/agent/graph_agent.py

import os
import json
from dotenv import load_dotenv

# LangGraphs imports
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.messages import SystemMessage

# typing_extensions gives us the State definition tools
from typing import Annotated
from typing_extensions import TypedDict

# our existing peices
from langchain_groq import ChatGroq
from src.tools.arxiv_search import search_arxiv_papers

load_dotenv()

# ----------------------------------------------------------
# THE STATE
# TypedDict means this is a dictionary with typed fields.
# 
# The "Annotated[list, add_messages]" part is LangGraph magic:
# - Plain list would REPLACE messages each step
# - add_messages tells LangGraph to APPEND instead
# 
# This is how your conversation history grows automatically
# without you manually doing messages.append() like Block 3
# ----------------------------------------------------------

class AgentState(TypedDict):
    messages: Annotated[list,add_messages]

# Nodes
# IN LangGraph every step is a node- Just a python function
# that take state and returns updated State
# We exactly need two nodes
# Node 1: llm_node -> calls the LLM, get the response
# Node 2: tool_node -> executes whatever tool the LLM asked for

TOOLS_LIST = [search_arxiv_papers]
TOOLS_MAP = {"search_arxiv_papers": search_arxiv_papers}

def create_llm():
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0
    )
    return llm.bind_tools(TOOLS_LIST)

# ----------------------------------------------------------
# Node 1: LLM Node
# Receives the current state, calls the LLM with all 
# messages so far, returns the LLM's response.
# LangGraph automatically appends it to state.messages
# because of the add_messages annotation we set up.
# ----------------------------------------------------------

def llm_node(state: AgentState) -> AgentState:
    print(f"\n📍 LLM Node: thinking...")

    llm = create_llm()

    # prepend system message to the current messages
    # state["messages"] contains the full history so far

    all_messages = [
        SystemMessage(content="""You are an expert AI research assistant
        specializing in machine learning and deep learning papers.
        
        When given a research topic:
        1. Search for relevant papers using the search tool
        2. Analyze the results carefully
        3. Provide a structured summary with key findings
        
        Always search before answering. Never make up paper titles or authors.""")
    ] + state["messages"]

    response = llm.invoke(all_messages)
    print(f"  🧠 LLM responded (tool_calls: {len(response.tool_calls)})")

    # return only the new message - LangGraph appends it
    # This is different from block 3 where you did messages.append()

    return {"messages": [response]}

# ----------------------------------------------------------
# NODE 2: Tool Node
# Reads the last message in state (the LLM's tool call),
# executes the tool, appends result back into state.
# ----------------------------------------------------------

def tool_node(state: AgentState) -> AgentState:
    print(f"\n🔧 Tool Node: executing tools...")

    # the last message in the state is always the LLM's
    # tool call request - we just need to execute it

    last_message = state["messages"][-1]
    tool_results = []

    for tool_call in last_message.tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]

        print(f"  🔧 Calling : {tool_name}")
        print(f"  📥 Args    : {json.dumps(tool_args, indent=2)}")
        
        tool_fn = TOOLS_MAP[tool_name]
        result  = tool_fn.invoke(tool_args)
        
        print(f"  ✅ Got {len(result)} results back")

        # ToolMessage links result back to the tool call id
        # same concept as Block 3 but LangGraph handles the message history 
        # automatically  

        from langchain_core.messages import ToolMessage
        tool_results.append(
            ToolMessage(
                content=json.dumps(result),
                tool_call_id=tool_call["id"]
            )
        )      

    return {"messages": tool_results}

# The Router
# In Block 3 you had:
# if response.tool_calls:   # manual routing
#      ...
# else:
#    return response.content

#In LangGraph this becomes a router function — a function that returns 
# the name of the next node to go to:
# ----------------------------------------------------------
# THE ROUTER
# This is a conditional edge function.
# It looks at the current state and decides:
# → "tools"  if LLM wants to call a tool
# → END       if LLM has a final answer
#
# It returns a STRING which is the name of the next node.
# LangGraph uses this string to decide where to go next.
# ----------------------------------------------------------

def should_continue(state: AgentState) -> str:
    last_message = state["messages"][-1]

    if last_message.tool_calls:
        print(f"\n  ↪️  Routing to: tool_node")
        return "tools"
    
    print(f"\n  ↪️  Routing to: END")
    return END

def build_graph():

    # 1. Create the graph with our state type

    graph = StateGraph(AgentState)

    # 2. Add nodes (the step)
    # First arg = the name you'll refer to in edges
    # Second arg = the function to run

    graph.add_node("llm", llm_node)
    graph.add_node("tools", tool_node)

    # 3. Add edges (the flow)

    # START -> llm : Always start at the LLM node
    # tools -> llm : after a tool runs, go back to LLM
    #                 (LLM needs to read the tool result)

    # llm -> should_continue: this is a CONDITIONAL edge
    # if tool call -> go to "tools" node
    # if no tool call -> go to END

    graph.add_edge(START, "llm")
    graph.add_edge("tools", "llm")
    graph.add_conditional_edges("llm", should_continue)

    return graph.compile()

    """
    Here is what the graph looks like visually
    START
    ↓
    [llm_node] ←————————————┐
    ↓                       │
    should_continue?        │
        ├── tool call → [tool_node]
        └── done      → END
    """
    
# Run the agent

def run_agent(user_query: str) -> str:
    from langchain_core.messages import HumanMessage

    graph = build_graph()
    # app = build_graph()  # this is the compiled graph

    print(f"\n{'='*50}")
    print(f"🤖 LangGraph Agent starting...")
    print(f"Query: {user_query}")
    print(f"{'='*50}")

    # .stream() run the graph and yields state after each node
    # this lets you see exactly what's happening at each step

    final_state = None

    for state in graph.stream(
        {"messages": [HumanMessage(content=user_query)]},
        stream_mode = "values"  # ← "values" means yield full state each time
    ):
        final_state = state  # ← we keep overwriting this

    # # .invoke() is stable across all LangGraph versions
    # # It runs the full graph and returns the final state
    # final_state = app.invoke(
    #     {"messages": [HumanMessage(content=user_query)]}
    # )

    # final answer is always the last message in state
    return final_state["messages"][-1].content

if __name__=="__main__":
    from rich import print

    query = "What are the latest techniques for finetuning large language models efficiently?"
    result = run_agent(query)

    print("\n[bold green]📄 Final Answer:[/bold green]")
    print(result)

    query2 = "Tell me more about the first paper?"
    result2 = run_agent(query2)

    
    print("\n[bold green]📄 Final Answer:[/bold green]")
    print(result2)
