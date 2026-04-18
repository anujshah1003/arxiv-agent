# src/agent/research_agent.py

import json
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

# Import tool we built in block 2
from src.tools.arxiv_search import search_arxiv_papers

load_dotenv() # loads GROQ_API_KEY from .env file

# ---------------------------------------------------------
# TOOLS REGISTRY
# This is just a dictionary mapping tool name → function
# When the LLM says "call search_arxiv_papers", we look 
# it up here and call the actual Python function
# ---------------------------------------------------------

TOOLS = {
    "search_arxiv_papers": search_arxiv_papers
}

TOOLS_LIST = list(TOOLS.values()) # LangChain needs a list format


# Initialize the llm

def create_llm():
    """
    Creates and return the LLM client.

    We use ChatGroq which gives us free access to Llama 3.

    bind_tools() is the key call here - it tells the LLM:
    "These are the tools available to you. When you need one, don't make
    up an answer - call the tool instead."

    The LLM never actually calls the too itself. It just says "I want to call this
    tool with these args." 
    Your code then actually executes it.
    """

    llm = ChatGroq(
        model = "llama-3.3-70b-versatile", # best free model on Groq right now
        api_key = os.getenv("GROQ_API_KEY"),
        temperature=0 # 0 = deterministic, good for research tasks
    )

    return llm.bind_tools(TOOLS_LIST)

# The Tool Executor

def execute_tool_call(tool_call: dict) -> str:
    """
    When the LLM decides to use a tool, this function:
    1. Reads which tool the LLM wants to call
    2. Reads what arguments the LLM wants to pass
    3. Actually calls teh python function
    4. Returns the result as a string

    This is the bridge between "LLM wants a tool" and "tool actually runs".
    """

    tool_name = tool_call["name"]
    tool_args = tool_call["args"]

    print(f"\n  🔧 Calling tool : {tool_name}")
    print(f"  📥 With args    : {json.dumps(tool_args, indent=2)}")  

    # Look up the tool function and call it
    tool_function = TOOLS[tool_name]
    result = tool_function.invoke(tool_args)

    print(f"  ✅ Tool returned : {len(result)} results")
    
    return json.dumps(result)  # must be a string to go back into messages

# The Agent Loop (Hear of Block 3)

def run_agent(user_query: str) -> str:
    """
    The core agent loop.

    This function is the entire "agent" - nothing more than a while loop
    that keeps calling the LLM until it decided it has a final answer.
    """  

    llm = create_llm()

    # --------------------------------------------------
    # Initialize the message history.
    # SystemMessage sets the agent's behavior and persona.
    # HumanMessage is the user's question.
    # Everything else gets appended as the loop runs.
    # --------------------------------------------------
    messages = [
        SystemMessage(content="""You are an expert AI reserach assistant
                      specializing in machine learning and deep learning papers.
                      
                      When given a research topic:
                      1. Search for relevant papers using the search tool
                      2. Analyze the results carefully
                      3. Provide a structured summary with key findings
                      
                      Always search before answering. Never make up a paper titles
                      or authors."""),
        HumanMessage(content=user_query)
    ]

    print(f"\n{'='*50}")
    print(f"🤖 Agent starting for query: {user_query}")
    print(f"{'='*50}")

    # --------------------------------------------------
    # THE LOOP
    # We keep going until the LLM stops calling tools
    # and gives us a plain text final answer
    # --------------------------------------------------  

    step=0
    while True:
        step+=1
        print(f"\n📍 Step {step}: Calling LLM...")

        # call the LLM with entire message history
        response = llm.invoke(messages)

        # append LLM's response to history
        # (so it remebers what it already said/did)
        messages.append(response)

        #---------------------------------------------
        # KEY Decision Point
        # Did the LLM respond with a tool callm or a fial answer?
        # Check response.tool_calls to find out

        if response.tool_calls:
            # LLM wants to call one or more tools
            print(f"  🔍 LLM wants to call {len(response.tool_calls)} tool(s)")

            for tool_call in response.tool_calls:
                # Executet teh tool
                tool_result = execute_tool_call(tool_call)
                # ------------------------------------------
                # Append tool result back into message history
                # ToolMessage ties the result to the specific
                # tool_call_id so the LLM knows which call 
                # this result belongs to
                # ------------------------------------------
                messages.append(
                    ToolMessage(
                        content=tool_result,
                        tool_call_id=tool_call["id"]
                    )
                )
        else:
            # No tool calls = LLM has a final answer
            print(f"\n{'='*50}")
            print(f"✅ Agent finished in {step} steps")
            print(f"{'='*50}\n")
            return response.content
        
if __name__ == "__main__":
    from rich import print
    
    query = "What are the latest techniques for finetuning large language models efficiently?"
    
    result = run_agent(query)
    
    print("\n[bold green]📄 Final Answer:[/bold green]")
    print(result)