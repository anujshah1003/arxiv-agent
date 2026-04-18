# 📚 Concepts Quick Reference
*All the key ideas from the tutorial in one place*

---

## Agent vs Normal LLM Call

```
Normal LLM:   Input → Model → Output              (one shot)
Agent:        Goal → [Think → Act → Observe] → Answer   (loop)
```

---

## The 3 Core Agent Components

| Component | What | Analogy |
|---|---|---|
| **Brain** | LLM that decides what to do | Researcher deciding what to Google |
| **Tools** | Python functions the LLM can call | Google, calculator, database |
| **Loop** | Think → Act → Observe cycle | Researcher reading results, deciding next step |

---

## What is a Tool?

```python
@tool
def my_tool(query: str) -> List[dict]:
    """
    Description the LLM reads to know WHEN to use this tool.
    The LLM never sees your code — only this docstring + type signature.
    """
    # your code here
```

The `@tool` decorator turns a Python function into something the LLM can call.

---

## What is a Type Signature?

```python
def search(query: str, max_results: int = 5) -> List[dict]:
#          ^^^^^^^^^^^  ^^^^^^^^^^^^^^^^^^^    ^^^^^^^^^^^
#          input type   input + default        output type
```

The LLM generates a JSON payload to call your tool:
```json
{"query": "LoRA finetuning", "max_results": 3}
```
The type signature validates this before your function runs.

---

## LangGraph Core Concepts

```
StateGraph  = your agent as a directed graph
Node        = a step (llm_node, tool_node)
Edge        = a fixed path between nodes
Conditional Edge = a path decided at runtime by a router function
State       = typed dict passed between every node
```

---

## State and add_messages

```python
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    #                         ^^^^^^^^^^^^
    #                         APPEND new messages (not replace)
    #                         replaces manual messages.append()
```

Without `add_messages`: each node REPLACES messages  
With `add_messages`: each node APPENDS messages ✅

---

## The Router Pattern

```python
def should_continue(state: AgentState) -> str:
    last_message = state["messages"][-1]
    
    if last_message.tool_calls:
        return "tools"  # name of next node
    return END          # special LangGraph constant
```

Returns a **string** = name of next node. This replaces `if/else` in hand-rolled agents.

---

## Memory Types

```
State        → within one .invoke() call     (dies when run ends)
MemorySaver  → between .invoke() calls       (persists in RAM)
PostgresSaver→ between server restarts       (persists in database)
RAG/VectorDB → permanent knowledge storage  (semantic search)
```

---

## Thread ID

```python
config = {"configurable": {"thread_id": "session-123"}}

# Same thread_id = same conversation (agent remembers)
app.invoke({...}, config=config)  # Turn 1
app.invoke({...}, config=config)  # Turn 2 — agent remembers Turn 1

# Different thread_id = fresh start
config2 = {"configurable": {"thread_id": "session-456"}}
app.invoke({...}, config=config2)  # knows nothing about session-123
```

---

## .invoke() vs .stream()

```
.invoke()  → run full graph → return final state only
             use for: batch jobs, testing, pipelines

.stream()  → yield state after EVERY node
             use for: chatbots, CLI, any interactive UI
             better UX — user sees progress, not blank screen
```

---

## SystemMessage Placement

```python
def llm_node(state: AgentState) -> AgentState:
    # LOCAL variable — never stored in state
    all_messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    response = llm.invoke(all_messages)
    
    # Only response goes into state — SystemMessage is NOT stored
    return {"messages": [response]}
```

SystemMessage appears **once per LLM call** — never duplicates in state.

---

## How Claude.ai / ChatGPT Does Memory

```
Frontend stores full conversation history
Resends entire history on every request
LLM is completely stateless — remembers nothing

MemorySaver solves the same problem differently:
Backend saves state, injects it on next call
```

---

## Preventing Infinite Tool Loops

```python
# Add counter to state
class AgentState(TypedDict):
    messages       : Annotated[list, add_messages]
    tool_call_count: int

# Check in router
def should_continue(state):
    if state.get("tool_call_count", 0) >= 3:
        return END  # force stop
    if state["messages"][-1].tool_calls:
        return "tools"
    return END

# Increment in tool_node
return {
    "messages"       : tool_results,
    "tool_call_count": state.get("tool_call_count", 0) + 1
}
```

---

## Safely Extracting the Final Answer

```python
# ❌ Fragile — last message might be an empty tool call
answer = final_state["messages"][-1].content

# ✅ Robust — find the last real AIMessage
answer = next(
    (
        msg.content
        for msg in reversed(final_state["messages"])
        if isinstance(msg, AIMessage)
        and msg.content           # not empty string
        and not msg.tool_calls    # not a tool call request
    ),
    None
)
```

---

## The retrieve-then-rerank Pattern

```
Wide, shallow search first  → search_arxiv_papers (truncated summaries)
                               identifies candidates cheaply

Narrow, deep fetch second   → fetch_paper_details (full abstract)
                               only for the paper that matters

Result: much more token-efficient than fetching full details for all papers
```

---

## LangSmith — TensorBoard for Agents

Add to `.env` and get instant visual traces:
```
LANGCHAIN_API_KEY=...
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=arxiv-agent
```

Every run shows: which nodes fired, tokens used, latency per node, full message history.

---

## Common Bugs

```python
# 1. Missing () — returns function not compiled graph
return graph.compile()  # ✅ not graph.compile

# 2. Missing return in tool_node — silent None, agent loops
return {"messages": tool_results}  # ✅ always required

# 3. Print inside stream loop — output repeats once per node
for state in app.stream(...):
    final_state = state  # ← only this inside loop
print(answer)            # ← this outside loop

# 4. Committing .env with API keys
# Add to .gitignore: .env, .venv/, __pycache__/
```
