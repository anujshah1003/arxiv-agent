# 🔬 ArXiv Research Agent
### A Conversational AI Agent — and a Tutorial for Building It

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![LangGraph](https://img.shields.io/badge/LangGraph-latest-green.svg)](https://github.com/langchain-ai/langgraph)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---
An agentic AI tool that helps you research ML/AI papers through natural conversation. 
Ask questions, get paper recommendations, dive deep into specific papers — all from your terminal.

Built with LangGraph, Groq (free Llama 3), and the ArXiv API
## What Is This?

Two things in one repo:

**1. A usable tool** — a CLI agent that searches ArXiv for ML/AI papers, fetches deep details, and remembers your conversation across turns.

**2. A tutorial** — a complete, step-by-step notebook for deep learning engineers who know model training but feel lost in agentic AI. Every concept explained from first principles.

---

## Demo

```
🧑 You: Find me recent papers on efficient LLM finetuning

📍 LLM Node: thinking...
  ↪️  Routing → tool_node
🔧 Tool Node: executing...
  🔧 Calling: search_arxiv_papers
  ✅ Got 5 results

🤖 Agent:
╭──────────────────────────────────────────────────────╮
│ Here are 5 key papers on efficient LLM finetuning:   │
│                                                      │
│ 1. LoRA: Low-Rank Adaptation of Large Language Models│
│    📄 arxiv.org/abs/2106.09685                       │
│    💻 github.com/microsoft/LoRA                      │
│                                                      │
│ 2. QLoRA: Efficient Finetuning of Quantized LLMs     │
│    📄 arxiv.org/abs/2305.14314                       │
╰──────────────────────────────────────────────────────╯

🧑 You: Tell me more about the first one

🤖 Agent: [remembers context, fetches full abstract + all authors]
```

---

## Features

- 🔍 **Semantic paper search** — finds relevant papers by topic
- 📄 **Deep paper analysis** — fetches full abstracts, all authors, categories
- 💻 **GitHub link extraction** — scans abstracts for code repositories
- 🧠 **Conversation memory** — ask follow-up questions naturally
- ⚡ **Fast** — powered by Groq's free Llama 3 70B
- 🖥️ **Clean CLI** — three modes for different workflows

---

## Quickstart (Just Use the Tool)

### 1. Clone and install

```bash
git clone https://github.com/yourusername/arxiv-agent
cd arxiv-agent
pip install uv
uv sync
uv pip install -e .
```

### 2. Set up API keys

```bash
cp .env.example .env
# Edit .env — add your Groq API key (free at console.groq.com)
```

### 3. Run

```bash
# Interactive chat with memory (recommended)
uv run python cli.py chat

# Resume a previous session
uv run python cli.py chat --thread session-1234567890

# Quick paper search
uv run python cli.py search "LoRA finetuning" --max 5

# One-shot question
uv run python cli.py ask "What is the difference between LoRA and QLoRA?"
```

---

## Follow the Tutorial (Learn How It's Built)

The notebook `arxiv_agent_tutorial.ipynb` walks you through building this agent from scratch — no prior agentic AI experience needed.

```bash
uv run jupyter notebook arxiv_agent_tutorial.ipynb
```

### Who the tutorial is for

✅ You know deep learning (training loops, loss functions, finetuning)  
✅ You've heard of LangChain/LangGraph but never used them  
✅ You want to understand agents from first principles, not just copy-paste  

### Tutorial Roadmap

| Block | Topic | What You Build |
|---|---|---|
| **0** | What is an Agent? | Mental model — DL vs agentic AI |
| **1** | Environment Setup | UV, project structure, API keys |
| **2** | Your First Tool | ArXiv search + paper detail tools |
| **3** | Hand-Rolled Agent | Agent loop with NO framework — the most important block |
| **4** | LangGraph Agent | Same agent, industry-standard framework |
| **5** | Memory + Multi-Tool | Multi-turn conversation with MemorySaver |
| **6** | CLI + GitHub | Ship it as a real usable tool |

> **Block 3 is the most important.** Building the agent by hand first means you'll truly understand what LangGraph does — not just how to use it.

Also see `CONCEPTS.md` for a quick reference card of every concept covered.

---

## Architecture

```
User Query
    ↓
┌─────────────┐
│  LLM Node   │ ← Llama 3 70B via Groq (free)
│  (Reason)   │
└──────┬──────┘
       │ tool call?
  ┌────┴──────────────┐
  │                   │
  ▼                   ▼
[search_arxiv]   [fetch_paper]     ← Tools
papers by topic  details by ID
  │                   │
  └────────┬──────────┘
           ▼
┌─────────────┐
│  LLM Node   │ ← reads tool results, writes answer
│  (Answer)   │
└─────────────┘
       ↓
  Final Answer

Memory: MemorySaver (persists state between turns via thread_id)
Observability: LangSmith (optional, traces every node)
```

---

## Stack (100% open source, free to run)

| Tool | Purpose |
|---|---|
| [Groq + Llama 3](https://console.groq.com) | Free LLM inference |
| [LangGraph](https://github.com/langchain-ai/langgraph) | Agent framework |
| [`arxiv`](https://pypi.org/project/arxiv/) | Paper search API |
| [LangSmith](https://smith.langchain.com) | Agent observability (optional) |
| [Typer](https://typer.tiangolo.com) | CLI framework |
| [Rich](https://github.com/Textualize/rich) | Terminal UI |
| [UV](https://github.com/astral-sh/uv) | Package manager |

---

## Project Structure

```
arxiv-agent/
├── arxiv_agent_tutorial.ipynb  ← start here to learn
├── CONCEPTS.md                 ← quick reference for all concepts
├── src/
│   ├── tools/
│   │   └── arxiv_search.py     ← Block 2: two tools
│   └── agent/
│       ├── research_agent.py   ← Block 3: hand-rolled agent
│       ├── graph_agent.py      ← Block 4: LangGraph agent
│       └── memory_agent.py     ← Block 5: memory + multi-tool
├── cli.py                      ← Block 6: CLI entry point
├── .env.example                ← API key template
└── pyproject.toml
```

---

## Roadmap

- [x] ArXiv paper search with GitHub link extraction
- [x] Deep paper detail fetching
- [x] Conversation memory with MemorySaver
- [x] CLI with chat / search / ask commands
- [x] LangSmith observability
- [ ] Vector DB memory (remember papers across sessions)
- [ ] Reproducibility checker (does the paper's code actually run?)
- [ ] Gradio web UI (shareable link, no terminal needed)
- [ ] Export summaries to Markdown

---

## Contributing

PRs welcome — bug fixes, better explanations, new tools.

1. Fork the repo
2. Create a branch: `git checkout -b improve/block-3-explanation`
3. Commit your changes
4. Open a PR with a clear description of what you changed and why

---

## License

MIT — use freely, attribution appreciated.

---

*Built by a deep learning engineer learning agentic AI one block at a time.*
