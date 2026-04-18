# src/tools/arxiv_search.py

import arxiv
from langchain_core.tools import tool
from typing import List

# -------------------------------------------------------
# The @tool decorator is the magic ingredient.
# It tells LangGraph: "this function is available 
# for the LLM to call when it decides it needs it."
# The docstring is NOT just for humans — the LLM reads
# it to decide WHEN and HOW to use this tool.
# -------------------------------------------------------

@tool
def search_arxiv_papers(query: str, max_results: int = 5) -> List[dict]:
    """
    Search Arxiv for academic papers in a given topic.
    Use this tool when you need to find research papers
    about a specific subject, concept or technique.

    Args:
        query: The search query string (e.g. 'LoRA finetuning vision transformers')
        max_results: Number of papers to return (default 5, max 10)
    
    Returns:
        List of papers with title, author, summary, and URL
    """

    # cap results to avoid overloading the context window
    max_results = min(max_results, 10)

    # Build the Arxiv search client
    # arxiv.Search is the core object - it takes your query and search parameters

    search = arxiv.Search(
        query=query,
        max_results = max_results,
        sort_by=arxiv.SortCriterion.Relevance # most relevant first
    )

    client = arxiv.Client()
    results = []

    for paper in client.results(search):
        results.append(
            {
                "title": paper.title,
                "authors": [author.name for author in paper.authors[:3]], # first 3 authors
                "published": paper.published.strftime("%Y-%m-%d"),
                "summary": paper.summary[:500], # first 500 chars to save tokens
                "url": paper.entry_id,
                "pdf_url": paper.pdf_url,
            }
        )

    return results

@tool
def fetch_paper_details(arxiv_id: str) -> dict:
    """
    Fetch detailed information about a specific ArXiv paper using its arxiv ID or URL.
    Use this tool when you need deeper information about a specific paper -
    full abstract, all authors and categories

    Args:
        arxiv_id: The ArXiv paper ID (e.g. '2301.12345') or
                  full URL (e.g. 'http://arxiv.org/abs/2301.12345v1')

    Returns:
        Detailed paper information inlcuding full abstarct and categories
    """
    # Handle both full URLS and bare IDS
    # e.g. "http://arxiv.org/abs/2301.12345v1" -> "2301.12345"

    if "arxiv.org" in arxiv_id:
        arxiv_id = arxiv_id.split("/abs/")[-1]
        arxiv_id = arxiv_id.split("v")[0] # remove version number

    print(f"\n  📄 Fetching paper: {arxiv_id}")
    search = arxiv.Search(id_list=[arxiv_id])
    client = arxiv.Client()

    results = list(client.results(search))

    if not results:
        return {"error": f"No paper found with ID: {arxiv_id}"} 

    paper = results[0]   

    return {
        "title": paper.title,
        "authors": [author.name for author in paper.authors],
        "published": paper.published.strftime("%Y-%m-%d"),
        "updated": paper.updated.strftime("%Y-%m-%d"),
        "summary": paper.summary, # full abstract this time
        "categories": paper.categories,
        "url": paper.entry_id,
        "pdf_url": paper.pdf_url
    }
    

if __name__ == "__main__":
    from rich import print # pretty colored output

    print("\n[bold green]Testing ArXiv Search Tool...[/bold green]\n")
    results = search_arxiv_papers.invoke({
        "query": "LoRA finetuning large language models",
        "max_results": 3
    })

    for i, paper in enumerate(results, 1):
        print(f"[bold cyan]Paper {i}:[/bold cyan]")
        print(f"  Title    : {paper['title']}")
        print(f"  Authors  : {', '.join(paper['authors'])}")
        print(f"  Published: {paper['published']}")
        print(f"  URL      : {paper['url']}")
        print(f"  PDF      : {paper['pdf_url']}") 
        print(f"  Summary  : {paper['summary'][:200]}...")
        print()