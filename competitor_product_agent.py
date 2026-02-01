#!/usr/bin/env python3
"""
Competitor Product Agent - Find a competitor's equivalent product via Google search.

Given: Model Number, Product description, Competitor name
Workflow:
1. GPT: Extract search keywords (combining model #, description, competitor)
2. SerpAPI: Search Google for each keyword
3. GPT: Evaluate results and pick the best match for the expected product
"""

import os
import re
import sys
import json
from dataclasses import dataclass

from dotenv import load_dotenv
from openai import OpenAI
from serpapi import GoogleSearch

load_dotenv()

# Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
SERPAPI_KEY = os.getenv("SERPAPI_KEY") or os.getenv("SERP_API_KEY")
if not SERPAPI_KEY:
    try:
        from search import SERPAPI_KEY as _SK
        SERPAPI_KEY = _SK
    except ImportError:
        pass


@dataclass
class SearchResult:
    """A result from Google/SerpAPI."""

    title: str
    link: str
    snippet: str
    displayed_link: str
    source: str


# --- SerpAPI ---


def search_google(query: str, location: str = "Austin, Texas, United States") -> list[SearchResult]:
    """Search Google using SerpAPI. Returns list of SearchResult or empty list."""
    if not SERPAPI_KEY:
        print("Error: SERPAPI_KEY not set. Add it to .env or environment.")
        return []

    params = {
        "engine": "google",
        "q": query,
        "location": location,
        "google_domain": "google.com",
        "hl": "en",
        "gl": "us",
        "api_key": SERPAPI_KEY,
    }

    try:
        search = GoogleSearch(params)
        results = search.get_dict()
    except Exception as e:
        print(f"SerpAPI error: {e}")
        return []

    if "error" in results:
        print(f"SerpAPI error: {results['error']}")
        return []

    organic = results.get("organic_results", [])
    return [
        SearchResult(
            title=r.get("title", ""),
            link=r.get("link", ""),
            snippet=r.get("snippet", ""),
            displayed_link=r.get("displayed_link", ""),
            source=r.get("source", ""),
        )
        for r in organic
    ]


# --- GPT Agentic Workflow ---


def extract_search_keywords(
    client: OpenAI,
    model_number: str,
    description: str,
    competitor_name: str,
) -> list[dict]:
    """
    GPT Pass 1: Extract Google search keywords to find the competitor's equivalent product.
    Returns list of {keyword, confidence} dicts.
    """
    prompt = f"""You are helping find a competitor's product that matches or is equivalent to a reference product.

Reference product:
- Model number: {model_number}
- Description: {description}

Target competitor: {competitor_name}

Generate Google search queries that would best find the competitor's equivalent/equivalent product on their website or distributors. Include:
- Competitor name + model number (in case they use same/similar numbering)
- Competitor name + product type/category from description
- Competitor name + key specs (e.g., "60k lb anchor shackle")
- Alternative product names or catalog numbers if you know equivalents
- Order by likelihood of finding the product (confidence descending)

Return a JSON array. Example:
[
  {{"keyword": "Hubbell AS50BNK anchor shackle", "confidence": 95}},
  {{"keyword": "Hubbell 60k lb shackle", "confidence": 80}},
  {{"keyword": "Hubbell anchor shackle site:hubbell.com", "confidence": 75}}
]

Return ONLY valid JSON, no other text."""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
        )
        text = response.choices[0].message.content.strip()
        if "```" in text:
            m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
            text = m.group(1).strip() if m else text
        return json.loads(text)
    except (json.JSONDecodeError, AttributeError) as e:
        print(f"Warning: Could not parse keywords: {e}")
        base = f"{competitor_name} {model_number}" if competitor_name else model_number
        return [{"keyword": base, "confidence": 70}]


def evaluate_search_results(
    client: OpenAI,
    model_number: str,
    description: str,
    competitor_name: str,
    keyword: str,
    results: list[SearchResult],
) -> list[dict]:
    """
    GPT Pass 2: Evaluate Google results and pick best match for the expected product.
    Returns list of {title, url, confidence, reasoning} for matches.
    """
    results_text = "\n".join(
        f"- Title: {r.title}\n  Link: {r.link}\n  Snippet: {r.snippet}\n  Source: {r.source}"
        for r in results[:15]
    ) or "(No results)"

    prompt = f"""You are finding a competitor's product equivalent to a reference product.

Reference product:
- Model number: {model_number}
- Description: {description}

Competitor: {competitor_name}

Search query used: "{keyword}"

Google search results:
{results_text}

Identify results that appear to be the competitor's equivalent or closely related product. For each match provide:
1. title (exact as shown)
2. url (exact link)
3. confidence 0-100 (how well it matches the expected product)
4. brief reasoning

Prefer: competitor's official site, product pages, spec sheets. Avoid: distributors unless no official page, irrelevant products.
If no good match, return empty array.

Return ONLY a valid JSON array. Example:
[
  {{
    "title": "Anchor Shackle - 60k lb | AS50BNK - Hubbell",
    "url": "https://www.hubbell.com/.../anchor-shackle-60k-lb/p/145981",
    "confidence": 95,
    "reasoning": "Exact model match, official Hubbell product page"
  }}
]

Return ONLY valid JSON, no other text."""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        text = response.choices[0].message.content.strip()
        if "```" in text:
            m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
            text = m.group(1).strip() if m else text
        return json.loads(text)
    except (json.JSONDecodeError, AttributeError) as e:
        print(f"Warning: Could not parse evaluation for '{keyword}': {e}")
        return []


def pick_best_result(
    client: OpenAI,
    model_number: str,
    description: str,
    competitor_name: str,
    all_matches: list[dict],
) -> dict | None:
    """
    GPT Pass 3: Pick the single best result from all candidates.
    """
    if not all_matches:
        return None

    # Deduplicate by URL
    seen = set()
    unique = []
    for m in all_matches:
        url = m.get("url", "")
        if url and url not in seen:
            seen.add(url)
            unique.append(m)

    if len(unique) == 1:
        return unique[0]

    match_list = json.dumps(unique[:20], indent=2)
    prompt = f"""Reference product: {model_number} - {description}
Competitor: {competitor_name}

Candidate matches from Google:
{match_list}

Pick the SINGLE best match - the competitor's equivalent product. Prefer official product pages.
Return a JSON object with: title, url, confidence, reasoning.
If none are good matches, return {{"url": null, "reasoning": "No suitable match found"}}.
Return ONLY valid JSON object, no other text."""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        text = response.choices[0].message.content.strip()
        if "```" in text:
            m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
            text = m.group(1).strip() if m else text
        out = json.loads(text)
        if out.get("url"):
            return out
        return None
    except (json.JSONDecodeError, AttributeError):
        best = max(unique, key=lambda x: x.get("confidence", 0))
        return best


# --- Main workflow ---


def run_competitor_product_agent(
    model_number: str,
    description: str,
    competitor_name: str,
    verbose: bool = True,
) -> dict:
    """
    Run the full agentic competitor product search.
    """
    if not OPENAI_API_KEY:
        return {"error": "OPENAI_API_KEY not set in environment"}
    if not SERPAPI_KEY:
        return {"error": "SERPAPI_KEY not set in environment"}

    client = OpenAI(api_key=OPENAI_API_KEY)
    all_matches: list[dict] = []

    if verbose:
        print("=" * 70)
        print("Competitor Product Agent")
        print("=" * 70)
        print(f"\nModel: {model_number}")
        print(f"Description: {description}")
        print(f"Competitor: {competitor_name}\n")

    # Pass 1: Extract keywords
    if verbose:
        print("[Pass 1] Extracting search keywords via GPT...")
    keywords = extract_search_keywords(client, model_number, description, competitor_name)
    if verbose:
        for kw in keywords:
            print(f"  - {kw.get('keyword', '')} (confidence: {kw.get('confidence', 0)})")
        print()

    # Pass 2: Search Google for each keyword
    for kw_obj in keywords:
        keyword = kw_obj.get("keyword", "")
        if not keyword:
            continue

        if verbose:
            print(f"[Pass 2] Searching Google via SerpAPI: {keyword}")

        results = search_google(keyword)

        if not results:
            if verbose:
                print(f"  No results for '{keyword}'")
            continue

        if verbose:
            print(f"  Found {len(results)} results")

        # Pass 3: Evaluate with GPT
        matches = evaluate_search_results(
            client, model_number, description, competitor_name, keyword, results
        )
        all_matches.extend(matches)

        if verbose and matches:
            for m in matches[:2]:
                print(f"    -> {m.get('title', '')[:50]}... ({m.get('confidence', 0)}%)")

    # Pass 4: Pick best result
    if verbose:
        print("\n[Pass 3] Picking best match...")

    best = pick_best_result(client, model_number, description, competitor_name, all_matches)

    result = {
        "model_number": model_number,
        "description": description,
        "competitor": competitor_name,
        "keywords_searched": [k.get("keyword") for k in keywords],
        "total_candidates": len(all_matches),
        "best_match": best,
        "all_matches": all_matches[:10],
    }

    if verbose:
        print("\n" + "=" * 70)
        print("RESULT")
        print("=" * 70)
        if best and best.get("url"):
            print(f"\nBest match: {best.get('title', 'N/A')}")
            print(f"URL: {best.get('url', '')}")
            print(f"Confidence: {best.get('confidence', 0)}%")
            print(f"Reasoning: {best.get('reasoning', '')}")
        else:
            print("\nNo suitable match found.")

    return result


def main():
    if len(sys.argv) >= 4:
        model_number = sys.argv[1]
        competitor_name = sys.argv[-1]  # Last arg is competitor
        description = " ".join(sys.argv[2:-1])  # Everything between is description
    else:
        print("Usage: python competitor_product_agent.py <model_number> <description> <competitor_name>")
        print("Example: python competitor_product_agent.py AS50BNK '60k lb anchor shackle' Hubbell")
        model_number = input("Model number: ").strip()
        description = input("Product description: ").strip()
        competitor_name = input("Competitor name: ").strip()

    if not all([model_number, description, competitor_name]):
        print("Error: model number, description, and competitor name are required.")
        sys.exit(1)

    result = run_competitor_product_agent(model_number, description, competitor_name)

    if "error" in result:
        print(f"Error: {result['error']}")
        sys.exit(1)


if __name__ == "__main__":
    main()
