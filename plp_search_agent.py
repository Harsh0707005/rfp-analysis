#!/usr/bin/env python3
"""
PLP Search Agent - Agentic product search on Performed Line Products (PLP).

Workflow:
1. Take product description
2. GPT: Extract search keywords with confidence scores
3. Search PLP for each keyword
4. GPT: Evaluate results against description, pick matches with confidence
5. Output: matches, product URLs, confidence scores
"""

import os
import re
import sys
import json
from dataclasses import dataclass, field
from typing import Optional
from html import unescape

import requests
from bs4 import BeautifulSoup

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PLP_BASE_URL = "https://www.plp.com"
PLP_SEARCH_URL = "https://www.plp.com/index.php?option=com_eshop&view=search&format=raw&layout=ajax"


# --- PLP Search API ---


@dataclass
class PLPProduct:
    """A product from PLP search results."""

    name: str
    url: str
    raw_html: str = ""


def search_plp(keyword: str, timeout: int = 15) -> list[PLPProduct]:
    """
    Search PLP using the same API as the website.
    Returns list of products or empty list if no results.
    Uses requests for automatic gzip/deflate decompression.
    """
    headers = {
        "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15",
        "X-Requested-With": "XMLHttpRequest",
        "Origin": PLP_BASE_URL,
        "Referer": f"{PLP_BASE_URL}/index.php",
        "Accept": "*/*",
    }
    
    r = requests.post(PLP_SEARCH_URL, data={"keyword": keyword}, headers=headers, timeout=timeout)
    r.raise_for_status()
    html = r.text

    # No results
    if "no available products" in html.lower():
        return []

    soup = BeautifulSoup(html, "html.parser")
    products: list[PLPProduct] = []

    for li in soup.find_all("li"):
        # Skip the "no available products" li
        if "no available products" in (li.get_text() or "").lower():
            continue

        # Product structure: li > a[href] + div > a[href]
        link = li.find("a", href=True)
        if not link:
            continue

        href = link.get("href", "")
        if not href or href.startswith("#") or "javascript" in href:
            continue

        # Resolve relative URL
        if href.startswith("/"):
            url = f"{PLP_BASE_URL}{href}"
        else:
            url = href

        # Product name from link text or img alt
        name = link.get_text(strip=True) or ""
        if not name:
            img = link.find("img", alt=True)
            if img:
                name = img.get("alt", "")

        # Clean HTML entities from name
        name = unescape(name)
        # Remove superscript tags etc.
        name = re.sub(r"<[^>]+>", "", name).strip()

        if name:
            products.append(PLPProduct(name=name, url=url, raw_html=str(li)[:500]))

    return products


# --- GPT Agentic Workflow ---


def extract_search_keywords(client: OpenAI, description: str) -> list[dict]:
    """
    GPT Pass 1: Extract search keywords from product description.
    Returns list of {keyword, confidence} dicts.
    """
    prompt = f"""You are helping to find products on PLP (Performed Line Products) - a company that sells utility and power line hardware, guy wire systems, insulators, dead-ends, suspension hardware, conductor hardware, and related electrical distribution products.

Given this product description, generate search keywords that would best find matching products on PLP's product catalog.

Product description:
{description}

Return a JSON array of search terms, each with a confidence score (0-100) indicating how likely that term is to find a matching product. Include:
- Model numbers, catalog numbers, or part numbers if mentioned
- Product type names (e.g., "clevis", "shackle", "dead-end", "insulator")
- Brand names if relevant (e.g., Hubbell, GUY-GRIP, INSULIGN)
- Alternative spellings or abbreviations
- Order by confidence descending

Example format:
[
  {{"keyword": "AS50BNK", "confidence": 95}},
  {{"keyword": "anchor shackle", "confidence": 85}},
  {{"keyword": "Hubbell shackle", "confidence": 70}}
]

Return ONLY valid JSON, no other text."""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
        )
        text = response.choices[0].message.content.strip()
        # Extract JSON from response (handle markdown code blocks)
        if "```" in text:
            text = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
            text = text.group(1).strip() if text else text
        return json.loads(text)
    except (json.JSONDecodeError, AttributeError) as e:
        print(f"Warning: Could not parse keywords: {e}")
        return [{"keyword": description.split()[0] if description else "product", "confidence": 50}]


def evaluate_search_results(
    client: OpenAI,
    description: str,
    keyword: str,
    products: list[PLPProduct],
) -> list[dict]:
    """
    GPT Pass 2: Evaluate search results for a keyword against the original description.
    Returns list of {product_name, url, confidence, reasoning} for matches.
    """
    product_list = "\n".join(
        f"- {p.name} | {p.url}" for p in products[:20]  # Limit to avoid token overflow
    )

    prompt = f"""You are evaluating PLP (Performed Line Products) search results to find products matching a user's description.

Original product description:
{description}

Search keyword used: "{keyword}"

Search results from PLP:
{product_list if product_list else "(No products returned)"}

For each product that could match the description, provide:
1. Product name (exact as shown)
2. URL (exact as shown)
3. Confidence score 0-100 (how well it matches the description)
4. Brief reasoning

If no products match, return an empty array.
Return ONLY a valid JSON array. Example:
[
  {{
    "product_name": "Thimble Clevis",
    "url": "https://www.plp.com/energy/distribution/conductor-dead-ends/thimble-clevis",
    "confidence": 92,
    "reasoning": "Direct match for clevis product type"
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
            text = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
            text = text.group(1).strip() if text else text
        return json.loads(text)
    except (json.JSONDecodeError, AttributeError) as e:
        print(f"Warning: Could not parse evaluation for '{keyword}': {e}")
        return []


def finalize_results(
    client: OpenAI,
    description: str,
    all_matches: list[dict],
) -> list[dict]:
    """
    GPT Pass 3 (optional): Deduplicate and rank all matches across keywords.
    """
    if not all_matches:
        return []

    # Deduplicate by URL
    seen = set()
    unique = []
    for m in all_matches:
        url = m.get("url", "")
        if url and url not in seen:
            seen.add(url)
            unique.append(m)

    # If we have many, ask GPT to pick best
    if len(unique) > 10:
        unique = sorted(unique, key=lambda x: x.get("confidence", 0), reverse=True)[:15]

    match_list = json.dumps(unique, indent=2)
    prompt = f"""Given this product description and candidate matches from PLP search:

Description: {description}

Candidates:
{match_list}

Return a JSON array of the best matches only (remove duplicates, low confidence, or irrelevant).
Keep: product_name, url, confidence, reasoning.
Sort by confidence descending.
Return ONLY valid JSON array."""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        text = response.choices[0].message.content.strip()
        if "```" in text:
            text = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
            text = text.group(1).strip() if text else text
        return json.loads(text)
    except (json.JSONDecodeError, AttributeError):
        return sorted(unique, key=lambda x: x.get("confidence", 0), reverse=True)


# --- Main workflow ---


def run_plp_search_agent(description: str, verbose: bool = True) -> dict:
    """
    Run the full agentic PLP search workflow.
    """
    if not OPENAI_API_KEY:
        return {"error": "OPENAI_API_KEY not set in environment"}

    client = OpenAI(api_key=OPENAI_API_KEY)
    all_matches: list[dict] = []

    if verbose:
        print("=" * 70)
        print("PLP Search Agent")
        print("=" * 70)
        print(f"\nProduct description: {description}\n")

    # Pass 1: Extract keywords
    if verbose:
        print("[Pass 1] Extracting search keywords via GPT...")
    keywords = extract_search_keywords(client, description)
    if verbose:
        for kw in keywords:
            print(f"  - {kw.get('keyword', '')} (confidence: {kw.get('confidence', 0)})")
        print()

    # Pass 2: Search PLP for each keyword
    for kw_obj in keywords:
        keyword = kw_obj.get("keyword", "")
        if not keyword:
            continue

        if verbose:
            print(f"[Pass 2] Searching PLP for: {keyword}")

        products = search_plp(keyword)

        if not products:
            if verbose:
                print(f"  No results for '{keyword}'")
            continue

        if verbose:
            print(f"  Found {len(products)} products")

        # Pass 3: Evaluate results with GPT
        matches = evaluate_search_results(client, description, keyword, products)
        all_matches.extend(matches)

        if verbose and matches:
            for m in matches[:3]:
                print(f"    -> {m.get('product_name', '')} ({m.get('confidence', 0)}%)")

    # Pass 4: Finalize and deduplicate
    if verbose:
        print("\n[Pass 3] Finalizing and ranking matches...")

    final = finalize_results(client, description, all_matches)

    result = {
        "description": description,
        "keywords_searched": [k.get("keyword") for k in keywords],
        "total_candidates": len(all_matches),
        "matches": final,
    }

    if verbose:
        print("\n" + "=" * 70)
        print("RESULTS")
        print("=" * 70)
        if final:
            for i, m in enumerate(final, 1):
                print(f"\n{i}. {m.get('product_name', 'N/A')}")
                print(f"   URL: {m.get('url', '')}")
                print(f"   Confidence: {m.get('confidence', 0)}%")
                print(f"   Reasoning: {m.get('reasoning', '')}")
        else:
            print("\nNo matching products found.")

    return result


def main():
    if len(sys.argv) > 1:
        description = " ".join(sys.argv[1:])
    else:
        description = input("Enter product description: ").strip() or "Thimble clevis for conductor dead-end"

    result = run_plp_search_agent(description)

    if "error" in result:
        print(f"Error: {result['error']}")
        sys.exit(1)


if __name__ == "__main__":
    main()
