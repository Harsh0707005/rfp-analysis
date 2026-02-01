"""
Step 2: Search PLP and extract structured data from each result page.
Uses parallel execution for searches and page fetch+extraction.
"""

import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from html import unescape

import requests
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any

from bs4 import BeautifulSoup
from dotenv import load_dotenv
from openai import OpenAI

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from taxonomy import ProductFamily, validate_family, get_family_list, get_family_definitions_for_prompt
from models import Product, Constraint
from utils import fetch_webpage, fetch_webpage_with_html, extract_plp_documentation_links, clean_json_response

load_dotenv()


@dataclass
class ExtractedPlpResult:
    """Result of PLP extraction step with full audit trail."""
    search_results_by_keyword: Dict[str, List[Dict[str, str]]] = field(default_factory=dict)
    products_extracted: List[Product] = field(default_factory=list)
    extraction_failures: List[Dict[str, Any]] = field(default_factory=list)


OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PLP_BASE_URL = "https://www.plp.com"
PLP_SEARCH_URL = "https://www.plp.com/index.php?option=com_eshop&view=search&format=raw&layout=ajax"


def search_plp_raw(keyword: str, timeout: int = 15) -> List[tuple[str, str]]:
    """
    Search PLP and return list of (product_name, url) tuples.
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
    
    try:
        r = requests.post(
            PLP_SEARCH_URL,
            data={"keyword": keyword},
            headers=headers,
            timeout=timeout,
        )
        r.raise_for_status()
        html = r.text
    except Exception as e:
        print(f"  Error searching PLP: {e}")
        return []
    
    if "no available products" in html.lower():
        return []
    
    soup = BeautifulSoup(html, "html.parser")
    products = []
    
    for li in soup.find_all("li"):
        if "no available products" in (li.get_text() or "").lower():
            continue
        
        link = li.find("a", href=True)
        if not link:
            continue
        
        href = link.get("href", "")
        if not href or href.startswith("#") or "javascript" in href:
            continue
        
        if href.startswith("/"):
            url = f"{PLP_BASE_URL}{href}"
        else:
            url = href
        
        name = link.get_text(strip=True) or ""
        if not name:
            img = link.find("img", alt=True)
            if img:
                name = img.get("alt", "")
        
        name = unescape(name)
        name = re.sub(r"<[^>]+>", "", name).strip()
        
        if name:
            products.append((name, url))
    
    return products


def extract_product_from_plp_page(
    client: OpenAI,
    name: str,
    url: str,
    competitor_constraint_keys: Optional[List[str]] = None,
) -> Optional[Product]:
    """
    Fetch PLP product page and extract structured data.
    If competitor_constraint_keys is provided, only extract constraints for those keys
    (to enable meaningful comparison with competitor).
    Also extracts documentation_links from joomla-tab-element name="Documentation".
    """
    content, html = fetch_webpage_with_html(url)
    documentation_links = extract_plp_documentation_links(html, page_url=url)
    
    if not content or len(content) < 100:
        return None
    
    family_list = get_family_list()
    
    constraint_instruction = (
        "Extract ONLY constraints that match these keys from the competitor:\n"
        f"   {competitor_constraint_keys}\n"
        "   Only include keys from the list above. Use the exact key names.\n"
        "   Map equivalent PLP terms to competitor keys (e.g., breaking_strength, rated_load -> load).\n"
        "   Skip any key not found on the page.\n"
        "   Format: {\"key\": {\"value\": <val>, \"unit\": \"<unit>\"}}"
        if competitor_constraint_keys
        else "Technical specifications explicitly stated. Common: load, breaking_strength, rated_load, voltage, conductor_size_range, length, opening_size, material, finish. Format: {\"constraint_name\": {\"value\": <val>, \"unit\": \"<unit>\"}}"
    )
    
    prompt = f"""You are extracting structured product data from a PLP (Performed Line Products) product page.

Product name: {name}

Webpage content:
{content}

Extract the following and return as JSON:
1. product_family: Choose EXACTLY ONE. Use these MUTUALLY EXCLUSIVE definitions (no overlap):
{get_family_definitions_for_prompt()}
   
2. subtype: Free-text subtype (optional)

3. description: Product description if present on the page (optional). A brief summary of what the product is/does. Skip if not found.

4. constraints: {constraint_instruction}

Return format:
{{
  "product_family": "<value>",
  "subtype": "<optional>",
  "description": "<optional product description from page>",
  "constraints": {{}}
}}

Extract ONLY what is explicitly stated. Return ONLY valid JSON."""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        text = clean_json_response(response.choices[0].message.content)
        data = json.loads(text)
    except Exception as e:
        print(f"    Error extracting from {name}: {e}")
        return None
    
    family = validate_family(data.get("product_family", ""))
    
    constraints_dict = {}
    allowed_keys = set(competitor_constraint_keys) if competitor_constraint_keys else None
    for key, val in data.get("constraints", {}).items():
        if isinstance(val, dict) and (allowed_keys is None or key in allowed_keys):
            constraints_dict[key] = Constraint(
                key=key,
                value=val.get("value"),
                unit=val.get("unit"),
            )
    
    return Product(
        name=name,
        url=url,
        family=family,
        subtype=data.get("subtype"),
        description=data.get("description") or None,
        constraints=constraints_dict,
        raw_content=content[:1000],
        source="plp",
        documentation_links=documentation_links,
    )


def generate_keywords_with_gpt(
    client: OpenAI,
    description: str,
    competitor_product_name: Optional[str] = None,
) -> list[str]:
    """
    Use GPT to generate search keywords from description and competitor product name.
    """
    context = f"User description: {description}"
    if competitor_product_name:
        context += f"\nCompetitor product name: {competitor_product_name}"
    
    prompt = f"""You are generating search keywords to find matching products on PLP (Performed Line Products).

{context}

Generate 8-12 search keywords that would find relevant products. Include:
- Full phrases from the descriptions
- Product type keywords (e.g., "shackle", "dead-end", "yoke plate")
- Technical terms (e.g., "50K", "anchor", "guy wire")
- Model numbers or part numbers if mentioned
- Short phrases and single words
- Alternative names or synonyms

Return a JSON array of keywords, ordered by relevance (most specific first):
["keyword1", "keyword2", ...]

Return ONLY valid JSON array."""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
        )
        text = clean_json_response(response.choices[0].message.content)
        keywords = json.loads(text)
        if isinstance(keywords, list):
            return [str(k).strip() for k in keywords if k and str(k).strip()]
        return []
    except Exception as e:
        print(f"  Warning: GPT keyword generation failed: {e}")
        # Fallback to simple keyword extraction
        return _keywords_from_text_fallback(description, competitor_product_name)


def _keywords_from_text_fallback(description: str, competitor_name: Optional[str] = None) -> list[str]:
    """Fallback keyword generation if GPT fails."""
    keywords = []
    if description:
        words = description.split()
        keywords.append(description.strip())
        if len(words) >= 2:
            keywords.append(" ".join(words[:2]))
        for word in words:
            if len(word) > 3:
                keywords.append(word)
    if competitor_name:
        words = competitor_name.split()
        keywords.append(competitor_name.strip())
        if len(words) >= 2:
            keywords.append(" ".join(words[:2]))
        for word in words:
            if len(word) > 3:
                keywords.append(word)
    return list(dict.fromkeys(keywords))[:10]


def _keywords_from_text(text: str, max_keywords: int = 5) -> list[str]:
    """Generate search keywords from a text string."""
    if not text or not text.strip():
        return []
    words = text.split()
    keywords = [text.strip()]
    if len(words) >= 2:
        keywords.append(" ".join(words[:2]))
    for word in words:
        if len(word) > 3:
            keywords.append(word)
    return list(dict.fromkeys(keywords))[:max_keywords]


# Concurrency limits (to avoid rate limits and overwhelming servers)
MAX_SEARCH_WORKERS = 8
MAX_EXTRACT_WORKERS = 6


def _extract_single_product(args: tuple) -> tuple[Optional[Product], str, str, Optional[str]]:
    """Worker for parallel extraction. Returns (product, name, url, error)."""
    client, name, url, competitor_constraint_keys = args
    try:
        product = extract_product_from_plp_page(
            client, name, url, competitor_constraint_keys=competitor_constraint_keys
        )
        return (product, name, url, None)
    except Exception as e:
        return (None, name, url, str(e))


def extract_plp_products(
    description: str,
    competitor_product_name: Optional[str] = None,
    competitor_constraint_keys: Optional[List[str]] = None,
    verbose: bool = True,
) -> ExtractedPlpResult:
    """
    Search PLP with GPT-generated keywords and extract structured data from ALL results.
    Uses parallel execution:
    - PLP searches run in parallel across keywords
    - Page fetch + GPT extraction run in parallel across products
    """
    result = ExtractedPlpResult()
    
    if not OPENAI_API_KEY:
        print("Error: OPENAI_API_KEY not set")
        return result
    
    client = OpenAI(api_key=OPENAI_API_KEY)
    
    # Generate keywords using GPT
    if verbose:
        print(f"[Step 2] Generating search keywords via GPT...")
        print(f"  User description: {description}")
        if competitor_product_name:
            print(f"  Competitor product name: {competitor_product_name}")
    
    keywords = generate_keywords_with_gpt(client, description, competitor_product_name)
    
    if verbose:
        print(f"  Generated {len(keywords)} keywords: {keywords[:5]}{'...' if len(keywords) > 5 else ''}")
    
    # Parallel PLP searches
    if verbose:
        print(f"  Searching PLP (parallel, {min(MAX_SEARCH_WORKERS, len(keywords))} workers)...")
    
    with ThreadPoolExecutor(max_workers=min(MAX_SEARCH_WORKERS, len(keywords) or 1)) as executor:
        search_futures = {executor.submit(search_plp_raw, kw): kw for kw in keywords}
        
        # Collect all results by keyword
        all_items: list[tuple[str, str]] = []
        for future in as_completed(search_futures):
            keyword = search_futures[future]
            try:
                raw_results = future.result()
                result.search_results_by_keyword[keyword] = [
                    {"name": name, "url": url} for name, url in raw_results
                ]
                all_items.extend(raw_results)
            except Exception as e:
                if verbose:
                    print(f"    Search failed for '{keyword}': {e}")
                result.search_results_by_keyword[keyword] = []
    
    # Deduplicate by URL, preserving order
    seen_urls: set[str] = set()
    unique_items: list[tuple[str, str]] = []
    for name, url in all_items:
        if url not in seen_urls:
            seen_urls.add(url)
            unique_items.append((name, url))
    
    if verbose:
        total_search = sum(len(v) for v in result.search_results_by_keyword.values())
        print(f"  Search complete: {total_search} results, {len(unique_items)} unique URLs")
    
    if not unique_items:
        if verbose:
            print(f"  No products to extract")
        return result
    
    # Parallel fetch + extract
    if verbose:
        print(f"  Extracting from pages (parallel, {MAX_EXTRACT_WORKERS} workers)...")
        if competitor_constraint_keys:
            print(f"  Constraint keys from competitor: {competitor_constraint_keys}")
    
    extract_args = [
        (client, name, url, competitor_constraint_keys)
        for name, url in unique_items
    ]
    
    with ThreadPoolExecutor(max_workers=MAX_EXTRACT_WORKERS) as executor:
        future_to_item = {
            executor.submit(_extract_single_product, arg): (arg[1], arg[2])
            for arg in extract_args
        }
        completed = 0
        
        for future in as_completed(future_to_item):
            name, url = future_to_item[future]
            completed += 1
            if verbose and completed % 5 == 0:
                print(f"    Extracted {completed}/{len(unique_items)}...")
            
            try:
                product, name, url, error = future.result()
                if product:
                    result.products_extracted.append(product)
                else:
                    result.extraction_failures.append({
                        "name": name, "url": url,
                        "reason": error or "extraction_failed",
                    })
            except Exception as e:
                result.extraction_failures.append({"name": name, "url": url, "reason": str(e)})
    
    if verbose:
        print(f"  Done: {len(result.products_extracted)} extracted, {len(result.extraction_failures)} failures")
    
    return result


def main():
    description = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else input("Description: ").strip()
    
    result = extract_plp_products(description)
    
    print("\n" + "=" * 70)
    print("PLP SEARCH RESULTS (by keyword)")
    print("=" * 70)
    for kw, items in result.search_results_by_keyword.items():
        print(f"\nKeyword: {kw} -> {len(items)} results")
        for item in items:
            print(f"  - {item['name']}: {item['url']}")
    
    print("\n" + "=" * 70)
    print("PLP PRODUCTS WITH STRUCTURED EXTRACTION")
    print("=" * 70)
    
    for p in result.products_extracted:
        print(f"\n{p.name}")
        print(f"  Family: {p.family.value}")
        print(f"  Constraints: {list(p.constraints.keys())}")
        print(f"  URL: {p.url}")


if __name__ == "__main__":
    main()
