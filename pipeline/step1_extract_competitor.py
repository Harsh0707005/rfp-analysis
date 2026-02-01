"""
Step 1: Extract competitor product info via Google search + page scraping.
"""

import json
import os
import sys
from typing import Optional

from dotenv import load_dotenv
from openai import OpenAI
from serpapi import GoogleSearch

# Add parent to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from taxonomy import ProductFamily, validate_family, get_family_list, get_family_definitions_for_prompt
from models import Product, Constraint
from utils import fetch_webpage, clean_json_response

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
SERPAPI_KEY = os.getenv("SERPAPI_KEY") or os.getenv("SERP_API_KEY")
if not SERPAPI_KEY:
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        from search import SERPAPI_KEY as _SK
        SERPAPI_KEY = _SK
    except ImportError:
        pass


def search_google_for_competitor(
    model_number: str,
    description: str,
    competitor_name: str,
) -> Optional[str]:
    """
    Search Google for competitor product.
    Returns the best URL (official product page preferred).
    """
    if not SERPAPI_KEY:
        print("Error: SERPAPI_KEY not configured")
        return None
    
    # Build focused query
    query = f"{competitor_name} {model_number}"
    if description:
        # Add key terms from description
        query += f" {description[:50]}"
    
    params = {
        "engine": "google",
        "q": query,
        "location": "Austin, Texas, United States",
        "gl": "us",
        "hl": "en",
        "api_key": SERPAPI_KEY,
    }
    
    try:
        search = GoogleSearch(params)
        results = search.get_dict()
    except Exception as e:
        print(f"SerpAPI error: {e}")
        return None
    
    if "error" in results:
        print(f"SerpAPI error: {results['error']}")
        return None
    
    organic = results.get("organic_results", [])
    if not organic:
        return None
    
    # Prefer official competitor website
    competitor_domain = competitor_name.lower().replace(" ", "")
    for r in organic[:5]:
        link = r.get("link", "")
        if competitor_domain in link.lower():
            return link
    
    # Fallback to first result
    return organic[0].get("link")


def extract_product_from_webpage(
    client: OpenAI,
    url: str,
    model_number: str,
    description: str,
    competitor_name: str,
) -> Optional[Product]:
    """
    Fetch webpage and extract structured product data via GPT.
    """
    print(f"  Fetching content from: {url}")
    content = fetch_webpage(url)

    if not content or len(content) < 100:
        print("  Warning: Could not fetch sufficient content")
        return None
    
    family_list = get_family_list()
    
    prompt = f"""You are extracting structured product data from a competitor's product webpage.

IMPORTANT: The user provided a model number ({model_number}) and description ({description}), but you must extract the ACTUAL product name as it appears on this specific webpage.

Webpage content:
{content}

Extract the following information and return as JSON:

1. product_name (CRITICAL): 
   - Look for the product title, heading, or name displayed prominently on the page
   - This should be the EXACT name from the webpage (e.g., "YOKE Plate, 50K", "Anchor Shackle - 60k lb")
   - DO NOT just use the model number
   - DO NOT combine company name + model number
   - Find the actual product name/title from the page content

2. product_family: Choose EXACTLY ONE. Use these MUTUALLY EXCLUSIVE definitions (no overlap):
{get_family_definitions_for_prompt()}
   
3. subtype: Free-text product subtype (optional, e.g., "shackle", "dead-end", "plate")

4. description: Product description if present on the page (optional). A brief summary of what the product is/does. Skip if not found.

5. constraints: Dictionary of technical specifications found in the text.
   ONLY include values explicitly stated. Do not infer.
   
   Examples of constraints:
   - load: {{"value": 50, "unit": "kN"}} or {{"value": 50000, "unit": "lbs"}}
   - voltage: {{"value": 69, "unit": "kV"}}
   - conductor_size_range: {{"min": "0.5", "max": "0.75", "unit": "inch"}}
   - length: {{"value": 60, "unit": "ft"}}
   - breaking_strength: {{"value": 15000, "unit": "lbs"}}

Return format:
{{
  "product_name": "<exact name from webpage>",
  "product_family": "<value_from_list>",
  "subtype": "<optional_free_text>",
  "description": "<optional product description from page>",
  "constraints": {{
    "constraint_name": {{"value": <number_or_string>, "unit": "<optional>"}}
  }}
}}

If product family cannot be determined, use "unknown".
Return ONLY valid JSON."""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        text = clean_json_response(response.choices[0].message.content)
        data = json.loads(text)
    except Exception as e:
        print(f"  Error parsing GPT response: {e}")
        return None
    
    # Validate and coerce family
    family = validate_family(data.get("product_family", ""))
    
    # Build constraints
    constraints_dict = {}
    raw_constraints = data.get("constraints", {})
    for key, val in raw_constraints.items():
        if isinstance(val, dict):
            constraints_dict[key] = Constraint(
                key=key,
                value=val.get("value"),
                unit=val.get("unit"),
            )
    
    # Use product name from page; fallback to model number if not extracted
    page_name = data.get("product_name", "").strip()
    print(f"Page name: {page_name}")
    if not page_name:
        page_name = f"{competitor_name} {model_number}"
        print(f"  Warning: Could not extract product name from page, using: {page_name}")
    else:
        print(f"  Extracted product name from page: {page_name}")
    
    product = Product(
        name=page_name,
        url=url,
        family=family,
        subtype=data.get("subtype"),
        description=data.get("description") or None,
        constraints=constraints_dict,
        raw_content=content[:1000],
        source="competitor",
        company=competitor_name,
        model_number=model_number,
    )
    
    return product


def extract_competitor_product(
    model_number: str,
    description: str,
    competitor_name: str,
    verbose: bool = True,
) -> Optional[Product]:
    """
    Main entry point: Find and extract competitor product.
    """
    if not OPENAI_API_KEY:
        print("Error: OPENAI_API_KEY not set")
        return None
    
    client = OpenAI(api_key=OPENAI_API_KEY)
    
    if verbose:
        print(f"[Step 1] Finding competitor product: {competitor_name} {model_number}")
    
    # Search Google
    url = search_google_for_competitor(model_number, description, competitor_name)
    if not url:
        if verbose:
            print("  No results from Google search")
        return None
    
    if verbose:
        print(f"  Found URL: {url}")
    
    # Extract structured data
    product = extract_product_from_webpage(
        client, url, model_number, description, competitor_name
    )
    
    if product and verbose:
        print(f"  Product name: {product.name}")
        print(f"  Family: {product.family.value}")
        print(f"  Constraints: {list(product.constraints.keys())}")
    
    return product


def main():
    if len(sys.argv) >= 4:
        model_number = sys.argv[1]
        competitor_name = sys.argv[-1]
        description = " ".join(sys.argv[2:-1])
    else:
        model_number = input("Model number: ").strip()
        description = input("Description: ").strip()
        competitor_name = input("Competitor name: ").strip()
    
    product = extract_competitor_product(model_number, description, competitor_name)
    
    if product:
        print("\n" + "=" * 70)
        print("COMPETITOR PRODUCT EXTRACTED")
        print("=" * 70)
        print(json.dumps(product.to_dict(), indent=2))
    else:
        print("Failed to extract competitor product")


if __name__ == "__main__":
    main()
