"""
Step 4: Enrich matches with PLP catalog number from documentation PDFs.
When family matches, fetch PDF from documentation_links, extract content,
send to GPT with competitor data to find matching catalog/model number.
"""

import json
import os
import re
import sys
from typing import List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from openai import OpenAI
from dotenv import load_dotenv

from models import MatchResult, Product
from extract_pdf_content import extract_pdf_content_from_url
from utils import clean_json_response

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")


def _is_likely_pdf(url: str) -> bool:
    """Check if URL is likely a PDF (by extension or common patterns)."""
    url_lower = url.lower().strip()
    if url_lower.endswith(".pdf"):
        return True
    # CDN links like cdn.bfldr.com often serve PDFs without extension
    if "cdn." in url_lower or "bfldr" in url_lower or "plp.com" in url_lower:
        return True
    return False


def extract_matching_catalog_from_pdf(
    client: OpenAI,
    competitor: Product,
    plp_product: Product,
    pdf_content: str,
) -> Optional[str]:
    """
    Send PDF content + competitor data to GPT, ask for PLP catalog/model number
    that matches the competitor.
    """
    competitor_constraints = "\n".join(
        f"  - {k}: {c.value} {c.unit or ''}".strip()
        for k, c in competitor.constraints.items()
    )
    
    prompt = f"""You are matching a competitor product to a PLP product using documentation PDF content.

COMPETITOR PRODUCT:
- Model/Catalog number: {competitor.model_number or 'N/A'}
- Name: {competitor.name}
- Constraints:
{competitor_constraints or '  (none)'}

PLP PRODUCT:
- Name: {plp_product.name}
- URL: {plp_product.url}

PLP DOCUMENTATION PDF CONTENT:
{pdf_content[:15000]}

From the PDF content, find the PLP catalog number or model number that best matches the competitor product.
Look for: catalog number, part number, model number, item number in the PDF.
Return the exact catalog/model number as shown in the PDF (e.g. "AS50BNK", "100CL1DF").
If multiple models are listed, pick the one that matches the competitor constraints best.
If no clear match found, return null.

Return JSON: {{"catalog_number": "<value or null>"}}
Return ONLY valid JSON."""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        text = clean_json_response(response.choices[0].message.content)
        data = json.loads(text)
        cn = data.get("catalog_number")
        return str(cn).strip() if cn else None
    except Exception as e:
        print(f"    GPT catalog extraction error: {e}")
        return None


def enrich_matches_with_catalog_numbers(
    competitor: Product,
    matches: List[MatchResult],
    verbose: bool = True,
) -> List[MatchResult]:
    """
    For each match (family already same), fetch documentation PDFs,
    extract content, use GPT to find matching catalog number.
    Returns matches with plp_catalog_number populated where found.
    """
    if not OPENAI_API_KEY or not matches:
        return matches
    
    client = OpenAI(api_key=OPENAI_API_KEY)
    enriched: List[MatchResult] = []
    
    if verbose:
        print("[Step 4] Enriching matches with catalog numbers from documentation PDFs...")
    
    for i, match in enumerate(matches):
        plp = match.plp_product
        doc_links = plp.documentation_links or []
        
        # Filter to likely PDF links
        pdf_links = [u for u in doc_links if _is_likely_pdf(u)]
        if not pdf_links:
            pdf_links = doc_links  # Try all if none look like PDF
        
        catalog_number = None
        for url in pdf_links[:3]:  # Limit to first 3 links
            if verbose:
                print(f"  Fetching PDF for {plp.name}: {url[:60]}...")
            try:
                content = extract_pdf_content_from_url(url)
                if not content or "(PDF extraction error" in content or len(content) < 50:
                    continue
                if verbose:
                    print(f"    Extracted {len(content)} chars, asking GPT for catalog number...")
                catalog_number = extract_matching_catalog_from_pdf(
                    client, competitor, plp, content
                )
                if catalog_number:
                    break
            except Exception as e:
                if verbose:
                    print(f"    Skipped: {e}")
                continue
        
        enriched_match = MatchResult(
            competitor=match.competitor,
            plp_product=match.plp_product,
            match_type=match.match_type,
            confidence=match.confidence,
            constraint_matches=match.constraint_matches,
            explanation=match.explanation,
            plp_catalog_number=catalog_number,
        )
        enriched.append(enriched_match)
        
        if verbose and catalog_number:
            print(f"    -> Catalog number: {catalog_number}")
    
    return enriched
