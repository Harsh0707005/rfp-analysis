"""
Orchestrator: End-to-end pipeline for competitor cross-reference.

Input: Competitor name, model number, description
Output: Competitor product + best PLP matches with deterministic comparison
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from step1_extract_competitor import extract_competitor_product
from step2_extract_plp import extract_plp_products
from step3_compare import find_matches_with_gpt
from step4_enrich_matches import enrich_matches_with_catalog_numbers


def run_pipeline(
    model_number: str,
    description: str,
    competitor_name: str,
    verbose: bool = True,
) -> dict:
    """
    Run full pipeline:
    1. Extract competitor product
    2. Extract PLP products
    3. Compare and find best matches
    """
    if verbose:
        print("=" * 70)
        print("COMPETITOR CROSS-REFERENCE PIPELINE")
        print("=" * 70)
        print(f"Competitor: {competitor_name}")
        print(f"Model: {model_number}")
        print(f"Description: {description}")
        print("=" * 70)
        print()
    
    # Step 1: Extract competitor product
    competitor = extract_competitor_product(
        model_number, description, competitor_name, verbose=verbose
    )
    
    if not competitor:
        return {
            "error": "Could not extract competitor product",
            "competitor": None,
            "plp_products": [],
            "matches": [],
        }
    
    print()
    
    # Step 2: Extract PLP products (keywords from user description + competitor page product name)
    # Pass competitor's constraint keys so PLP extraction only includes those for comparison
    keys = list(competitor.constraints.keys()) if competitor.constraints else []
    competitor_constraint_keys = keys if keys else None
    plp_result = extract_plp_products(
        description,
        competitor_product_name=competitor.name if competitor else None,
        competitor_constraint_keys=competitor_constraint_keys,
        verbose=verbose,
    )
    plp_products = plp_result.products_extracted
    
    if not plp_products:
        return {
            "competitor": competitor.to_dict(),
            "plp_search_results_by_keyword": plp_result.search_results_by_keyword,
            "plp_products_with_structured_extraction": [],
            "plp_extraction_failures": plp_result.extraction_failures,
            "matches": [],
            "error": "No PLP products with successful extraction",
        }
    
    print()
    
    # Step 3: GPT-based matching (batches of 7 when >10 PLP products)
    if verbose:
        print("[Step 3] GPT matching: sending competitor + PLP structured data...")
    
    matches = find_matches_with_gpt(competitor, plp_products, batch_size=7, verbose=verbose)
    
    if verbose:
        print(f"  Found {len(matches)} potential matches")
    
    # Step 4: Enrich matches with catalog number from documentation PDFs (when family same)
    matches = enrich_matches_with_catalog_numbers(competitor, matches, verbose=verbose)
    
    # Build result with full audit trail
    result = {
        "competitor": competitor.to_dict(),
        # All PLP products received in search results (by keyword)
        "plp_search_results_by_keyword": plp_result.search_results_by_keyword,
        # Every PLP product that had structured JSON extracted successfully
        "plp_products_with_structured_extraction": [p.to_dict() for p in plp_products],
        # Products we tried but failed to extract
        "plp_extraction_failures": plp_result.extraction_failures,
        "matches": [m.to_dict() for m in matches],
        "summary": {
            "total_search_results": sum(len(v) for v in plp_result.search_results_by_keyword.values()),
            "total_extracted": len(plp_products),
            "total_extraction_failures": len(plp_result.extraction_failures),
            "total_matches": len(matches),
            "best_match": matches[0].to_dict() if matches else None,
        },
    }
    
    # Print results
    if verbose:
        print()
        print("=" * 70)
        print("RESULTS")
        print("=" * 70)
        print()
        print("COMPETITOR PRODUCT:")
        print(f"  Name (from page): {competitor.name}")
        if competitor.company:
            print(f"  Company: {competitor.company}")
        if competitor.model_number:
            print(f"  Model number: {competitor.model_number}")
        print(f"  URL: {competitor.url}")
        print(f"  Family: {competitor.family.value}")
        if competitor.subtype:
            print(f"  Subtype: {competitor.subtype}")
        if competitor.constraints:
            print(f"  Constraints:")
            for key, c in competitor.constraints.items():
                unit_str = f" {c.unit}" if c.unit else ""
                print(f"    - {key}: {c.value}{unit_str}")
        print()
        print("=" * 70)
        print("PLP MATCHES:")
        print("=" * 70)
        
        if matches:
            for i, match in enumerate(matches[:5], 1):
                plp = match.plp_product
                print(f"\n{i}. {plp.name}")
                print(f"   URL: {plp.url}")
                print(f"   Match Type: {match.match_type}")
                print(f"   Confidence: {match.confidence}")
                if match.plp_catalog_number:
                    print(f"   PLP Catalog #: {match.plp_catalog_number}")
                print(f"   Family: {plp.family.value}")
                if plp.subtype:
                    print(f"   Subtype: {plp.subtype}")
                if plp.constraints:
                    print(f"   Constraints:")
                    for key, c in plp.constraints.items():
                        unit_str = f" {c.unit}" if c.unit else ""
                        matched = "✓" if match.constraint_matches.get(key) else "✗"
                        print(f"     {matched} {key}: {c.value}{unit_str}")
                print(f"   Explanation: {match.explanation}")
        else:
            print("\nNo matches found.")
    
    return result


def main():
    if len(sys.argv) >= 4:
        model_number = sys.argv[1]
        competitor_name = sys.argv[-1]
        description = " ".join(sys.argv[2:-1])
    else:
        print("Competitor Cross-Reference Pipeline")
        print("=" * 70)
        model_number = input("Model number: ").strip()
        description = input("Description: ").strip()
        competitor_name = input("Competitor name: ").strip()
        print()
    
    if not all([model_number, description, competitor_name]):
        print("Error: All inputs are required")
        sys.exit(1)
    
    result = run_pipeline(model_number, description, competitor_name)
    
    # Optionally save to JSON
    output_file = f"result_{model_number.replace(' ', '_')}.json"
    with open(output_file, "w") as f:
        json.dump(result, f, indent=2)
    
    print()
    print(f"Full results saved to: {output_file}")


if __name__ == "__main__":
    main()
