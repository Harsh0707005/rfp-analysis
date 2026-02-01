"""
Step 3: Deterministic comparator - match competitor with PLP products.
NO GPT here - pure rule-based logic.
"""

import sys
import os
from typing import List, Dict, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from taxonomy import ProductFamily
from models import Product, MatchResult, Constraint


class MatchType:
    """Match type constants."""
    NO_CROSS = "NO_CROSS"
    FAMILY_MATCH_ONLY = "FAMILY_MATCH_ONLY"
    PROBABLE_CROSS = "PROBABLE_CROSS"
    LOW_CONFIDENCE_CROSS = "LOW_CONFIDENCE_CROSS"
    HIGH_CONFIDENCE_CROSS = "HIGH_CONFIDENCE_CROSS"
    EXACT_CROSS = "EXACT_CROSS"


class Confidence:
    """Confidence level constants."""
    EXACT = "EXACT"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    NONE = "NONE"


def calculate_name_similarity(name1: str, name2: str) -> float:
    """
    Calculate similarity between two product names (0.0 to 1.0).
    Uses simple word overlap.
    """
    if not name1 or not name2:
        return 0.0
    
    # Normalize: lowercase, split into words
    words1 = set(name1.lower().split())
    words2 = set(name2.lower().split())
    
    # Remove very short words (noise)
    words1 = {w for w in words1 if len(w) > 2}
    words2 = {w for w in words2 if len(w) > 2}
    
    if not words1 or not words2:
        return 0.0
    
    # Jaccard similarity
    intersection = words1.intersection(words2)
    union = words1.union(words2)
    
    return len(intersection) / len(union) if union else 0.0


def compare_constraint_values(
    comp_constraint: Constraint,
    plp_constraint: Constraint,
) -> Tuple[bool, str]:
    """
    Compare two constraint values.
    Returns (is_match, explanation).
    """
    # Unit conversion would go here in production
    # For now, do simple comparison
    
    comp_val = comp_constraint.value
    plp_val = plp_constraint.value
    comp_unit = comp_constraint.unit
    plp_unit = plp_constraint.unit
    
    # Check if units compatible
    if comp_unit and plp_unit and comp_unit != plp_unit:
        # Could add unit conversion here
        return False, f"Unit mismatch: {comp_unit} vs {plp_unit}"
    
    # Handle range constraints
    if isinstance(comp_val, dict) and "min" in comp_val:
        # Range comparison logic
        # For now, just check overlap
        return True, "Range constraint (simplified comparison)"
    
    # Numeric comparison
    try:
        comp_num = float(comp_val)
        plp_num = float(plp_val)
        
        # Allow 5% tolerance
        tolerance = 0.05
        diff = abs(comp_num - plp_num) / max(comp_num, plp_num)
        
        if diff <= tolerance:
            return True, f"Values match within tolerance: {comp_val} ≈ {plp_val}"
        else:
            return False, f"Values differ: {comp_val} vs {plp_val}"
    except (ValueError, TypeError):
        # String comparison
        if str(comp_val).lower() == str(plp_val).lower():
            return True, f"Exact match: {comp_val}"
        else:
            return False, f"Value mismatch: {comp_val} vs {plp_val}"


def compare_products(
    competitor: Product,
    plp_product: Product,
) -> MatchResult:
    """
    Deterministic comparison of competitor and PLP product.
    
    Logic:
    1. Family mismatch → NO_CROSS
    2. Family match, no comparable constraints → check name similarity
    3. Family + subtype match, constraints differ → PROBABLE_CROSS (MEDIUM)
    4. Family match, some constraints match → LOW_CONFIDENCE_CROSS or HIGH depending on %
    5. Family + all constraints match + name similarity → EXACT_CROSS (EXACT confidence)
    
    Name similarity is used as a tiebreaker/booster.
    """
    # Rule 1: Family must match
    if competitor.family != plp_product.family:
        return MatchResult(
            competitor=competitor,
            plp_product=plp_product,
            match_type=MatchType.NO_CROSS,
            confidence=Confidence.NONE,
            explanation=f"Family mismatch: {competitor.family.value} vs {plp_product.family.value}",
        )
    
    # Calculate name similarity
    name_sim = calculate_name_similarity(competitor.name, plp_product.name)
    
    # Find comparable constraints
    comp_keys = set(competitor.constraints.keys())
    plp_keys = set(plp_product.constraints.keys())
    comparable_keys = comp_keys.intersection(plp_keys)
    
    # Rule 2: No comparable constraints - use name similarity
    if not comparable_keys:
        # Check subtype
        subtype_match = (
            competitor.subtype
            and plp_product.subtype
            and competitor.subtype.lower() in plp_product.subtype.lower()
        )
        
        # Name similarity boost
        if name_sim >= 0.4:
            confidence = Confidence.MEDIUM if name_sim >= 0.6 else Confidence.LOW
            return MatchResult(
                competitor=competitor,
                plp_product=plp_product,
                match_type=MatchType.PROBABLE_CROSS,
                confidence=confidence,
                explanation=f"Family match, name similarity {name_sim:.2f}, no constraints to compare",
            )
        elif subtype_match:
            return MatchResult(
                competitor=competitor,
                plp_product=plp_product,
                match_type=MatchType.PROBABLE_CROSS,
                confidence=Confidence.MEDIUM,
                explanation=f"Family and subtype match, no constraints to compare",
            )
        else:
            return MatchResult(
                competitor=competitor,
                plp_product=plp_product,
                match_type=MatchType.FAMILY_MATCH_ONLY,
                confidence=Confidence.LOW,
                explanation=f"Same family ({competitor.family.value}), no comparable constraints, name similarity {name_sim:.2f}",
            )
    
    # Rule 3: Compare constraints
    constraint_matches = {}
    explanations = []
    
    for key in comparable_keys:
        comp_c = competitor.constraints[key]
        plp_c = plp_product.constraints[key]
        
        is_match, explanation = compare_constraint_values(comp_c, plp_c)
        constraint_matches[key] = is_match
        explanations.append(f"{key}: {explanation}")
    
    # Calculate match percentage
    num_matched = sum(constraint_matches.values())
    num_total = len(constraint_matches)
    match_pct = num_matched / num_total if num_total > 0 else 0
    
    # Determine match type and confidence (with name similarity boost)
    if match_pct == 1.0:
        # All constraints match
        if name_sim >= 0.5:
            match_type = MatchType.EXACT_CROSS
            confidence = Confidence.EXACT
            summary = f"All constraints match, name similarity {name_sim:.2f}"
        else:
            match_type = MatchType.HIGH_CONFIDENCE_CROSS
            confidence = Confidence.HIGH
            summary = f"All constraints match, name similarity {name_sim:.2f}"
    elif match_pct >= 0.75:
        # Most constraints match
        if name_sim >= 0.5:
            confidence = Confidence.HIGH
        else:
            confidence = Confidence.MEDIUM
        match_type = MatchType.HIGH_CONFIDENCE_CROSS
        summary = f"{num_matched}/{num_total} constraints match, name similarity {name_sim:.2f}"
    elif match_pct >= 0.5:
        # Some constraints match
        match_type = MatchType.LOW_CONFIDENCE_CROSS
        confidence = Confidence.MEDIUM if name_sim >= 0.4 else Confidence.LOW
        summary = f"{num_matched}/{num_total} constraints match, name similarity {name_sim:.2f}"
    else:
        # Few constraints match
        match_type = MatchType.PROBABLE_CROSS
        confidence = Confidence.LOW
        summary = f"Only {num_matched}/{num_total} constraints match, name similarity {name_sim:.2f}"
    
    explanation = f"{summary}. " + "; ".join(explanations[:3])
    
    return MatchResult(
        competitor=competitor,
        plp_product=plp_product,
        match_type=match_type,
        confidence=confidence,
        constraint_matches=constraint_matches,
        explanation=explanation,
    )


def find_best_matches(
    competitor: Product,
    plp_products: List[Product],
    top_n: int = 5,
) -> List[MatchResult]:
    """
    Compare competitor with all PLP products and return best matches.
    Sorted by confidence, then by name similarity.
    """
    results = []
    
    for plp_product in plp_products:
        result = compare_products(competitor, plp_product)
        
        # Filter out NO_CROSS
        if result.match_type != MatchType.NO_CROSS:
            results.append(result)
    
    # Sort by confidence and match type
    confidence_order = {
        Confidence.EXACT: 4,
        Confidence.HIGH: 3,
        Confidence.MEDIUM: 2,
        Confidence.LOW: 1,
        Confidence.NONE: 0,
    }
    
    # Sort by confidence, then by name similarity (extracted from explanation)
    def sort_key(r: MatchResult) -> tuple:
        conf_score = confidence_order.get(r.confidence, 0)
        name_sim = calculate_name_similarity(r.competitor.name, r.plp_product.name)
        return (conf_score, name_sim)
    
    results.sort(key=sort_key, reverse=True)
    
    return results[:top_n]


def main():
    """Test the comparator with mock data."""
    from models import Constraint
    
    # Mock competitor product
    competitor = Product(
        name="Hubbell AS50BNK",
        url="https://hubbell.com/...",
        family=ProductFamily.ANCHORING_HARDWARE,
        subtype="shackle",
        constraints={
            "load": Constraint(key="load", value=50, unit="kN"),
            "opening_size": Constraint(key="opening_size", value=0.875, unit="inch"),
        },
        source="competitor",
    )
    
    # Mock PLP products
    plp_products = [
        Product(
            name="PLP Anchor Shackle 50kN",
            url="https://plp.com/...",
            family=ProductFamily.ANCHORING_HARDWARE,
            subtype="anchor shackle",
            constraints={
                "load": Constraint(key="load", value=50, unit="kN"),
                "opening_size": Constraint(key="opening_size", value=0.875, unit="inch"),
            },
            source="plp",
        ),
        Product(
            name="PLP Anchor Shackle 60kN",
            url="https://plp.com/...",
            family=ProductFamily.ANCHORING_HARDWARE,
            subtype="anchor shackle",
            constraints={
                "load": Constraint(key="load", value=60, unit="kN"),
            },
            source="plp",
        ),
    ]
    
    results = find_best_matches(competitor, plp_products)
    
    print("=" * 70)
    print("MATCH RESULTS")
    print("=" * 70)
    
    for i, r in enumerate(results, 1):
        print(f"\n{i}. {r.plp_product.name}")
        print(f"   Match Type: {r.match_type}")
        print(f"   Confidence: {r.confidence}")
        print(f"   Explanation: {r.explanation}")


if __name__ == "__main__":
    main()
