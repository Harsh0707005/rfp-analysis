"""
Data models for product extraction and comparison.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from taxonomy import ProductFamily


@dataclass
class Constraint:
    """A single product constraint with value and optional unit."""
    key: str
    value: Any
    unit: Optional[str] = None
    
    def to_dict(self) -> dict:
        return {
            "key": self.key,
            "value": self.value,
            "unit": self.unit,
        }


@dataclass
class Product:
    """Structured product representation."""
    name: str
    url: str
    family: ProductFamily
    subtype: Optional[str] = None
    constraints: Dict[str, Constraint] = field(default_factory=dict)
    raw_content: str = ""
    source: str = ""  # "plp" or "competitor"
    description: Optional[str] = None  # Product description from page if present
    company: Optional[str] = None  # For competitor: manufacturer name
    model_number: Optional[str] = None  # For competitor: model/part number
    documentation_links: List[str] = field(default_factory=list)  # PLP: links from Documentation tab
    
    def to_dict(self) -> dict:
        d = {
            "name": self.name,
            "url": self.url,
            "family": self.family.value,
            "subtype": self.subtype,
            "constraints": {k: v.to_dict() for k, v in self.constraints.items()},
            "source": self.source,
        }
        if self.description is not None:
            d["description"] = self.description
        if self.company is not None:
            d["company"] = self.company
        if self.model_number is not None:
            d["model_number"] = self.model_number
        if self.documentation_links:
            d["documentation_links"] = self.documentation_links
        return d


@dataclass
class MatchResult:
    """Result of comparing competitor product with PLP product."""
    competitor: Product
    plp_product: Product
    match_type: str  # NO_CROSS, PROBABLE_CROSS, LOW_CONFIDENCE_CROSS, etc.
    confidence: str  # EXACT, HIGH, MEDIUM, LOW
    constraint_matches: Dict[str, bool] = field(default_factory=dict)
    explanation: str = ""
    plp_catalog_number: Optional[str] = None  # From PDF doc analysis when family matches
    
    def to_dict(self) -> dict:
        plp_dict = self.plp_product.to_dict()
        if self.plp_catalog_number is not None:
            plp_dict["matching_catalog_number"] = self.plp_catalog_number
        d = {
            "competitor": self.competitor.to_dict(),
            "plp_product": plp_dict,
            "match_type": self.match_type,
            "confidence": self.confidence,
            "constraint_matches": self.constraint_matches,
            "explanation": self.explanation,
        }
        if self.plp_catalog_number is not None:
            d["plp_catalog_number"] = self.plp_catalog_number
        return d
