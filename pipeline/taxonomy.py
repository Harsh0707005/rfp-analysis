"""
Product taxonomy and constraint definitions.
This is the ONLY source of truth for product families.

Families are MUTUALLY EXCLUSIVE - no overlap. Each product maps to exactly one.
"""

from enum import Enum
from typing import Any, Dict, Optional


class ProductFamily(str, Enum):
    """
    HARD ENUM - GPT may only choose from these values.
    Never allow invented families.
    MUTUALLY EXCLUSIVE - use definitions below to avoid overlap.
    """
    CONDUCTOR = "conductor"
    CONDUCTOR_ACCESSORY = "conductor_accessory"
    STRUCTURAL_SUPPORT = "structural_support"
    ANCHORING_HARDWARE = "anchoring_hardware"
    GUYING_HARDWARE = "guying_hardware"
    CLAMPING_HARDWARE = "clamping_hardware"
    INSULATION_HARDWARE = "insulation_hardware"
    DAMPING_HARDWARE = "damping_hardware"
    FIBER_OPTIC_CABLE = "fiber_optic_cable"
    FIBER_OPTIC_ACCESSORY = "fiber_optic_accessory"
    GROUNDING_AND_BONDING = "grounding_and_bonding"
    HARDWARE_FITTING = "hardware_fitting"
    UNKNOWN = "unknown"


# Mutually exclusive definitions for GPT - prevents overlap/ambiguity
FAMILY_DEFINITIONS = """
MUTUALLY EXCLUSIVE - each product fits exactly ONE. Use product FORM/TYPE, not application.

hardware_fitting: Connecting elements - shackles, chain links, clevises, oval eyes, thimbles, turnbuckles, pins.
  These CONNECT two components. Always use this for: chain link, shackle, clevis, eye, link.
  NOT: anchor rods, guy wire, conductor clamps, insulators.

anchoring_hardware: Ground/earth anchoring - anchor rods, ground anchors, foundation stakes, earth anchors.
  Hardware that goes INTO the ground. NOT: shackles, links, clevises (those are hardware_fitting).

guying_hardware: Guy wire/strand and its direct attachments - guy grips, guy dead-ends, preformed grip, guy strand.
  The wire itself or hardware that GRIPS the guy wire. NOT: shackles/links that connect guy to anchor (hardware_fitting).

clamping_hardware: Grips or clamps conductor/cable - suspension clamps, dead-end clamps, armor rods, messenger clamps.
  Has clamping/gripping function on wire. NOT: shackles (they use pins, not clamps).

structural_support: Load-bearing structure - poles, crossarms, braces, yoke plates, brackets, structures.
  Supports mechanical load. Yoke plates, insulator brackets = structural_support.

conductor: The wire/cable itself - ACSR, AAAC, bare conductor.

conductor_accessory: Attaches to conductor - splices, repair sleeves, markers. NOT clamps (clamping_hardware).

insulation_hardware: Insulators and insulator-specific hardware - strain insulators, suspension insulators.

damping_hardware: Stockbridge dampers, vibration dampers.

fiber_optic_cable: OPGW, ADSS, fiber cable.

fiber_optic_accessory: Fiber closures, splices, terminations.

grounding_and_bonding: Ground wire, bonding hardware, grounding equipment.
""".strip()


# Common constraint types by family
FAMILY_CONSTRAINTS = {
    ProductFamily.CONDUCTOR: ["voltage", "size", "material", "stranding"],
    ProductFamily.ANCHORING_HARDWARE: ["load", "material", "opening_size"],
    ProductFamily.GUYING_HARDWARE: ["breaking_strength", "material", "diameter"],
    ProductFamily.CLAMPING_HARDWARE: ["conductor_size_range", "bolt_size"],
    ProductFamily.INSULATION_HARDWARE: ["voltage_rating", "leakage_distance"],
    ProductFamily.STRUCTURAL_SUPPORT: ["length", "class", "material"],
    ProductFamily.DAMPING_HARDWARE: ["frequency_range", "conductor_compatibility"],
    ProductFamily.FIBER_OPTIC_CABLE: ["fiber_count", "cable_type"],
}


def validate_family(family_str: str) -> ProductFamily:
    """
    Validate and coerce family string to enum.
    If invalid, returns UNKNOWN.
    """
    if not family_str:
        return ProductFamily.UNKNOWN
    
    family_str = family_str.lower().strip()
    
    try:
        return ProductFamily(family_str)
    except ValueError:
        # Not a valid family
        return ProductFamily.UNKNOWN


def get_family_list() -> list[str]:
    """Get list of valid family values for GPT prompts."""
    return [f.value for f in ProductFamily if f != ProductFamily.UNKNOWN]


def get_family_definitions_for_prompt() -> str:
    """Get mutually exclusive family definitions for GPT prompts."""
    return FAMILY_DEFINITIONS
