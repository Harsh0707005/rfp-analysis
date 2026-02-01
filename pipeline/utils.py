"""
Shared utilities for web fetching and content extraction.
Uses requests for automatic gzip/deflate/br decompression.
"""

import re
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup


def fetch_webpage(url: str, timeout: int = 15) -> str:
    """
    Fetch webpage content as text.
    Returns cleaned text suitable for GPT extraction.
    requests handles gzip, deflate, br decompression automatically.
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    
    try:
        r = requests.get(url, headers=headers, timeout=timeout)
        r.raise_for_status()
        html = r.text
    except Exception as e:
        print(f"Error fetching {url}: {e}")
        return ""
    
    # Parse and extract text
    soup = BeautifulSoup(html, "html.parser")
    
    # Remove scripts and styles
    for script in soup(["script", "style", "nav", "footer", "header"]):
        script.decompose()
    
    # Get text
    text = soup.get_text(separator="\n", strip=True)
    
    # Clean up whitespace
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    cleaned = "\n".join(lines)
    
    # Limit length (for token limits)
    if len(cleaned) > 20000:
        cleaned = cleaned[:20000] + "\n[... content truncated ...]"
    
    return cleaned


def extract_plp_documentation_links(html: str, page_url: str) -> list[str]:
    """
    Extract anchor links from joomla-tab-element with name="Documentation" on PLP pages.
    Resolves relative URLs against page_url. Returns list of absolute URLs (can be multiple).
    """
    soup = BeautifulSoup(html, "html.parser")
    tab = soup.find("joomla-tab-element", {"name": "Documentation"})
    if not tab:
        return []
    links = []
    for a in tab.find_all("a", href=True):
        href = a.get("href", "").strip()
        if href and not href.startswith("#") and "javascript" not in href.lower():
            absolute_url = urljoin(page_url, href)
            links.append(absolute_url)
    return links


def fetch_webpage_with_html(url: str, timeout: int = 15) -> tuple[str, str]:
    """
    Fetch webpage, return (cleaned_text, raw_html).
    Use when you need both text and HTML (e.g. to extract PLP documentation links).
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    try:
        r = requests.get(url, headers=headers, timeout=timeout)
        r.raise_for_status()
        html = r.text
    except Exception as e:
        print(f"Error fetching {url}: {e}")
        return "", ""
    soup = BeautifulSoup(html, "html.parser")
    for script in soup(["script", "style", "nav", "footer", "header"]):
        script.decompose()
    text = soup.get_text(separator="\n", strip=True)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    cleaned = "\n".join(lines)
    if len(cleaned) > 20000:
        cleaned = cleaned[:20000] + "\n[... content truncated ...]"
    return cleaned, html


def clean_json_response(text: str) -> str:
    """Extract JSON from GPT response that may contain markdown."""
    text = text.strip()
    if "```" in text:
        match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
        if match:
            return match.group(1).strip()
    return text
