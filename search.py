from serpapi import GoogleSearch
from openai import OpenAI
import json
import sys
import os
import re
from datetime import datetime
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Configuration
SERPAPI_KEY = "882238064de64b2621a0f480b3a453b23f6e192afde829b5cf272711e7c2339d"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")  # Get from .env file or environment variable

def search_google(query, location="Austin, Texas, United States"):
    """Search Google using SerpAPI and return full results dictionary."""
    params = {
        "engine": "google",
        "q": query,
        "location": location,
        "google_domain": "google.com",
        "hl": "en",
        "gl": "us",
        "api_key": SERPAPI_KEY
    }
    
    search = GoogleSearch(params)
    results = search.get_dict()
    
    if "error" in results:
        print(f"Error from SerpAPI: {results['error']}")
        return None, None
    
    organic_results = results.get("organic_results", [])
    return results, organic_results

def save_results_to_json(results, query, output_dir="."):
    """Save SerpAPI results to a JSON file."""
    # Sanitize query for filename
    safe_query = re.sub(r'[^\w\s-]', '', query).strip()
    safe_query = re.sub(r'[-\s]+', '_', safe_query)
    safe_query = safe_query[:50]  # Limit length
    
    # Create filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"serpapi_results_{safe_query}_{timestamp}.json"
    filepath = os.path.join(output_dir, filename)
    
    # Save to JSON file
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    return filepath

def extract_result_data(organic_results):
    """Extract relevant fields from organic results."""
    extracted_data = []
    
    for result in organic_results:
        item = {
            "title": result.get("title", ""),
            "link": result.get("link", ""),
            "displayed_link": result.get("displayed_link", ""),
            "snippet": result.get("snippet", ""),
            "snippet_highlighted_words": result.get("snippet_highlighted_words", []),
            "source": result.get("source", "")
        }
        extracted_data.append(item)
    
    return extracted_data

def format_results_for_openai(results_data):
    """Format the extracted results into a readable string for OpenAI."""
    formatted_text = "Search Results:\n\n"
    
    for idx, result in enumerate(results_data, 1):
        formatted_text += f"Result {idx}:\n"
        formatted_text += f"Title: {result['title']}\n"
        formatted_text += f"Link: {result['link']}\n"
        formatted_text += f"Displayed Link: {result['displayed_link']}\n"
        formatted_text += f"Snippet: {result['snippet']}\n"
        if result['snippet_highlighted_words']:
            formatted_text += f"Highlighted Words: {', '.join(result['snippet_highlighted_words'])}\n"
        formatted_text += f"Source: {result['source']}\n"
        formatted_text += "\n" + "-" * 80 + "\n\n"
    
    return formatted_text

def analyze_with_openai(query, formatted_results):
    """Send the query and results to OpenAI for analysis."""
    if not OPENAI_API_KEY:
        return "Error: OpenAI API key not set. Please set the OPENAI_API_KEY environment variable."
    
    # Initialize OpenAI client
    client = OpenAI(api_key=OPENAI_API_KEY)
    
    prompt = f"""You are a professional product analyst. Your goal is to identify the official product URL for the product mentioned in the user query, given the model numbers and company information.

User Query: {query}

{formatted_results}

Based on the search results above, identify the SINGLE most relevant link for the product mentioned in the user query. 

IMPORTANT REQUIREMENTS:
1. Return ONLY ONE link - the best match
2. Strongly prefer the company's own official website URL (e.g., if the product is from Hubbell, prefer hubbell.com over distributor sites)
3. Match the model number exactly if possible
4. Prefer official product pages over distributor pages, PDFs, or other document types

Provide the URL and a brief explanation of why this is the best match.
"""
    
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a professional product analyst specializing in identifying official product URLs based on model numbers and company information. Always return only one result - the best match, preferably from the company's official website."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3
        )
        
        return response.choices[0].message.content
    except Exception as e:
        return f"Error calling OpenAI API: {str(e)}"

def main():
    # Get query from command line argument or use default
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
    else:
        query = "MCFARLAND CASCADE 45CL3DF"
    
    print(f"Searching for: {query}\n")
    print("=" * 80)
    print()
    
    # Step 1: Search Google using SerpAPI
    print("Step 1: Performing Google search via SerpAPI...")
    full_results, organic_results = search_google(query)
    
    if not organic_results:
        print("No organic results found.")
        return
    
    if full_results:
        # Save full results to JSON file
        json_filepath = save_results_to_json(full_results, query)
        print(f"SerpAPI results saved to: {json_filepath}\n")
    
    print(f"Found {len(organic_results)} organic results.\n")
    
    # Step 2: Extract relevant data from results
    print("Step 2: Extracting relevant data from search results...")
    extracted_data = extract_result_data(organic_results)
    print(f"Extracted data from {len(extracted_data)} results.\n")
    
    # Step 3: Format results for OpenAI
    print("Step 3: Formatting results for OpenAI analysis...")
    formatted_results = format_results_for_openai(extracted_data)
    
    # Step 4: Analyze with OpenAI
    if OPENAI_API_KEY:
        print("Step 4: Analyzing results with OpenAI...")
        analysis = analyze_with_openai(query, formatted_results)
        
        print("\n" + "=" * 80)
        print("OPENAI ANALYSIS RESULT:")
        print("=" * 80)
        print(analysis)
    else:
        print("\n" + "=" * 80)
        print("NOTE: OpenAI API key not set. Skipping OpenAI analysis.")
        print("Set OPENAI_API_KEY in the script or use environment variable.")
        print("=" * 80)
        print("\nFormatted Results (for manual review):")
        print(formatted_results)

if __name__ == "__main__":
    main()