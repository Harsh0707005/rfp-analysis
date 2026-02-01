# Product Link Finder

This script searches Google for a product query, extracts relevant information from search results, and uses OpenAI to identify competitor product links based on model numbers and specifications.

## Features

- Performs Google searches using SerpAPI
- Extracts relevant data from organic search results (title, link, displayed link, snippet, highlighted words, source)
- Analyzes results with OpenAI to identify competitor product links
- Handles model numbers and product specifications

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Create a `.env` file in the project root and add your OpenAI API key:
```bash
OPENAI_API_KEY=your-api-key-here
```

Alternatively, you can set it as an environment variable:
```bash
export OPENAI_API_KEY="your-api-key-here"
```

## Usage

Run the script with a query:

```bash
python search.py "HUBBEL AS50BNK"
```

Or run without arguments to use the default query:

```bash
python search.py
```

## How it works

1. **Search**: Performs a Google search via SerpAPI with the provided query
2. **Extract**: Extracts relevant fields from organic search results:
   - Title
   - Link
   - Displayed Link
   - Snippet
   - Snippet Highlighted Words
   - Source
3. **Format**: Formats the extracted data for analysis
4. **Analyze**: Sends the formatted results to OpenAI with a prompt asking it to identify competitor product links based on model numbers and specifications
5. **Output**: Prints the OpenAI analysis result

## Example Output

The script will:
- Show progress through each step
- Display the number of organic results found
- If OpenAI API key is set: Show the AI analysis identifying competitor product links
- If OpenAI API key is not set: Show the formatted results for manual review

