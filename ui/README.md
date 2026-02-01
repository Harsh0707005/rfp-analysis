# Competitor Cross-Reference UI

Simple web UI for the pipeline. **Uses the same pipeline code** - no logic duplication.

## Run

```bash
# From project root
cd /path/to/plp
python -m ui.app

# Or
python ui/app.py
```

Then open http://127.0.0.1:5001

## Features

- Form: Model number, Description, Competitor name
- Live logs: All CLI output streams in real-time (including GPT batch progress)
- Results: Best match first, then descending by match type and confidence
- Competitor: name, company, model, family, subtype, description, constraints
- Matches: PLP product name, match type, confidence, catalog # (from docs), subtype, description, constraints (with ✓ for matched)
